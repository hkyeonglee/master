"""ETEGRec 본 학습(run_etegrec.py): 공식 Trainer(trainer.py)의 train()(토크나이저·추천기 교대 학습) → finetune()(토크나이저 고정, 추천기만)을 수정 없이 실행한다.
공식 main.py의 train() 가운데 모형·데이터 구성 줄만 옮겼고(etg_lib.build_models), 바꾼 것은 SPEC 4절의 편차뿐이다:
  데이터·분할 = fw/common(tune7 경유; 학습 s[:-2] 연속 예시·이력 최근 20, 검증 = V-sel), 입력 임베딩 = 기준 TIGER와 같은 sentence-T5(768), 시드, 시험 분할 미사용(공식 main.py의 trainer.test() 호출 없음).
체크포인트 선택 = 공식 절차 그대로(V-sel에서 공식 _test_epoch의 ndcg@10: 비제약 빔 20·상위 10·코드열 일치·이력 미제외). 최종 모형 = finetune 단계 최고(공식 main.py의 "Test Results"에 해당).
SID가 학습 중 바뀌므로 저장 시점의 색인(code.json)을 체크포인트와 같이 저장하고 내용 해시를 _DONE.json에 고정한다.
env: DS(tune7) SEED. 인자: --run(기본 etegrec) --out(기본 q24/ext/etegrec/runs) --pretrain(기본 q24/ext/etegrec/pretrain) [smoke 전용: --smoke 1 --epochs --warm_epoch --warmup_steps --ft_epochs --nvsel]
사용법: DS=ToysRaw2014 SEED=42 python -I obsgap/tune7.py sasprop/joint/q24/ext/etegrec/run_etegrec.py
출력: <out>/<DS>/<run>_g<seed>/ {joint/<epoch>.pt(.rqvae, .code.json), finetune/..., best.pt, best.pt.rqvae, best.code.json, history.jsonl, config.json, _DONE.json}"""
import os, sys, json, time, shutil, argparse, logging
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault("TQDM_DISABLE", "1")   # 진행 막대만 끈다(로그 파일 크기)
import numpy as np, torch
import etg_lib as L
import common as C   # tune7이 fw를 sys.path에 넣고 먼저 import한다(동률 셔플 끔)

ap = argparse.ArgumentParser(); ap.add_argument("--run", default="etegrec"); ap.add_argument("--out", default=f"{HERE}/runs"); ap.add_argument("--pretrain", default=f"{HERE}/pretrain")
ap.add_argument("--smoke", type=int, default=0); ap.add_argument("--epochs", type=int); ap.add_argument("--warm_epoch", type=int); ap.add_argument("--warmup_steps", type=int)
ap.add_argument("--ft_epochs", type=int); ap.add_argument("--nvsel", type=int, default=0); A = ap.parse_args()
SEED = int(os.environ["SEED"]); SMOKE = bool(A.smoke)
ov = {k: getattr(A, k) for k in ("epochs", "warm_epoch", "warmup_steps") if getattr(A, k) is not None}
assert SMOKE or (not ov and A.ft_epochs is None and not A.nvsel), "설정 덮어쓰기는 --smoke 1에서만(주 실행은 공식 설정 고정)"
assert not SMOKE or os.path.realpath(A.out) != os.path.realpath(f"{HERE}/runs"), "smoke는 --out을 따로 줄 것"
rd = f"{A.out}/{C.DS}/{A.run}_g{SEED}"
if os.path.exists(f"{rd}/_DONE.json"): print("이미 완료:", rd, flush=True); sys.exit(0)
for sub in ("joint", "finetune"): shutil.rmtree(f"{rd}/{sub}", ignore_errors=True)   # 중단된 이전 실행의 잔여물(우리 출력 폴더) 정리 후 처음부터
for f_ in ("history.jsonl", "best.pt", "best.pt.rqvae", "best.code.json"):
    if os.path.exists(f"{rd}/{f_}"): os.remove(f"{rd}/{f_}")
os.makedirs(rd, exist_ok=True); t0 = time.time()

# ---- 데이터(fw/common)와 누수 assert
inter, tr, vsel, vj, te, N, inter_sha = L.load_data(C); del te, vj   # 시험·V-judge 사례는 학습 프로세스에서 쓰지 않는다
n_tr = L.assert_train_only(inter, tr); L.assert_eval_cases(inter, vsel, 2)
if A.nvsel: vsel = vsel[:A.nvsel]
train_seq, valid_seq = L.to_seqs(tr), L.to_seqs(vsel)
assert max(max(q) for q in train_seq) <= N and min(min(q) for q in train_seq) >= 1 and max(len(q) for q in train_seq) <= 21
ep = L.tiger_emb_path(C); sem = np.load(ep); assert sem.shape == (N, 768), sem.shape
pd = json.load(open(f"{A.pretrain}/{C.DS}/_DONE.json")); rq_path = f"{A.pretrain}/{C.DS}/rqvae_best_collision.pth"
assert pd["ds"] == C.DS and pd["emb_sha256"] == L.sha256_file(ep) and pd["rqvae_sha256"] == L.sha256_file(rq_path), "사전 학습본이 이 데이터셋·임베딩의 것이 아님"
assert SMOKE or not pd["smoke"], "주 실행에 smoke 사전 학습본을 쓸 수 없음"

# ---- 공식 모듈·설정
O = L.load_official(); cfg, cfg_note = L.our_config(C.DS, SEED, 768, rq_path, f"{rd}/joint", ov)
acc = L._Accelerator()   # 공식 convert_config_dict(문자열 값 eval)는 부르지 않는다: yaml이 이미 형을 정했고 명령행 덮어쓰기가 없다
cfg["device"] = acc.device; cfg["accelerator"] = acc; cfg["run_local_time"] = O.utils.get_local_time()
logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(sys.stdout)], format="%(asctime)-15s %(levelname)s  %(message)s", force=True)
json.dump({"config": {k: (str(v) if k in ("device", "accelerator") else v) for k, v in cfg.items()}, "note": cfg_note, "official_commit": L.TP_COMMIT, "ds": C.DS, "seed": SEED, "smoke": SMOKE,
           "n_train": n_tr, "n_vsel": len(vsel), "n_items": N, "emb": ep, "pretrain": pd, "inter_sha256": inter_sha, "torch": torch.__version__}, open(f"{rd}/config.json", "w"), indent=1, ensure_ascii=False)
O.utils.init_seed(cfg["seed"], cfg["reproducibility"])

# ---- 공식 main.py train()과 같은 순서: 모형 → 임베딩 주입 → RQ-VAE → 사전 학습본 → Dataset·Collator·DataLoader → Trainer
from torch.utils.data import DataLoader
model_rec, model_id = L.build_models(O, cfg, N + 1, sem)
L.strict_keys(model_id, torch.load(rq_path, map_location="cpu"), "RQ-VAE 사전 학습본"); O.utils.safe_load(model_id, rq_path, True)
train_ds = O.data.SequentialSplitDataset(config=cfg, n_items=N + 1, inter_seq=train_seq); valid_ds = O.data.SequentialSplitDataset(config=cfg, n_items=N + 1, inter_seq=valid_seq)
assert len(train_ds) == n_tr and len(valid_ds) == len(vsel)
col = O.data.Collator(eos_token_id=-1, pad_token_id=0, max_length=cfg["max_length"])
train_dl = DataLoader(train_ds, num_workers=cfg["num_workers"], collate_fn=col, batch_size=cfg["batch_size"], shuffle=True, pin_memory=True)
valid_dl = DataLoader(valid_ds, num_workers=cfg["num_workers"], collate_fn=col, batch_size=cfg["eval_batch_size"], shuffle=False, pin_memory=True)


class _SmokeStop(Exception): pass


class Q24Trainer(O.trainer.Trainer):
    """공식 Trainer에 기록만 더한다. 학습·선택·저장 로직(train, finetune, _train_epoch_*, _test_epoch, get_code)은 공식 그대로다.
    (가) 저장 때 색인 해시·검증 점수를 history.jsonl에 남기고 같은 단계의 이전 최고 파일을 지운다(디스크 절약; 공식은 모두 남김).
    (나) smoke 전용: finetune 에폭 수 제한(공식 finetune()은 100 에폭·조기 종료 10을 코드 안에 고정)."""
    stage = "joint"; ft_cap = None; _ft_n = 0; _prev = None
    def safe_save(self, epoch, code):
        ck = super().safe_save(epoch, code); cj = ck[:-3] + ".code.json"; a = L.check_codes(json.load(open(cj)), N)
        rec = {"stage": self.stage, "epoch": int(epoch), "valid": dict(self.best_result), "ckpt": ck, "code_sha": L.code_sha(json.load(open(cj))),
               "used_codes": [int(len(set(a[:, l].tolist()))) for l in range(4)], "max_dup_index": int(a[:, 3].max()), "sec": round(time.time() - t0, 1),
               "gpu_max_mem_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else None}
        open(f"{rd}/history.jsonl", "a").write(json.dumps(rec) + "\n")
        if self._prev and self._prev != ck:
            for sfx in (".pt", ".pt.rqvae", ".code.json"):
                if os.path.exists(self._prev[:-3] + sfx): os.remove(self._prev[:-3] + sfx)
        self._prev = ck; return ck
    def _train_epoch_rec(self, epoch_idx, loss_w, verbose=True):
        if self.stage == "finetune":
            if self.ft_cap is not None and self._ft_n >= self.ft_cap: raise _SmokeStop()
            self._ft_n += 1
        return super()._train_epoch_rec(epoch_idx, loss_w, verbose)


trainer = Q24Trainer(config=cfg, model_rec=model_rec, model_id=model_id, accelerator=acc, train_data=train_dl, valid_data=valid_dl, test_data=None, eos_token_id=-1)
assert trainer.world_size == 1 and trainer.gradient_accumulation_steps == 1 and trainer.test_data is None
print("ETEGRec", C.DS, "seed", SEED, "n_train", n_tr, "n_vsel", len(vsel), "items", N, "steps/epoch", len(train_dl), "max_steps", trainer.max_steps,
      "params rec(학습)", sum(p.numel() for n_, p in model_rec.named_parameters() if not n_.startswith("semantic_embedding")), "tokenizer", sum(p.numel() for p in model_id.parameters()), flush=True)
if torch.cuda.is_available():   # 메모리 계측: 학습 1 step 전후가 아니라 단계별 최대값을 history·_DONE에 남긴다
    torch.cuda.reset_peak_memory_stats()
best_pre = trainer.train(verbose=True); pre_ckpt = trainer.best_ckpt; pre_result = dict(trainer.best_result) if trainer.best_ckpt else None
assert pre_ckpt is not None and best_pre > 0, "교대 학습 단계에서 검증 점수가 한 번도 0을 넘지 못함(저장된 체크포인트 없음)"
pre_code = json.load(open(pre_ckpt[:-3] + ".code.json")); t1 = time.time()
trainer.stage = "finetune"; trainer.save_path = f"{rd}/finetune"; os.makedirs(trainer.save_path, exist_ok=True); trainer._prev = None; trainer.ft_cap = A.ft_epochs
try: best_ft = trainer.finetune(verbose=True)
except _SmokeStop: best_ft = trainer.best_score
ft_ckpt = trainer.best_ckpt; assert ft_ckpt != pre_ckpt and best_ft > 0, "finetune 단계에서 저장된 체크포인트 없음"
ft_code = json.load(open(ft_ckpt[:-3] + ".code.json")); assert L.code_sha(ft_code) == L.code_sha(pre_code), "finetune 중 SID 색인이 바뀜(공식 절차에서는 고정이어야 함)"
L.check_codes(ft_code, N)
for sfx in (".pt", ".pt.rqvae", ".code.json"): shutil.copyfile(ft_ckpt[:-3] + sfx, f"{rd}/best{sfx}")
hist = [json.loads(l) for l in open(f"{rd}/history.jsonl")]
done = {"ds": C.DS, "seed": SEED, "run": A.run, "smoke": SMOKE, "official_commit": L.TP_COMMIT,
        "joint": {"best_epoch": [h for h in hist if h["stage"] == "joint"][-1]["epoch"], "ndcg@10": best_pre, "valid": pre_result, "ckpt": pre_ckpt, "sec": round(t1 - t0, 1)},
        "finetune": {"best_epoch": [h for h in hist if h["stage"] == "finetune"][-1]["epoch"], "ndcg@10": best_ft, "valid": dict(trainer.best_result), "ckpt": ft_ckpt, "sec": round(time.time() - t1, 1)},
        "final": {"stage": "finetune", "ckpt": f"{rd}/best.pt", "ckpt_sha256": L.sha256_file(f"{rd}/best.pt"), "rqvae_sha256": L.sha256_file(f"{rd}/best.pt.rqvae"),
                  "code_json": f"{rd}/best.code.json", "code_sha": L.code_sha(ft_code), "code_file_sha256": L.sha256_file(f"{rd}/best.code.json")},
        "selection": "V-sel ndcg@10(공식 _test_epoch: 비제약 빔 20, 상위 10, 코드열 일치, 이력 미제외)", "n_train": n_tr, "n_vsel": len(vsel), "n_items": N, "inter_sha256": inter_sha,
        "emb_sha256": pd["emb_sha256"], "pretrain_rqvae_sha256": pd["rqvae_sha256"], "gpu_max_mem_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else None,
        "sec": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(done, open(f"{rd}/_DONE.json", "w"), indent=1, ensure_ascii=False); print("DONE", json.dumps(done, ensure_ascii=False), flush=True)
