"""ETEGRec 평가기(eval_etegrec.py) — q24 평가 규약 E20(eval24.py와 같은 규약)을 ETEGRec 체크포인트에 적용하고 같은 형식의 사례 파일을 쓴다.
- 유효 SID 트라이 제약 빔 B(기본 20). SID 색인 = 체크포인트와 함께 저장된 best.code.json(내용 해시를 _DONE.json 값과 대조; 저장된 토크나이저로 다시 계산한 색인과도 대조).
- 점수 = 단계별 log softmax 합. 정규화 범위는 ETEGRec 출력층 그대로 수준별 256 코드(공식 학습 손실과 같은 정규화; 기준 TIGER는 전체 어휘 3,026). 트라이 밖 코드는 -inf, 재정규화 없음.
- 이력 제외(V: s[:-2] 전체, test: s[:-1] 전체), 정답이 이력에 있으면 target_eligible=0·0점으로 분모 유지. 입력 이력 = 최근 20 상품.
- test는 ALLOW_TEST=1일 때만. smoke run(_DONE.smoke)의 출력은 OUTDIR을 q24/cases 밖으로 줄 때만.
env: DS(tune7) SEED RUN(기본 etegrec) MODEL(기본 ETEGRec) PROTO(기본 official: 학습 규약 표지) SPLIT(vjudge|test) BEAM24 NLIM OUTDIR EVDEV(기본 cuda:0) EXPECT_CKPT_SHA EXPECT_CODE_SHA EXPECT_EID
사용법: DS=ToysRaw2014 SEED=42 SPLIT=vjudge python -I obsgap/tune7.py sasprop/joint/q24/ext/etegrec/eval_etegrec.py [--out <runs 폴더>]
출력: q24/cases/<DS>/<split>/<MODEL>__<PROTO>__<RUN>_g<seed>__b<beam>.npz (+ .json)"""
import os, sys, json, time, hashlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import etg_lib as L
import common as C

ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{HERE}/runs"); A = ap.parse_args(); E = os.environ.get
SEED = int(os.environ["SEED"]); RUN = E("RUN", "etegrec"); MODEL = E("MODEL", "ETEGRec"); PROTO = E("PROTO", "official"); SPLIT = E("SPLIT", "vjudge"); K = int(E("BEAM24", "20")); NLIM = int(E("NLIM", "0"))
assert SPLIT in ("vjudge", "test") and (SPLIT != "test" or E("ALLOW_TEST") == "1"), "test는 ALLOW_TEST=1(관문 통과 후)일 때만"
dev = torch.device(E("EVDEV", "cuda:0")); rd = f"{A.out}/{C.DS}/{RUN}_g{SEED}"; assert os.path.exists(f"{rd}/_DONE.json"), rd
done = json.load(open(f"{rd}/_DONE.json")); assert done["ds"] == C.DS and done["seed"] == SEED
od = E("OUTDIR", f"{L.Q24}/cases/{C.DS}/{SPLIT}")
assert not (done["smoke"] or NLIM) or not os.path.realpath(od).startswith(os.path.realpath(f"{L.Q24}/cases")), "smoke run·부분 표본의 출력은 q24/cases에 둘 수 없음(OUTDIR 지정)"
inter, tr, vsel, vj, te, N, inter_sha = L.load_data(C); assert inter_sha == done["inter_sha256"]
cut = 2 if SPLIT == "vjudge" else 1; ex = vj if SPLIT == "vjudge" else te; del tr, vsel
if SPLIT == "vjudge": del te
L.assert_eval_cases(inter, ex, cut)   # 누수 점검: 이력은 정답 이전 상품만
if SPLIT == "test": assert len(ex) == len(inter), ("test 사례 수 ≠ 사용자 수", len(ex), len(inter))
eid_all = hashlib.sha256("\n".join(f"{SPLIT}:{e[0]}" for e in ex).encode()).hexdigest()
if E("EXPECT_EID", ""): assert eid_all.startswith(E("EXPECT_EID")), ("example_id sha256 불일치", eid_all[:16])
if NLIM: ex = ex[:NLIM]
# ---- 체크포인트·색인 고정 확인
ck = f"{rd}/best.pt"; ckh = L.sha256_file(ck); assert ckh == done["final"]["ckpt_sha256"], "체크포인트가 _DONE 기록과 다름"
if E("EXPECT_CKPT_SHA", ""): assert ckh == E("EXPECT_CKPT_SHA"), ("체크포인트 sha256 불일치", ck)
code = json.load(open(f"{rd}/best.code.json")); csha = L.code_sha(code); assert csha == done["final"]["code_sha"], "SID 색인이 _DONE 기록과 다름"
if E("EXPECT_CODE_SHA", ""): assert csha == E("EXPECT_CODE_SHA"), ("SID 색인 해시 불일치", csha)
I = L.check_codes(code, N); assert L.sha256_file(f"{rd}/best.pt.rqvae") == done["final"]["rqvae_sha256"]
ep = L.tiger_emb_path(C); assert L.sha256_file(ep) == done["emb_sha256"]; sem = np.load(ep)
O = L.load_official(); cfg = json.load(open(f"{rd}/config.json"))["config"]; cfg0, _ = L.our_config(C.DS, SEED, 768, cfg["rqvae_path"], cfg["save_path"], json.load(open(f"{rd}/config.json"))["note"]["overrides"])
for k in cfg0: assert cfg0[k] == cfg[k], ("run 설정이 현재 고정 설정과 다름", k, cfg0[k], cfg[k])
m, mid = L.build_models(O, cfg0, N + 1, None)
sd = torch.load(ck, map_location="cpu"); L.strict_keys(m, sd, "추천기"); m.load_state_dict(sd, strict=True)
sdq = torch.load(f"{rd}/best.pt.rqvae", map_location="cpu"); L.strict_keys(mid, sdq, "토크나이저"); mid.load_state_dict(sdq, strict=True)
m.to(dev).eval(); m.device = dev; mid.to(dev).eval()
assert L.code_sha(L.codes_from_tokenizer(mid, sem, dev)) == csha, "저장된 토크나이저로 다시 계산한 색인이 best.code.json과 다름"
sem_scale = float(m.semantic_embedding.weight[1:].norm() / torch.tensor(sem).norm())   # 1보다 작으면 finetune 중 weight decay로 줄어든 것(SPEC 5절 9번; 색인·점수와 무관)
code_t = torch.tensor(code, device=dev); npar = sum(p.numel() for n_, p in m.named_parameters() if not n_.startswith("semantic_embedding")); t0 = time.time()
out = L.eval_cases(lambda b: L.EtgStepper(m, *L.etg_inputs(code_t, [e[3] for e in b], dev), K), I, inter, ex, cut, dev, K=K, bs=64)
cols = L.case_columns(C, inter, ex, cut, SPLIT, I); n = len(ex); PID = "E20_trie_beam_hx_all_prior"
out.update(cols); out.update(dataset=C.DS, split=SPLIT, protocol_id=PID, run_id=f"{RUN}_g{SEED}", model=MODEL, seed=SEED, checkpoint_hash=ckh, beam=K)
os.makedirs(od, exist_ok=True); base = f"{od}/{MODEL}__{PROTO}__{RUN}_g{SEED}__b{K}"; np.savez_compressed(base + ".npz", **out)
meta = {"protocol": PROTO, "protocol_id": PID, "ckpt_file": "best.pt", "index": f"{rd}/best.code.json", "index_sha256": L.sha256_file(f"{rd}/best.code.json"), "code_sha": csha, "inter_sha256": inter_sha,
        "dataset": C.DS, "split": SPLIT, "model": MODEL, "arch": "ETEGRec(official 945d000a)", "run": RUN, "seed": SEED, "run_dir": rd, "checkpoint": ck, "checkpoint_hash": ckh, "rqvae_sha256": done["final"]["rqvae_sha256"],
        "beam": K, "n_eval": n, "nlim": NLIM, "smoke_run": done["smoke"], "n_target_in_history": int((~out["target_eligible"]).sum()), "example_ids_sha256": hashlib.sha256("\n".join(cols["example_id"]).encode()).hexdigest(),
        "example_ids_sha256_full_split": eid_all, "best_val_step": None, "best_val_epoch": {"joint": done["joint"]["best_epoch"], "finetune": done["finetune"]["best_epoch"]}, "best_val_ndcg": done["finetune"]["ndcg@10"],
        "best_val_ndcg_joint": done["joint"]["ndcg@10"], "params": npar, "params_tokenizer": sum(p.numel() for p in mid.parameters()), "sem_emb_scale_in_ckpt": sem_scale,
        "score_def": "sum_k log_softmax_256(level-k logits)[c_k] (트라이 제약 beam, 재정규화 없음; ETEGRec 출력층은 수준별 256 코드)", "used_codes": [int(len(set(I[:, l].tolist()))) for l in range(4)],
        "R10": float(out["R10"].mean()), "N10": float(out["N10"].mean()), "R20": float(out["R20"].mean()), "S_k": out["survive"].mean(0).tolist(), "sec": round(time.time() - t0, 1),
        "gpu_max_mem_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if dev.type == "cuda" else None, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(meta, open(base + ".json", "w"), indent=1, ensure_ascii=False)
print(MODEL, RUN, C.DS, SEED, SPLIT, "beam", K, "n", n, "R10/N10", round(meta["R10"], 4), round(meta["N10"], 4), "R20", round(meta["R20"], 4), "S_k", [round(v, 3) for v in meta["S_k"]], "정답-이력", meta["n_target_in_history"], flush=True)
print("DONE", flush=True)
