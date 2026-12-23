"""ETEGRec RQ-VAE 사전 학습(pretrain_rqvae.py). 공식 RQVAE/main.py를 수정 없이 runpy로 실행한다(인자 = RQVAE/run_pretrain.sh 그대로, 장치·경로만 우리 것).
- 입력: 기준 TIGER 토크나이저와 같은 sentence-T5 임베딩(fw/common.emb_path, 전 상품 N×768). 상호작용을 쓰지 않으므로 분할 누수 경로가 없다.
- 공식 main.py는 시드 2024를 코드 안에서 고정한다 → 데이터셋당 사전 학습 1회, 세 시드(42·43·44) 실행이 같은 사전 학습본에서 출발한다.
- 산출: <out>/<DS>/rqvae_best_collision.pth(공식 best_collision_model.pth의 state_dict만 꺼낸 것 = 공식 main.py safe_load가 읽는 형식), _DONE.json.
- 여러 대기열 작업이 동시에 불러도 한 번만 돌도록 flock으로 잠근다. _DONE.json이 있으면 바로 끝낸다.
사용법(tune7 경유): DS=ToysRaw2014 python -I obsgap/tune7.py sasprop/joint/q24/ext/etegrec/pretrain_rqvae.py [--epochs 10000] [--out DIR] [--device cuda:0]"""
import os, sys, json, glob, time, fcntl, argparse, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import etg_lib as L
import common as C   # tune7이 fw를 sys.path에 넣고 먼저 import한다

ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=10000); ap.add_argument("--eval_step", type=int, default=50)
ap.add_argument("--out", default=f"{HERE}/pretrain"); ap.add_argument("--device", default="cuda:0"); A = ap.parse_args()
SMOKE = A.epochs != 10000 or A.eval_step != 50; assert not SMOKE or os.path.realpath(A.out) != os.path.realpath(f"{HERE}/pretrain"), "공식 설정이 아닌 실행(smoke)은 --out을 따로 줄 것"
L.check_official(); L.official_config()   # run_pretrain.sh 인자가 고정표(OFFICIAL_PRETRAIN)와 같은지 포함
od = f"{A.out}/{C.DS}"; os.makedirs(od, exist_ok=True); lock = open(f"{od}/_lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
if os.path.exists(f"{od}/_DONE.json"): print("이미 완료:", f"{od}/_DONE.json", flush=True); sys.exit(0)
if os.path.isdir(f"{od}/ckpt"): import shutil; shutil.rmtree(f"{od}/ckpt")   # 중단된 이전 실행의 잔여물(우리 출력 폴더) 정리 후 처음부터
ep = L.tiger_emb_path(C); emb = np.load(ep, mmap_mode="r"); inter, tr, vsel, vj, te, N, _ = L.load_data(C); assert emb.shape == (N, 768), emb.shape
args = L.OFFICIAL_PRETRAIN.copy(); args[args.index("--epochs") + 1] = str(A.epochs)
args += ["--eval_step", str(A.eval_step), "--num_workers", "0",   # eval_step 50·num_workers는 공식 기본값(50, 2). worker 수는 배치 순서·값에 영향이 없다(순서는 주 프로세스 sampler가 정함)
         "--device", A.device, "--data_path", ep, "--ckpt_dir", f"{od}/ckpt"]
os.environ.setdefault("TQDM_DISABLE", "1"); RQ = f"{L.TP}/RQVAE"
for n in ("datasets", "models", "trainer", "utils"): assert n not in sys.modules, ("모듈 이름 충돌", n)
t0 = time.time(); sys.path.insert(0, RQ); argv0 = sys.argv; sys.argv = [f"{RQ}/main.py"] + args
print("공식 RQVAE/main.py 실행:", " ".join(args), flush=True)
try: runpy.run_path(f"{RQ}/main.py", run_name="__main__")
finally: sys.argv = argv0; sys.path.remove(RQ)
for n in ("datasets", "models", "trainer", "utils"):
    _m = sys.modules[n]; _f = getattr(_m, "__file__", None) or list(_m.__path__)[0]; assert os.path.realpath(_f).startswith(os.path.realpath(RQ)), (n, _f)
runs = sorted(glob.glob(f"{od}/ckpt/*/best_collision_model.pth")); assert len(runs) == 1, runs
ck = torch.load(runs[0], map_location="cpu", weights_only=False)   # 방금 우리가 만든 파일(argparse Namespace 포함)
sd = ck["state_dict"]   # 이 프로세스에서는 공식 본 모듈(utils·trainer)을 import하지 않는다: RQVAE 쪽 모듈과 이름이 겹친다
exp = {"encoder.mlp_layers.1.weight": (512, 768), "encoder.mlp_layers.4.weight": (256, 512), "encoder.mlp_layers.7.weight": (128, 256), "rq.vq_layers.0.embedding.weight": (256, 128),
       "rq.vq_layers.1.embedding.weight": (256, 128), "rq.vq_layers.2.embedding.weight": (256, 128), "decoder.mlp_layers.7.weight": (768, 512)}
for k, s in exp.items(): assert tuple(sd[k].shape) == s, (k, sd[k].shape)
assert len(sd) == 15, sorted(sd)   # 본 학습 쪽 vq.RQVAE의 키 15개와 같아야 한다(run_etegrec.py가 불러올 때 키·크기를 다시 엄격 대조)
torch.save({k: v.clone() for k, v in sd.items()}, f"{od}/rqvae_best_collision.pth")
with torch.no_grad():   # 선택한 사전 학습본의 수준별 코드 사용 현황(기록용; 설정 선택에 쓰지 않는다). 공식 MLPLayers = [Dropout, Linear, ReLU]×2 + [Dropout, Linear], 잔차 L2 최근접
    z = torch.tensor(np.asarray(emb)); sdc = {k: v.float().cpu() for k, v in sd.items()}
    for j in (1, 4, 7): z = z @ sdc[f"encoder.mlp_layers.{j}.weight"].T + sdc[f"encoder.mlp_layers.{j}.bias"]; z = torch.relu(z) if j != 7 else z
    res = z; cs = []
    for l in range(3): cbk = sdc[f"rq.vq_layers.{l}.embedding.weight"]; ix = torch.cdist(res, cbk).argmin(1); cs.append(ix.numpy()); res = res - cbk[ix]
    cs = np.stack(cs, 1); used = [int(len(set(cs[:, l].tolist()))) for l in range(3)]; top1 = float(np.bincount(cs[:, 0], minlength=256).max() / N)
    from collections import Counter
    grp = Counter(map(tuple, cs.tolist())); coll = 1 - len(grp) / N; maxdup = max(grp.values())
print("사전 학습본 코드 사용:", {"used_codes": used, "level1_top1_share": round(top1, 4), "collision_rate": round(coll, 4), "max_items_per_prefix": maxdup}, flush=True)
assert maxdup <= 256, "같은 3코드 접두사에 256개 초과(넷째 코드로 구분 불가; 공식 get_code도 중단함)"
done = {"ds": C.DS, "emb": ep, "emb_sha256": L.sha256_file(ep), "n_items": N, "args": args, "pretrain_seed": 2024, "selected": "best_collision_model.pth", "epoch": int(ck["epoch"]),
        "best_collision_rate": float(ck["best_collision_rate"]), "best_loss": float(ck["best_loss"]), "used_codes": used, "level1_top1_share": top1, "collision_rate_recomputed": coll, "max_items_per_prefix": maxdup, "src": runs[0], "rqvae_sha256": L.sha256_file(f"{od}/rqvae_best_collision.pth"),
        "official_commit": L.TP_COMMIT, "smoke": SMOKE, "sec": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(done, open(f"{od}/_DONE.json", "w"), indent=1, ensure_ascii=False); print("DONE", json.dumps(done, ensure_ascii=False), flush=True)
