"""SST(TIGER backbone) 학습기(q24/ext/sst/train_sst.py) — q20/t20.py(sha256 5704a240…c776, q24 패치 포함) 사본. 차이는 SST 입력 쪽뿐이다(SPEC.md 3절).
 (1) 이력 token 열 = 상품별 가변 길이(IST 병합, sstlib.retok), (2) 학습 예 = 공통 학습 예(C.splits, 목표 위치 1부터) + BCA 증강 예(sstlib.aug_examples),
 (3) 모형 = sstlib.build_model(A0 + 병합 token 행 추가, 입출력 embedding 공유), (4) V-sel rank_eval 입력도 가변 길이 판. 디코더 목표·손실·옵티마이저·검증 일정·
 V-sel 선택·PATIENCE/WINDOW/MAXSTEPS/P0SHADOW/P0CAP/MILESTONES·best_p0.pt는 원본과 같다. 산출물 = sstlib.art_path(C)(SST_ART로 교체 가능, 양성 대조 전용).
사용법: FAST=1 PATIENCE=0 WINDOW=20000 MAXSTEPS=200000 P0SHADOW=1 P0CAP=... MILESTONES=... DS=... RUNS_SFX=... python obsgap/tune7.py sasprop/joint/q24/ext/sst/train_sst.py dsSST <seed>
[이하 t20.py 원문 설명]
q20 Dual-State 학습(t20.py; PREREG_q20.md): fw/train.py와 같은 학습 루프에 모형만 q20/lib20.py의 build로 바꾼다. 추가 인자 --arch B|C|D|Dn|Bs|Ap|E|Ec|P|R4|X|PX|BsP.
[이하 fw/train.py 원문 설명] 학생 생성기 학습 (기존 du_B와 같은 모델·하이퍼파라미터·조기 종료: V-sel NDCG@10, patience 4).
loss = CE + Σ_teacher λ_j · mean_{k∈levels_j} [ masked KL(q_j,k ‖ p_θ,k) ]   (p_θ,k = 코드 k자리 블록 내 정규화, 정답 접두사 교사강제)
교사 파일(npz): q [n, Lv, 256] float16, m [n, Lv] bool, levels [Lv] (코드 자리 0..3). 순서 = common.splits 학습 예시 순서.
  --t name=path:λ  (여러 번 가능)   --ls λ : 코드 0·1자리 균등 분포 KL(라벨 평활 대조군)
출력 runs/fw/<DS>/<name>_g<seed>/ (best.pt, meta.json, _DONE.json). 재개 가능(ckpt_latest.pt).
사용법: DS=... python fw/train.py <name> <seed> [--t led=out/fw/DS/teacher_led.npz:0.5] [--t ens=...:1] [--ls 0.11]"""
import argparse, json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/fw"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q20"); import lib20 as L20
import sstlib as S   # SST: 같은 폴더(q24/ext/sst)

ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("seed", type=int)
ap.add_argument("--t", action="append", default=[]); ap.add_argument("--ls", type=float, default=0.0); ap.add_argument("--arch", default="SST")
a = ap.parse_args(); assert a.arch == "SST" and not a.t, "SST 학습기는 --arch SST만, 교사 없음"
out = f"{C.RUNS}/{a.name}_g{a.seed}"; os.makedirs(out, exist_ok=True)
if os.path.exists(f"{out}/_DONE.json"): print("done already"); sys.exit(0)
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False   # SST: CPU 점검 허용(GPU 실행은 원본과 같음)
inter, codes, _ = C.load(); tr, vsel, vj, te = C.splits(inter, codes)
assert inter == json.load(open(C.SPEC["inputs"]["inter"])), "동률 셔플이 켜져 있음(tune7 경유 필요)"   # SST: 원 파일 순서 assert
ART = S.load_art(C); S.check_codes(ART, codes); AUG = S.aug_examples(ART, inter)   # SST: 산출물·인덱스 sha256·증강 누수 assert
trs = S.retok(tr, ART) + AUG; vsel_s = S.retok(vsel, ART)   # SST: 공통 학습 예(가변 길이 이력) + BCA 증강 예, V-sel도 가변 길이 이력
x, lens, y = C.tensorize(trs, codes, dev)
FAST = os.environ.get("FAST") == "1"; lens_cpu = lens.cpu()   # q22 속도 개선(FAST=1): 매 step GPU 동기화 제거 + 묶음 Adafactor(q22/fastopt.py). 원래 방식과 loss 궤적·매개변수가 비트 단위로 같음(q22/bench_fast.py)
if FAST: sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q22"); import fastopt as FO
TEA = []
for spec in a.t:
    nm, rest = spec.split("=", 1); path, lam = rest.rsplit(":", 1); z = np.load(path if path.startswith("/") else f"{C.ROOT}/{path}")
    q = torch.tensor(z["q"], device=dev); m = torch.tensor(z["m"], device=dev).float(); lv = [int(v) for v in z["levels"]]
    assert q.shape[0] == x.shape[0], (q.shape, x.shape)
    TEA.append({"name": nm, "q": q, "m": m, "levels": lv, "lam": float(lam), "path": path})
model = S.build_model(a.seed, dev, C, ART["n_merge"])   # SST: A0 + 병합 token 행
print("arch", a.arch, "params", sum(p.numel() for p in model.parameters()), flush=True)
opt = (FO.FastT5XAdafactor([{"params": list(model.parameters())}], lr=C.T.rsqrt_lr(0, C.HP["lr"], C.HP["warmup_steps"])) if FAST else C.T.make_adafactor([{"params": list(model.parameters())}], lr=C.T.rsqrt_lr(0, C.HP["lr"], C.HP["warmup_steps"]), nosync=True))
total, bs = int(C.HP["steps"]), int(C.HP["batch_size"]); patience = int((C.SCFG.get("early_stop") or {}).get("patience", 4))
TAU = float(os.environ["TAU"]) if os.environ.get("TAU") else None; P0S = os.environ.get("P0SHADOW") == "1"; P0CAP = int(os.environ.get("P0CAP", "0")); p0 = {"bad": 0, "best": -1.0, "step": None, "stopped": None}   # q24 P0 그림자
import shutil
WIN = int(os.environ.get("WINDOW", "0")); MS = {int(v) for v in os.environ.get("MILESTONES", "").split(",") if v}   # q24: WINDOW = 최고점 이후 개선 없는 step 창(장기 학습 통제), MILESTONES = 보존할 step 체크포인트. 둘 다 기본 꺼짐
stream = C.Stream(x.shape[0], a.seed); ck = f"{out}/ckpt_latest.pt"
step, logs, best, bad, stopped = 0, [], {"ndcg@10": -1.0, "step": None}, 0, None
torch.manual_seed(a.seed)
if os.path.exists(ck):
    st = torch.load(ck, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); stream.load(st["stream"])
    torch.set_rng_state(st["rng_cpu"]); (torch.cuda.set_rng_state(st["rng_cuda"]) if dev.type == "cuda" else None)
    step, logs, best, bad = st["step"], st["logs"], st["best"], st["bad"]; p0 = st.get("p0", {"bad": st["bad"], "best": st["best"]["ndcg@10"], "step": st["best"]["step"], "stopped": None}); print(f"resumed at {step}", flush=True)   # q24: 이전 P0 run 재개 시 P0 상태 = 원 run의 best·bad
meta = {"ds": C.DS, "name": a.name, "gen_seed": a.seed, "teachers": [{k: t[k] for k in ("name", "levels", "lam", "path")} for t in TEA], "ls": a.ls,
        "train_samples": int(x.shape[0]), "protocol": "noshuf(tune7)", "arch": a.arch,
        "sst": {"art": ART["_path"], "art_sha256": ART["_sha256"], "n_merge": ART["n_merge"], "vocab_size": ART["vocab_size"], "n_common": len(tr), "n_aug": len(AUG),
                "avg_hist_tokens_train": float(lens.float().mean()), "avg_hist_tokens_common": float(lens[:len(tr)].float().mean()), "settings": ART["settings"]}}
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1); print(json.dumps(meta), flush=True)
model.train(); acc, acck, nacc, t0 = 0.0, 0.0, 0, time.time(); bufc, bufk = [], []
while step < total:
    if FAST: ic = stream.next(bs); L = int(lens_cpu[ic].max()); idx = ic.to(dev, non_blocking=True); lb = lens[idx]
    else: idx = stream.next(bs).to(dev); lb = lens[idx]; L = int(lb.max())
    attn = (torch.arange(L, device=dev)[None, :] < lb[:, None]).long()
    lr = C.T.rsqrt_lr(step, C.HP["lr"], C.HP["warmup_steps"])
    for g in opt.param_groups: g["lr"] = lr
    W = model.emb_matrix(); xb = x[idx, :L]; yb = y[idx]
    enc = model.encode(xb, attn, W); dec = torch.cat([torch.zeros_like(yb[:, :1]), yb[:, :-1]], 1)
    logits = model.decode_logits(enc, attn, dec, W)
    ce = F.cross_entropy((logits / TAU if TAU else logits).reshape(-1, logits.shape[-1]), yb.reshape(-1))   # q24 LETTER: TAU 설정 시 CE(logits/τ)(순위 유도 생성 손실), 기본 꺼짐
    kd = torch.zeros((), device=dev)
    for t in TEA:
        q = t["q"][idx].float(); m = t["m"][idx]; s = torch.zeros((), device=dev)
        for j, k in enumerate(t["levels"]):
            lp = torch.log_softmax(logits[:, k, C.OFF + C.CB * k: C.OFF + C.CB * (k + 1)].float(), -1)
            kl = (q[:, j] * (torch.log(q[:, j].clamp_min(1e-12)) - lp)).sum(-1)
            s = s + (kl * m[:, j]).sum() / m[:, j].sum().clamp(min=1)
        kd = kd + t["lam"] * s / len(t["levels"])
    if a.ls > 0:
        s = torch.zeros((), device=dev)
        for k in (0, 1):
            lp = torch.log_softmax(logits[:, k, C.OFF + C.CB * k: C.OFF + C.CB * (k + 1)].float(), -1)
            s = s + (-lp.mean(-1) - np.log(C.CB)).mean()
        kd = kd + a.ls * s / 2
    loss = ce + kd
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if FAST: bufc.append(ce.detach()); bufk.append(kd.detach()); nacc += 1; step += 1
    else: acc += float(ce); acck += float(kd); nacc += 1; step += 1
    if step % 1000 == 0:
        if FAST: acc = sum(torch.stack(bufc).tolist()); acck = sum(torch.stack(bufk).tolist()); bufc, bufk = [], []
        rec = {"step": step, "lr": lr, "train_ce": acc / nacc, "train_kd": acck / nacc, "s_per_step": (time.time() - t0) / nacc, "t_wall": time.time()}
        acc, acck, nacc, t0 = 0.0, 0.0, 0, time.time()
        if C.is_val_step(step, int(C.SCFG.get("val_every", 10000)), C.SCFG.get("val_schedule")) or step == total:
            _mr = C.TR.mean_rows(C.TR.rank_eval(model, vsel_s, codes, dev)); nd = _mr["ndcg@10"]; rec["vsel_ndcg@10"] = nd; rec["vsel_recall@10"] = _mr.get("recall@10")
            if nd > best["ndcg@10"]:
                best = {"ndcg@10": nd, "step": step}; torch.save(model.state_dict(), f"{out}/best.pt.tmp"); os.replace(f"{out}/best.pt.tmp", f"{out}/best.pt"); bad = 0
            else: bad += 1
            if patience and bad >= patience: stopped = step
            if WIN and best["step"] is not None and step - best["step"] >= WIN: stopped = step
            if P0S and p0["stopped"] is None:
                if nd > p0["best"]: p0.update(best=nd, step=step, bad=0)
                else: p0["bad"] += 1
                if p0["bad"] >= 4 or (P0CAP and step >= P0CAP): p0["stopped"] = step; assert p0["step"] == best["step"], (p0, best); shutil.copy2(f"{out}/best.pt", f"{out}/best_p0.pt")
                rec["p0"] = dict(p0)
            model.train()
        logs.append(rec); print(json.dumps(rec), flush=True)
        if step in MS: torch.save(model.state_dict(), f"{out}/ms_{step}.pt")
    if stopped or step % 5000 == 0:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "stream": stream.state(), "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if dev.type == "cuda" else None, "step": step, "logs": logs, "best": best, "bad": bad, "p0": p0}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
    if stopped: break
if P0S and p0["stopped"] is None: p0["stopped"] = step; shutil.copy2(f"{out}/best.pt", f"{out}/best_p0.pt")
json.dump({"meta": meta, "best": best, "stopped": stopped, "steps_done": step, "logs": logs, "p0": p0 if P0S else None, "env_q24": {k: os.environ.get(k) for k in ("FAST", "PATIENCE", "WINDOW", "MAXSTEPS", "P0SHADOW", "P0CAP", "VALEVERY", "MILESTONES", "INDEX", "RUNS_SFX", "TAU", "TOKIDX", "SST_ART")}}, open(f"{out}/_DONE.json.tmp", "w"), indent=1)
os.replace(f"{out}/_DONE.json.tmp", f"{out}/_DONE.json"); print("DONE", best, flush=True)
