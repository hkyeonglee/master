"""q24/paper/p_queue_letterF2.py (12-16 사용자 지시): LETTER 생성기(letter4, arch A0)를 규약 F2로 연장. mkF200.py 방식 그대로
(끝난 run의 ckpt_latest·best.pt·meta.json을 letter4F2_g<s>로 복사, sha256·step assert → 200k까지 이어 학습, 조기 종료 없음, 검증 최고점 best.pt).
토크나이저·색인·TAU는 원 run 그대로. 학습 뒤 vjudge(PROTO=F2)까지. test는 따로 관문 등록. 사용: python paper/p_queue_letterF2.py [--apply] → F2_map_letter.json, queue.json"""
import json, os, shutil, sys, hashlib, time, re
ROOT = "/data2/home/hklee/ETC/prefix_bridge"; Q = "sasprop/joint/q24"; PY = "/home/hklee/miniconda3/envs/mvsid/bin/python"; os.chdir(ROOT); APPLY = "--apply" in sys.argv
DSS = {"Toys": ("ToysRaw2014", "_noshuf7_q24letter4"), "Beauty": ("BeautyRaw2014", "_noshuf_q24letter4"), "Sports": ("SportsRaw2014", "_noshuf7_q24letter4")}
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
q = json.load(open(f"{Q}/queue.json")); old = {j["name"]: j["cmd"] for j in q["jobs"]}; F, jobs = {}, []
for d, (ds, sfx) in DSS.items():
    for s in (42, 43, 44):
        c0 = old[f"letter4_{d}_g{s}"]; tok = re.search(r"TOKIDX=(\S+)", c0).group(1); isha = re.search(r"--sha256 (\w+)", c0).group(1); assert "TAU=0.7" in c0 and "FAST=1" in c0 and "--arch A0" in c0
        src = f"runs/fw/{ds}{sfx}/letter4_g{s}"; dst = f"runs/fw/{ds}{sfx}/letter4F2_g{s}"; dn = json.load(open(f"{src}/_DONE.json")); sd_, bs_ = dn["steps_done"], dn["best"]["step"]; assert sd_ < 200000
        F[f"LETTER_{d}_g{s}"] = {"run": f"letter4F2_g{s}", "from": f"letter4_g{s}", "best_step_src": bs_, "stop_step_src": sd_, "src_ckpt_sha256": sha(f"{src}/ckpt_latest.pt"), "src_best_sha256": sha(f"{src}/best.pt"), "index": tok, "index_sha256": isha}
        if APPLY and not os.path.exists(dst):
            import torch
            ck = torch.load(f"{src}/ckpt_latest.pt", map_location="cpu", weights_only=False); assert ck["step"] == sd_ and ck["best"]["step"] == bs_, (d, s, ck["step"], ck["best"])
            os.makedirs(dst); [shutil.copy2(f"{src}/{f}", f"{dst}/{f}") for f in ("ckpt_latest.pt", "best.pt", "meta.json")]
            assert sha(f"{dst}/ckpt_latest.pt") == F[f"LETTER_{d}_g{s}"]["src_ckpt_sha256"] and sha(f"{dst}/best.pt") == F[f"LETTER_{d}_g{s}"]["src_best_sha256"]
        lg = f"{Q}/logs/trainF2_letter4F2_{d}_g{s}.log"; e = f"TOKIDX={tok} DS={ds} RUNS_SFX={sfx}"
        tr = f"FAST=1 PATIENCE=0 WINDOW=200000 MAXSTEPS=200000 TAU=0.7 {e} {PY} obsgap/tune7.py sasprop/joint/q20/t20.py letter4F2 {s} --arch A0"
        ev = f"{e} SEED={s} ARCH=A0 RUN=letter4F2 MODEL=LETTER-TIGER PROTO=F2 CKPT=best.pt SPLIT=vjudge BEAM24=20 TF=0 {PY} obsgap/tune7.py {Q}/ext/letter/eval_letter.py --index {tok} --sha256 {isha}"
        cmd = (f"for i in 1 2 3 4 5 6 7 8; do {tr} >> {lg} 2>&1 && break; tail -40 {lg} | grep -q 'out of memory' || break; sleep 900; done; "
               f"[ -f {dst}/_DONE.json ] && {ev} > {Q}/logs/eval_vjudge_b20_F2_letter4F2_{d}_g{s}.log 2>&1")
        jobs.append({"name": f"letter4F2_{d}_g{s}", "w": 4.5, "tier": 0.8, "cmd": cmd}); print(d, s, "연장", sd_, "best", bs_)
print("남은 step %.2fM" % (sum(200000 - v["stop_step_src"] for v in F.values()) / 1e6))
if APPLY:
    json.dump(F, open(f"{Q}/F2_map_letter.json", "w"), indent=1, ensure_ascii=False)
    have = set(old); add = [j for j in jobs if j["name"] not in have]; q["jobs"] += add
    shutil.copy2(f"{Q}/queue.json", f"{Q}/queue_snapshots/queue_" + time.strftime("%m%d_%H%M%S") + "_letterF2.json")
    json.dump(q, open(f"{Q}/queue.json.tmp", "w"), indent=1, ensure_ascii=False); os.replace(f"{Q}/queue.json.tmp", f"{Q}/queue.json"); print("added", len(add))
