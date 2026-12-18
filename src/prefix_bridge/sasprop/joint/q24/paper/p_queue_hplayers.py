"""encoder 층 배분 변형(hp13·hp31·hp40·hp04) F2 학습 + V-judge 등록(12-14). Beauty·Toys × 시드 42~44 = 24개, tier 3.2(본문 ablation 뒤, Aw 앞). 사용: python paper/p_queue_hplayers.py [--apply]"""
import json, os, shutil, sys, time
Q = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24"; PY = "/home/hklee/miniconda3/envs/mvsid/bin/python"; jobs = []
for kind, name in (("hp13", "HP-i1c3"), ("hp31", "HP-i3c1"), ("hp40", "HP-i4c0"), ("hp04", "HP-i0c4")):
    for ds, d, sfx in (("BeautyRaw2014", "Beauty", "_noshuf"), ("ToysRaw2014", "Toys", "_noshuf7")):
        for s in (42, 43, 44):
            run = f"dsX{kind}F2"; lg = f"sasprop/joint/q24/logs/trainF2_{run}_{d}_g{s}.log"
            tr = f"FAST=1 PATIENCE=0 WINDOW=200000 MAXSTEPS=200000 DS={ds} RUNS_SFX={sfx} {PY} obsgap/tune7.py sasprop/joint/q20/t20.py {run} {s} --arch X_{kind} >> {lg} 2>&1"
            cmd = (f"for i in 1 2 3 4 5 6 7 8; do {tr} && break; tail -40 {lg} | grep -q 'out of memory' || break; sleep 900; done; [ -f runs/fw/{ds}{sfx}/{run}_g{s}/_DONE.json ] && "
                   f"DS={ds} RUNS_SFX={sfx} SEED={s} ARCH=X_{kind} RUN={run} MODEL={name} PROTO=F2 CKPT=best.pt SPLIT=vjudge BEAM24=20 TF=0 {PY} obsgap/tune7.py sasprop/joint/q24/eval24.py > sasprop/joint/q24/logs/eval_vjudge_b20_F2_{run}_{d}_g{s}.log 2>&1")
            jobs.append({"name": f"{run}_{d}_g{s}", "w": 7.0, "tier": 3.2, "cmd": cmd})
print(len(jobs), jobs[0]["cmd"])
if "--apply" in sys.argv:
    q = json.load(open(f"{Q}/queue.json")); have = {j["name"] for j in q["jobs"]}; add = [j for j in jobs if j["name"] not in have]; q["jobs"] += add
    shutil.copy2(f"{Q}/queue.json", f"{Q}/queue_snapshots/queue_" + time.strftime("%m%d_%H%M%S") + "_p_queue_hplayers.py.json")
    json.dump(q, open(f"{Q}/queue.json.tmp", "w"), indent=1, ensure_ascii=False); os.replace(f"{Q}/queue.json.tmp", f"{Q}/queue.json"); print("added", len(add))
