"""q24 고정 200k 규약(F2) 준비(mkF200.py, 12-13 사용자 결정): 조기 종료 없이 200k step까지 이어 학습, 검증 NDCG@10 최고점(best.pt) 사용.
출발점 = 가장 길게 학습된 기존 run(Lep run이 끝났으면 Lep, 아니면 L_map의 L run)의 마지막 상태(ckpt_latest·best.pt·meta.json 복사, sha256·step assert).
이미 200k에 닿은 run은 공유. 사용: python mkF200.py [--apply] [--models A,HP,...]  → q24/F2_map.json, queue.json. mkLep24.py 방식 그대로(공유 파일 미수정)."""
import json, os, shutil, sys, hashlib, time
ROOT = "/data2/home/hklee/ETC/prefix_bridge"; Q = "sasprop/joint/q24"; PY = "/home/hklee/miniconda3/envs/mvsid/bin/python"; os.chdir(ROOT)
DSS = {"Toys": ("ToysRaw2014", "_noshuf7"), "Beauty": ("BeautyRaw2014", "_noshuf"), "Sports": ("SportsRaw2014", "_noshuf7")}
NAME = {"A": "A", "Aw": "A-param", "B": "B", "HP": "HP", "HE": "HE", "HD": "HD", "HPb": "HPb", "HPx": "HP-no-inter", "HPm": "HP-no-intra", "HPn": "HP-flat-code", "HPxp": "HP-no-inter-pos", "HPl": "HP-last-only", "X_itsa": "TIGER+ITSA", "X_ica": "TIGER+ICA", "X_hctm": "TIGER+HCTM", "SST": "SST"}
WGT = {"A": 4.5, "Aw": 5.0, "B": 5.0, "HP": 7.5, "SST": 6.0, "X_itsa": 4.5, "X_ica": 5.0, "X_hctm": 4.5}
MODELS = ["A", "HP", "B", "Aw", "SST", "X_ica", "X_itsa", "X_hctm"]
for a in sys.argv:
    if a.startswith("--models="): MODELS = a.split("=")[1].split(",")
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
APPLY = "--apply" in sys.argv; Lmap = json.load(open(f"{Q}/L_map.json")); Emap = json.load(open(f"{Q}/Lep_map.json")); P = f"{Q}/F2_map.json"; F = json.load(open(P)) if os.path.exists(P) else {}; jobs = []
for ti, mo in enumerate(MODELS):
    for d, (ds, sfx) in DSS.items():
        tag = "std" if mo == "A" else f"ds{mo}"; script = "fw/train.py" if mo == "A" else (f"{Q}/ext/sst/train_sst.py" if mo == "SST" else "sasprop/joint/q20/t20.py")
        for s in (42, 43, 44):
            key = f"{mo}_{d}_g{s}"
            if key in F or key not in Lmap: continue
            cands = [Lmap[key]["run"]] + ([Emap[key]["run"]] if key in Emap else [])
            best = None
            for r in cands:
                p = f"runs/fw/{ds}{sfx}/{r}/_DONE.json"
                if os.path.exists(p):
                    dn = json.load(open(p))
                    if best is None or dn["steps_done"] >= best[1]["steps_done"]: best = (r, dn)
            if best is None: print("건너뜀(끝난 run 없음)", key); continue
            src_run, dn = best; src = f"runs/fw/{ds}{sfx}/{src_run}"; bs_, sd_ = dn["best"]["step"], dn["steps_done"]
            env0 = dn.get("env_q24") or {}; fast = (env0.get("FAST") == "1") if env0 else (mo in ("HP", "HE", "HD", "HPb"))
            if sd_ >= 200000: F[key] = {"shared": True, "run": src_run, "best_step": bs_, "stop_step": sd_, "method": "shared(이미 200k)"}; continue
            nm = f"{tag}F2"; dst = f"runs/fw/{ds}{sfx}/{nm}_g{s}"
            F[key] = {"shared": False, "run": f"{nm}_g{s}", "from": src_run, "best_step_src": bs_, "stop_step_src": sd_, "fast": fast,
                      "src_ckpt_sha256": sha(f"{src}/ckpt_latest.pt"), "src_best_sha256": sha(f"{src}/best.pt"), "method": "extend(기존 종료 상태에서 200k까지 이어 학습, 조기 종료 없음)"}
            if APPLY and not os.path.exists(dst):
                import torch
                ck = torch.load(f"{src}/ckpt_latest.pt", map_location="cpu", weights_only=False); assert ck["step"] == sd_ and ck["best"]["step"] == bs_, (key, ck["step"], ck["best"])
                os.makedirs(dst); [shutil.copy2(f"{src}/{f}", f"{dst}/{f}") for f in ("ckpt_latest.pt", "best.pt", "meta.json")]
                assert sha(f"{dst}/ckpt_latest.pt") == F[key]["src_ckpt_sha256"] and sha(f"{dst}/best.pt") == F[key]["src_best_sha256"]
            arch = "" if mo in ("A", "SST") else f" --arch {mo}"; evs = f"{Q}/ext/sst/eval_sst.py" if mo == "SST" else f"{Q}/eval24.py"
            lg = f"{Q}/logs/trainF2_{nm}_{d}_g{s}.log"
            ev = f"DS={ds} RUNS_SFX={sfx} SEED={s} ARCH={mo} RUN={nm} MODEL={NAME[mo]} PROTO=F2 CKPT=best.pt SPLIT=vjudge BEAM24=20 TF=0"
            tr = f"{'FAST=1 ' if fast else ''}PATIENCE=0 WINDOW=200000 MAXSTEPS=200000 DS={ds} RUNS_SFX={sfx} {PY} obsgap/tune7.py {script} {nm} {s}{arch}"
            cmd = (f"for i in 1 2 3 4 5 6 7 8; do {tr} >> {lg} 2>&1 && break; tail -40 {lg} | grep -q 'out of memory' || break; sleep 900; done; "
                   f"[ -f {dst}/_DONE.json ] && {ev} {PY} obsgap/tune7.py {evs} > {Q}/logs/eval_vjudge_b20_F2_{nm}_{d}_g{s}.log 2>&1")
            jobs.append({"name": f"{nm}_{d}_g{s}", "w": WGT.get(mo, 7.0), "tier": 1, "cmd": cmd, "_rem": 200000 - sd_})
tot = sum(j["_rem"] for j in jobs)
for k, v in F.items(): print(k, "공유" if v["shared"] else "연장", v.get("stop_step", v.get("stop_step_src")))
print("새 작업", len(jobs), "남은 step %.2fM" % (tot / 1e6))
if APPLY:
    json.dump(F, open(P, "w"), indent=1, ensure_ascii=False)
    q = json.load(open(f"{Q}/queue.json")); have = {j["name"] for j in q["jobs"]}; add = [{k: v for k, v in j.items() if k != "_rem"} for j in jobs if j["name"] not in have]; q["jobs"] += add
    shutil.copy2(f"{Q}/queue.json", f"{Q}/queue_snapshots/queue_" + time.strftime("%m%d_%H%M%S") + "_mkF200.py.json")
    json.dump(q, open(f"{Q}/queue.json.tmp", "w"), indent=1, ensure_ascii=False); os.replace(f"{Q}/queue.json.tmp", f"{Q}/queue.json"); print("added", len(add))
