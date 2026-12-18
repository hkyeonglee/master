"""규약 F2(200k 고정, 조기 종료 없음) test 생성(mktestF2.py, 12-14). mktestLep24.py와 같은 관문(EXPECT_CKPT_SHA·EXPECT_PROTO_CKPT·EXPECT_EID)을 쓴다.
모델 단위: 한 모델의 9셀(3데이터셋×3시드)이 모두 200k 종료(_DONE.json, 공유 셀은 기존 200k run)이고 V-judge 파일이 있을 때만 그 모델을 등록한다.
셀마다 F2 best.pt의 sha256을 기록하고, 같은 sha의 기존 test 파일(beam 20)이 있으면 재평가 없이 그 파일을 쓴다. 없으면 test beam 20을 한 번만 평가(PROTO=F2).
기록 q24/testF2_manifest.jsonl. 사용: python mktestF2.py [--apply]"""
import json, os, sys, hashlib, time, shutil, glob
ROOT = "/data2/home/hklee/ETC/prefix_bridge"; Q = "sasprop/joint/q24"; PY = "/home/hklee/miniconda3/envs/mvsid/bin/python"; os.chdir(ROOT)
DS = {"Toys": ("ToysRaw2014", "_noshuf7"), "Beauty": ("BeautyRaw2014", "_noshuf"), "Sports": ("SportsRaw2014", "_noshuf7")}
EID = {"Toys": "76f9dbe44de2af74", "Beauty": "414fd986475ee8d0", "Sports": "dcf797410b8d28cb"}
NAME = {"A": "A", "Aw": "A-param", "B": "B", "HP": "HP", "HE": "HE", "HD": "HD", "HPb": "HPb", "HPx": "HP-no-inter", "HPm": "HP-no-intra", "HPn": "HP-flat-code", "HPxp": "HP-no-inter-pos", "HPl": "HP-last-only", "X_itsa": "TIGER+ITSA", "X_ica": "TIGER+ICA", "X_hctm": "TIGER+HCTM", "SST": "SST"}
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
E = json.load(open(f"{Q}/F2_map.json")); APPLY = "--apply" in sys.argv; MF = f"{Q}/testF2_manifest.jsonl"
done_keys = {json.loads(l)["key"] for l in open(MF)} if os.path.exists(MF) else set()
by = {}
for k in E: by.setdefault(k.rsplit("_", 2)[0], []).append(k)
rows, jobs = [], []
for mo, ks in by.items():
    if all(k in done_keys for k in ks): continue
    ok = len(ks) == 9
    for k in ks:
        _, d, g = k.rsplit("_", 2); ds, sfx = DS[d]; rd = f"runs/fw/{ds}{sfx}/{E[k]['run']}"
        if not os.path.exists(f"{rd}/_DONE.json") or json.load(open(f"{rd}/_DONE.json"))["steps_done"] != 200000: ok = False
        elif not E[k]["shared"] and not glob.glob(f"{Q}/cases/{ds}/vjudge/{NAME[mo]}__F2__*_{g}__b20.json"): ok = False
    if not ok: continue
    for k in ks:
        if k in done_keys: continue
        _, d, g = k.rsplit("_", 2); s = int(g[1:]); ds, sfx = DS[d]; rd = f"runs/fw/{ds}{sfx}/{E[k]['run']}"; run = E[k]["run"].rsplit("_g", 1)[0]; h = sha(f"{rd}/best.pt")
        reuse = [f for f in glob.glob(f"{Q}/cases/{ds}/test/{NAME[mo]}__*_{g}__b20.json") if json.load(open(f))["checkpoint_hash"] == h]
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "key": k, "dataset": d, "model": NAME[mo], "seed": s, "F2_ckpt": f"{rd}/best.pt", "F2_sha256": h, "best_step": json.load(open(f"{rd}/_DONE.json"))["best"]["step"], "reuse_test_file": reuse[0] if reuse else None}
        if not reuse:
            tf = 1 if mo in ("A", "B", "HP", "HPb") else 0
            cmd = (f"DS={ds} RUNS_SFX={sfx} SEED={s} ARCH={mo} RUN={run} MODEL={NAME[mo]} PROTO=F2 CKPT=best.pt SPLIT=test BEAM24=20 TF={tf} EXPECT_CKPT_SHA={h} EXPECT_PROTO_CKPT=F2:best.pt EXPECT_EID={EID[d]} "
                   f"{PY} obsgap/tune7.py {Q + '/ext/sst/eval_sst.py' if mo == 'SST' else Q + '/eval24.py'} > {Q}/logs/eval_test_b20_F2_{run}_{d}_g{s}.log 2>&1")
            jobs.append({"name": f"testF2_{NAME[mo]}_{d}_g{s}", "w": 3.0, "tier": 0.5, "cmd": cmd})
        rows.append(row)
for r in rows: print(r["key"], "best", r["best_step"], "기존 test 파일 재사용" if r["reuse_test_file"] else "새 체크포인트 → test 평가")
if APPLY and rows:
    with open(MF, "a") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in rows]
    q = json.load(open(f"{Q}/queue.json")); have = {j["name"] for j in q["jobs"]}; add = [j for j in jobs if j["name"] not in have]
    shutil.copy2(f"{Q}/queue.json", f"{Q}/queue_snapshots/queue_{time.strftime('%m%d_%H%M%S')}_mktestF2.json"); q["jobs"] += add
    json.dump(q, open(f"{Q}/queue.json.tmp", "w"), indent=1, ensure_ascii=False); os.replace(f"{Q}/queue.json.tmp", f"{Q}/queue.json"); print("added", [j["name"] for j in add])
