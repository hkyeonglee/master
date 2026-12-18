"""q24/paper/p_queue_tests_extra.py (12-15): mktestF2.py가 다루지 않는 F2 run의 test 평가 등록(같은 관문: EXPECT_CKPT_SHA·EXPECT_PROTO_CKPT·EXPECT_EID).
대상: 층 배분(HP-i4c0·HP-i0c4·HP-i1c3·HP-i3c1), 희소화(HP-sparseE·HPb-sparseE, Beauty), HPb F2(Beauty).
모델 단위: 그 모델의 대상 셀이 모두 200k 종료(_DONE.json)이고 V-judge 파일이 있을 때만 등록. test beam 20 한 번(PROTO=F2, best.pt = 검증 선택).
기록 q24/testF2_extra_manifest.jsonl. 사용: python p_queue_tests_extra.py [--apply]"""
import json, os, sys, hashlib, time, shutil, glob
ROOT = "/data2/home/hklee/ETC/prefix_bridge"; Q = "sasprop/joint/q24"; PY = "/home/hklee/miniconda3/envs/mvsid/bin/python"; os.chdir(ROOT)
DS = {"Toys": ("ToysRaw2014", "_noshuf7"), "Beauty": ("BeautyRaw2014", "_noshuf"), "Sports": ("SportsRaw2014", "_noshuf7")}
EID = {"Toys": "76f9dbe44de2af74", "Beauty": "414fd986475ee8d0", "Sports": "dcf797410b8d28cb"}
# (run, arch, model, datasets)
T = [("dsXhp40F2", "X_hp40", "HP-i4c0", ("Beauty", "Toys", "Sports")), ("dsXhp04F2", "X_hp04", "HP-i0c4", ("Beauty", "Toys", "Sports")),
     ("dsXhp13F2", "X_hp13", "HP-i1c3", ("Beauty", "Toys")), ("dsXhp31F2", "X_hp31", "HP-i3c1", ("Beauty", "Toys")),
     ("dsHPspE", "HP", "HP-sparseE", ("Beauty",)), ("dsHPbspE", "HPb", "HPb-sparseE", ("Beauty",)), ("dsHPbF2", "HPb", "HPb", ("Beauty",)),
     ("dsHPspE", "HP", "HP-sparseE", ("Toys",)), ("dsHPbspE", "HPb", "HPb-sparseE", ("Toys",)), ("dsHPbF2", "HPb", "HPb", ("Toys",)),
     ("dsXhp13F2", "X_hp13", "HP-i1c3", ("Sports",)), ("dsXhp31F2", "X_hp31", "HP-i3c1", ("Sports",)),   # 12-17 Sports 층 배분
     ("dsXhpgF2", "X_hpg", "HP-global", ("Beauty", "Toys", "Sports"))]   # 12-17 전체 코드 attention ablation(ext/mod_hpg.py)
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
APPLY = "--apply" in sys.argv; MF = f"{Q}/testF2_extra_manifest.jsonl"
done_keys = {json.loads(l)["key"] for l in open(MF)} if os.path.exists(MF) else set()
rows, jobs = [], []
for run, arch, model, dss in T:
    cells = [(d, s) for d in dss for s in (42, 43, 44)]; ok = True
    for d, s in cells:
        ds, sfx = DS[d]; rd = f"runs/fw/{ds}{sfx}/{run}_g{s}"
        if not os.path.exists(f"{rd}/_DONE.json") or json.load(open(f"{rd}/_DONE.json"))["steps_done"] != 200000: ok = False
        elif not os.path.exists(f"{Q}/cases/{ds}/vjudge/{model}__F2__{run}_g{s}__b20.json"): ok = False
    if not ok: print(model, "미완 → 등록 안 함"); continue
    for d, s in cells:
        k = f"{model}_{d}_g{s}"
        if k in done_keys: continue
        ds, sfx = DS[d]; rd = f"runs/fw/{ds}{sfx}/{run}_g{s}"; h = sha(f"{rd}/best.pt")
        assert not glob.glob(f"{Q}/cases/{ds}/test/{model}__F2__{run}_g{s}__b20.*"), k
        cmd = (f"DS={ds} RUNS_SFX={sfx} SEED={s} ARCH={arch} RUN={run} MODEL={model} PROTO=F2 CKPT=best.pt SPLIT=test BEAM24=20 TF=0 EXPECT_CKPT_SHA={h} EXPECT_PROTO_CKPT=F2:best.pt EXPECT_EID={EID[d]} "
               f"{PY} obsgap/tune7.py {Q}/eval24.py > {Q}/logs/eval_test_b20_F2_{run}_{d}_g{s}.log 2>&1")
        jobs.append({"name": f"testF2_{model}_{d}_g{s}", "w": 3.0, "tier": 0.5, "cmd": cmd})
        rows.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "key": k, "dataset": d, "model": model, "seed": s, "F2_ckpt": f"{rd}/best.pt", "F2_sha256": h, "best_step": json.load(open(f"{rd}/_DONE.json"))["best"]["step"]})
for r in rows: print(r["key"], "best", r["best_step"])
if APPLY and rows:
    with open(MF, "a") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in rows]
    q = json.load(open(f"{Q}/queue.json")); have = {j["name"] for j in q["jobs"]}; add = [j for j in jobs if j["name"] not in have]
    shutil.copy2(f"{Q}/queue.json", f"{Q}/queue_snapshots/queue_{time.strftime('%m%d_%H%M%S')}_tests_extra.json"); q["jobs"] += add
    json.dump(q, open(f"{Q}/queue.json.tmp", "w"), indent=1, ensure_ascii=False); os.replace(f"{Q}/queue.json.tmp", f"{Q}/queue.json"); print("added", len(add))
