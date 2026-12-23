"""q24/ext/etghgr/p_queue_hgrj_tests.py: hgrj(HGR + 토크나이저 공동 학습)와 ETEGRec-bb4(골격 일치 판)의 test 18개를 관문 경로로 queue.json에 추가(--apply 없으면 출력만).
체크포인트·SID 색인 해시는 각 실행의 _DONE.json final(검증으로만 고른 것)에서 읽어 EXPECT_*로 고정. 사전 고정 비교: 주 = hgrj − ETEGRec-bb4, 보조 = hgrj − ETEGRec 공식, hgrj − 기존 HGR."""
import os, sys, json, time, shutil
Q = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24"; PY = "/home/hklee/miniconda3/envs/mvsid/bin/python -I"; LG = "sasprop/joint/q24/logs"
DSS = {"Sports": ("SportsRaw2014", "_noshuf7", "dcf797410b8d28cb"), "Beauty": ("BeautyRaw2014", "_noshuf", "414fd986475ee8d0"), "Toys": ("ToysRaw2014", "_noshuf7", "76f9dbe44de2af74")}
VAR = [("hgrj", "HGR+JointTok", "sasprop/joint/q24/ext/etghgr/hgrj.py", "sasprop/joint/q24/ext/etghgr/runs", "ext/etghgr/runs"),
       ("etegrec_bb4", "ETEGRec-bb4", "sasprop/joint/q24/ext/etegrec/bb4.py", "sasprop/joint/q24/ext/etegrec/runs", "ext/etegrec/runs")]
jobs = []
for run, model, wrap, out, rel in VAR:
    for d, (ds, sfx, eid) in DSS.items():
        for s in (42, 43, 44):
            f = json.load(open(f"{Q}/{rel}/{ds}/{run}_g{s}/_DONE.json")); assert not f.get("smoke") and f["seed"] == s and f["ds"] == ds; fin = f["final"]
            assert os.path.exists(f"{Q}/cases/{ds}/vjudge/{model}__official__{run}_g{s}__b20.json"), "V-judge 먼저"
            assert not os.path.exists(f"{Q}/cases/{ds}/test/{model}__official__{run}_g{s}__b20.npz"), "test 결과가 이미 있음"
            cmd = (f"DS={ds} RUNS_SFX={sfx} SEED={s} RUN={run} MODEL={model} PROTO=official SPLIT=test ALLOW_TEST=1 BEAM24=20 EXPECT_CKPT_SHA={fin['ckpt_sha256']} EXPECT_CODE_SHA={fin['code_sha']} EXPECT_EID={eid} "
                   f"{PY} obsgap/tune7.py {wrap} eval_etegrec.py --out {out} > {LG}/eval_test_b20_official_{run}_{d}_g{s}.log 2>&1")
            jobs.append({"name": f"test_b20_official_{model}_{d}_g{s}", "w": 3.0, "tier": 1, "cmd": cmd})
for j in jobs: print(j["name"])
if "--apply" in sys.argv:
    q = json.load(open(f"{Q}/queue.json")); names = {j["name"] for j in q["jobs"]}; assert not names & {j["name"] for j in jobs}, "이미 등록됨"
    shutil.copyfile(f"{Q}/queue.json", f"{Q}/queue_snapshots/queue_{time.strftime('%Y%m%d_%H%M%S')}_p_queue_hgrj_tests.py.json")
    q["jobs"] += jobs; json.dump(q, open(f"{Q}/queue.json.tmp", "w"), ensure_ascii=False, indent=1); os.replace(f"{Q}/queue.json.tmp", f"{Q}/queue.json"); print("applied", len(jobs))
