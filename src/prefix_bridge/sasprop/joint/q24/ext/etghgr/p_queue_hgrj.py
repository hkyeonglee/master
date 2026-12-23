"""q24/ext/etghgr/p_queue_hgrj.py: "HGR + 토크나이저 공동 학습"(hgrj) 학습 + V-judge 9개를 queue.json에 추가(--apply 없으면 출력만). 3 데이터셋 × 시드 42·43·44.
한 작업 = hgrj.py run_etegrec.py(공식 교대 학습 → finetune, 사전 학습 RQ-VAE는 ETEGRec 기준선과 같은 파일) → _DONE.json 확인 → hgrj.py eval_etegrec.py(V-judge). test는 등록하지 않는다(p_queue_hgrj_tests.py, 관문 경로)."""
import os, sys, json, time, shutil
Q = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24"; PY = "/home/hklee/miniconda3/envs/mvsid/bin/python -I"; W = "sasprop/joint/q24/ext/etghgr"; LG = "sasprop/joint/q24/logs"
DSS = {"Sports": ("SportsRaw2014", "_noshuf7"), "Beauty": ("BeautyRaw2014", "_noshuf"), "Toys": ("ToysRaw2014", "_noshuf7")}; jobs = []
for d, (ds, sfx) in DSS.items():
    for s in (42, 43, 44):
        env = f"DS={ds} RUNS_SFX={sfx} SEED={s}"; rd = f"{W}/runs/{ds}/hgrj_g{s}"
        cmd = (f"{env} {PY} obsgap/tune7.py {W}/hgrj.py run_etegrec.py --run hgrj --out {W}/runs > {LG}/train_hgrj_{d}_g{s}.log 2>&1 && [ -f {rd}/_DONE.json ] && "
               f"{env} RUN=hgrj MODEL=HGR+JointTok PROTO=official SPLIT=vjudge BEAM24=20 {PY} obsgap/tune7.py {W}/hgrj.py eval_etegrec.py --out {W}/runs > {LG}/eval_vjudge_b20_official_hgrj_{d}_g{s}.log 2>&1")
        jobs.append({"name": f"hgrj_{d}_g{s}", "w": 5.5, "tier": 0.9, "cmd": cmd})
for j in jobs: print(j["name"], j["w"], j["tier"])
if "--apply" in sys.argv:
    q = json.load(open(f"{Q}/queue.json")); names = {j["name"] for j in q["jobs"]}; assert not names & {j["name"] for j in jobs}, "이미 등록됨"
    shutil.copyfile(f"{Q}/queue.json", f"{Q}/queue_snapshots/queue_{time.strftime('%Y%m%d_%H%M%S')}_p_queue_hgrj.py.json")
    q["jobs"] += jobs; json.dump(q, open(f"{Q}/queue.json.tmp", "w"), ensure_ascii=False, indent=1); os.replace(f"{Q}/queue.json.tmp", f"{Q}/queue.json"); print("applied", len(jobs))
