"""ETEGRec 대기열 명령 초안 생성(mkq_etegrec.py). queue.json은 고치지 않는다. 출력: queue_draft_etegrec.json(학습 + V-judge 평가 9줄), queue_draft_etegrec_test.json(test 평가 9줄, 관문 통과 뒤 사용).
test 초안의 EXPECT_CKPT_SHA·EXPECT_CODE_SHA는 해당 run의 _DONE.json이 있으면 채우고, 없으면 자리표시(<...>)로 둔다(학습 뒤 다시 실행). 사용법: python -I mkq_etegrec.py [--tier 1] [--w 7.0]"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--tier", type=int, default=1); ap.add_argument("--w", type=float, default=7.0); ap.add_argument("--w_test", type=float, default=3.0); A = ap.parse_args()
PY = "/home/hklee/miniconda3/envs/mvsid/bin/python -I"; E = "sasprop/joint/q24/ext/etegrec"; LG = "sasprop/joint/q24/logs"
DSS = {"Toys": ("ToysRaw2014", "_noshuf7", "76f9dbe44de2af74"), "Beauty": ("BeautyRaw2014", "_noshuf", "414fd986475ee8d0"), "Sports": ("SportsRaw2014", "_noshuf7", "dcf797410b8d28cb")}   # EXPECT_EID = q24/test_manifest.jsonl의 expected_eid_prefix
tr, te, pre = [], [], []
for d, (ds, sfx, eid) in DSS.items():
    pre.append({"name": f"etegrec_pretrain_{d}", "w": 2.0, "tier": A.tier, "cmd": f"DS={ds} RUNS_SFX={sfx} {PY} obsgap/tune7.py {E}/pretrain_rqvae.py > {LG}/pretrain_etegrec_{d}.log 2>&1"})
    for s in (42, 43, 44):
        env = f"DS={ds} RUNS_SFX={sfx}"; rd = f"{E}/runs/{ds}/etegrec_g{s}"
        cmd = (f"{env} {PY} obsgap/tune7.py {E}/pretrain_rqvae.py > {LG}/pretrain_etegrec_{d}_g{s}.log 2>&1 && "
               f"{env} SEED={s} {PY} obsgap/tune7.py {E}/run_etegrec.py > {LG}/train_etegrec_{d}_g{s}.log 2>&1 && [ -f {rd}/_DONE.json ] && "
               f"{env} SEED={s} RUN=etegrec MODEL=ETEGRec PROTO=official SPLIT=vjudge BEAM24=20 {PY} obsgap/tune7.py {E}/eval_etegrec.py > {LG}/eval_vjudge_b20_official_etegrec_{d}_g{s}.log 2>&1")
        tr.append({"name": f"etegrec_{d}_g{s}", "w": A.w, "tier": A.tier, "cmd": cmd})
        dj = f"{HERE}/runs/{ds}/etegrec_g{s}/_DONE.json"; fin = json.load(open(dj))["final"] if os.path.exists(dj) else None
        ck, cs = (fin["ckpt_sha256"], fin["code_sha"]) if fin else (f"<CKPT_SHA_{d}_g{s}>", f"<CODE_SHA_{d}_g{s}>")
        te.append({"name": f"test_b20_official_ETEGRec_{d}_g{s}", "w": A.w_test, "tier": A.tier,
                   "cmd": f"{env} SEED={s} RUN=etegrec MODEL=ETEGRec PROTO=official SPLIT=test ALLOW_TEST=1 BEAM24=20 EXPECT_CKPT_SHA={ck} EXPECT_CODE_SHA={cs} EXPECT_EID={eid} {PY} obsgap/tune7.py {E}/eval_etegrec.py > {LG}/eval_test_b20_official_etegrec_{d}_g{s}.log 2>&1"})
for fn, js in (("queue_draft_etegrec.json", tr), ("queue_draft_etegrec_test.json", te), ("queue_draft_etegrec_pretrain.json", pre)):   # pretrain = 선택 사항(사전 학습만 먼저 돌려 코드 사용 현황을 볼 때)
    open(f"{HERE}/{fn}", "w").write("\n".join(json.dumps(j, ensure_ascii=False) for j in js) + "\n"); print(fn, len(js))
