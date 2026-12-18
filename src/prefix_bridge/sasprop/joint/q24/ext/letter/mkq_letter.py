"""LETTER-TIGER 대기열 명령 초안 출력(mkq_letter.py). queue.json은 고치지 않고 표준 출력에 작업 JSON만 낸다(주 실행자가 검토 후 끼워 넣음).
등록부(letter_index_registry.jsonl)에 있는 데이터셋은 실제 색인 경로·sha256을, 없는 데이터셋은 <INDEX_..>/<SHA_..> 자리표시를 넣는다.
규약: 주 규약 L(IMPL_BRIEF 공통 규약) + TAU=0.7 고정 + arch A0(표준 TIGER와 state_dict·logit 동일) + TOKIDX = LETTER 4단계 색인.
RUNS_SFX: Toys/Sports `_noshuf7_q24letter4`, Beauty `_noshuf_q24letter4`(기존 폴더와 겹치지 않음). run 이름 letter4. 평가: eval_letter.py로 L(best.pt)·P0(best_p0.pt) V-judge.
사용법: python q24/ext/letter/mkq_letter.py [--tier 1]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib_letter as LL
ap = argparse.ArgumentParser(); ap.add_argument("--tier", type=int, default=1); ap.add_argument("--w", type=float, default=7.0); a = ap.parse_args()
PY = "/home/hklee/miniconda3/envs/mvsid/bin/python"; LD = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24/ext/letter"
DSS = [("ToysRaw2014", "Toys", "_noshuf7_q24letter4", 100000), ("BeautyRaw2014", "Beauty", "_noshuf_q24letter4", 200000), ("SportsRaw2014", "Sports", "_noshuf7_q24letter4", 200000)]
jobs = []
for seed in (42, 43, 44):
    for ds, sh, sfx, cap in DSS:
        reg = LL.load_registry(f"{LD}/letter_index_registry.jsonl", ds)
        idx, sha = (reg["index"], reg["sha256"]) if reg else (f"<INDEX_{sh}>", f"<SHA_{sh}>")
        tr = (f"FAST=1 PATIENCE=0 WINDOW=20000 MAXSTEPS=200000 P0SHADOW=1 P0CAP={cap} MILESTONES=10000,20000,30000,50000,85000,120000 TAU=0.7 TOKIDX={idx} DS={ds} RUNS_SFX={sfx} "
              f"{PY} obsgap/tune7.py sasprop/joint/q20/t20.py letter4 {seed} --arch A0 > sasprop/joint/q24/logs/train_letter4_{sh}_g{seed}.log 2>&1")
        ev = lambda proto, ckf: (f"TOKIDX={idx} DS={ds} RUNS_SFX={sfx} SEED={seed} ARCH=A0 RUN=letter4 MODEL=LETTER-TIGER PROTO={proto} CKPT={ckf} SPLIT=vjudge BEAM24=20 TF=0 "
                                 f"{PY} obsgap/tune7.py sasprop/joint/q24/ext/letter/eval_letter.py --index {idx} --sha256 {sha} > sasprop/joint/q24/logs/eval_vjudge_b20_{proto}_letter4_{sh}_g{seed}.log 2>&1")
        cmd = f"{tr} && [ -f runs/fw/{ds}{sfx}/letter4_g{seed}/_DONE.json ] && {ev('L', 'best.pt')} ; {ev('P0', 'best_p0.pt')}"
        jobs.append({"name": f"letter4_{sh}_g{seed}", "w": a.w, "tier": a.tier, "cmd": cmd})
print(json.dumps({"prep_cpu": [f"cd /data2/home/hklee/ETC/prefix_bridge && {PY} sasprop/joint/q24/ext/letter/register_letter.py --ds {ds}" for ds, _, _, _ in DSS], "jobs": jobs}, ensure_ascii=False, indent=1))
