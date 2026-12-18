#!/bin/bash
# 주 규약(F2) 체크포인트 18셀: 체크포인트가 이전 분석과 같은 셀은 기존 출력 복사, 다른 HP 6셀만 재추출(out_F2/). 집계 SUMMARY_F2.json.
cd /data2/home/hklee/ETC/prefix_bridge; PY=/home/hklee/miniconda3/envs/mvsid/bin/python; Q=sasprop/joint/q24
$PY - <<'P' > $Q/attn/cells_f2.txt
import json, glob, os, shutil
Q = "sasprop/joint/q24"; DS = {"Beauty": "BeautyRaw2014", "Toys": "ToysRaw2014", "Sports": "SportsRaw2014"}
for r in map(json.loads, open(f"{Q}/testF2_manifest.jsonl")):
    if r["model"] not in ("A", "HP"): continue
    dd = DS[r["dataset"]]; s = r["seed"]; old = f"{Q}/attn/out/{dd}/{r['model']}_g{s}"; new = f"{Q}/attn/out_F2/{dd}/{r['model']}_g{s}"; os.makedirs(os.path.dirname(new), exist_ok=True)
    if json.load(open(old + ".json"))["checkpoint_hash"] == r["F2_sha256"]:
        [shutil.copy2(old + e, new + e) for e in (".npz", ".json") if not os.path.exists(new + e)]
    elif not os.path.exists(new + ".json"):
        c = glob.glob(f"{Q}/cases/{dd}/test/{r['model']}__F2__*_g{s}__b20.json"); assert len(c) == 1 and json.load(open(c[0]))["checkpoint_hash"] == r["F2_sha256"]
        print(dd, r["model"], s, os.path.abspath(c[0]))
P
while read ds mo seed cj; do
  sfx=_noshuf7; [ $ds = BeautyRaw2014 ] && sfx=_noshuf
  DS=$ds RUNS_SFX=$sfx SEED=$seed CASEJSON=$cj CUDA_VISIBLE_DEVICES=${GPU:-0} $PY obsgap/tune7.py $Q/attn/attn24_f2.py > $Q/attn/logs/F2_${ds}_${mo}_g${seed}.log 2>&1
  tail -n 1 $Q/attn/logs/F2_${ds}_${mo}_g${seed}.log | cut -c1-160
done < $Q/attn/cells_f2.txt
sed -e 's|/q24/attn"|/q24/attn"; OUTD = "out_F2"|' -e 's|{Q}/out/|{Q}/out_F2/|g' -e 's|SUMMARY.json|SUMMARY_F2.json|g' $Q/attn/agg_attn.py > $Q/attn/agg_attn_f2.py
$PY $Q/attn/agg_attn_f2.py > $Q/attn/logs/agg_f2.log 2>&1; tail -n 2 $Q/attn/logs/agg_f2.log | cut -c1-200
echo ALLDONE
