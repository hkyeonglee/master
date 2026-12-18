"""q24/paper/p_f2_report.py (12-14): 규약 F2 test 결과 요약(모델별). testF2_manifest.jsonl의 셀만 읽는다. 9셀이 다 있을 때만 3시드 평균을 낸다.
사용: python p_f2_report.py            → test 파일 9개가 다 있는 모델 목록
      python p_f2_report.py <모델명>   → F2 수치와 이전 규약(Lep 있으면 Lep, 없으면 L) 수치"""
import json, os, sys, glob, numpy as np
Q = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24"; DS = {"Beauty": "BeautyRaw2014", "Toys": "ToysRaw2014", "Sports": "SportsRaw2014"}
M = {}
for l in open(f"{Q}/testF2_manifest.jsonl") if os.path.exists(f"{Q}/testF2_manifest.jsonl") else []:
    r = json.loads(l); M.setdefault(r["model"], {})[(r["dataset"], r["seed"])] = r
def f2file(r):
    if r["reuse_test_file"]: return "/data2/home/hklee/ETC/prefix_bridge/" + r["reuse_test_file"].replace(".json", ".npz")
    c = glob.glob(f"{Q}/cases/{DS[r['dataset']]}/test/{r['model']}__F2__*_g{r['seed']}__b20.npz")
    if len(c) != 1: return None
    assert json.load(open(c[0].replace(".npz", ".json")))["checkpoint_hash"] == r["F2_sha256"], c; return c[0]
def oldfile(m, d, s):
    for p in ("Lep", "L"):
        c = glob.glob(f"{Q}/cases/{DS[d]}/test/{m}__{p}__*_g{s}__b20.npz")
        if c: assert len(c) == 1, c; return c[0]
def met(f):
    rk = np.load(f, allow_pickle=True)["target_rank_within_saved_list"].astype(float) - 1; o = []
    for k in (5, 10):
        h = (rk >= 0) & (rk < k); o += [h.mean(), np.where(h, 1 / np.log2(rk.clip(0) + 2), 0.0).mean()]
    return o   # R5 N5 R10 N10
ready = [m for m, c in M.items() if len(c) == 9 and all(f2file(r) and os.path.exists(f2file(r)) for r in c.values())]
if len(sys.argv) < 2: print(" ".join(ready)); sys.exit()
m = sys.argv[1]; assert m in ready, (m, "미완")
print("| 데이터셋 | 규약 | R@5 | N@5 | R@10 | N@10 | N@10 sd | best step(42/43/44) |"); print("|---|---|---|---|---|---|---|---|")
for d in DS:
    a = np.array([met(f2file(M[m][(d, s)])) for s in (42, 43, 44)]); b = np.array([met(oldfile(m, d, s)) for s in (42, 43, 44)])
    print(f"| {d} | F2(200k) | " + " | ".join("%.4f" % v for v in a.mean(0)) + " | %.4f | " % a[:, 3].std(ddof=1) + "/".join(str(M[m][(d, s)]["best_step"] // 1000) + "k" for s in (42, 43, 44)) + " |")
    print(f"| {d} | 이전 | " + " | ".join("%.4f" % v for v in b.mean(0)) + " | %.4f | |" % b[:, 3].std(ddof=1))
    print(f"| {d} | 차이 | " + " | ".join("%+.4f" % v for v in (a - b).mean(0)) + " | | 시드별 N@10 " + " ".join("%+.4f" % v for v in (a - b)[:, 3]) + " |")
