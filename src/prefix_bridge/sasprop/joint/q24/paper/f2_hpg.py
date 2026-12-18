"""q24/paper/f2_hpg.py (12-17): 전체 코드 attention ablation(HP-global) F2 test 비교(f2_layers.py의 load 재사용). 2-2 = HGR(HP). 9(또는 6)셀이 다 있는 변형만. 차이 = 변형 − 2-2, 사용자 단위 paired bootstrap 10,000회.
출력 paper/f2_hpg.json"""
import json, glob, numpy as np
R = "/data2/home/hklee/ETC/prefix_bridge"; Q = f"{R}/sasprop/joint/q24"; DS = {"Beauty": "BeautyRaw2014", "Toys": "ToysRaw2014", "Sports": "SportsRaw2014"}; SE = (42, 43, 44)
MAN = {}
for fn in ("testF2_manifest.jsonl", "testF2_extra_manifest.jsonl"):
    for l in open(f"{Q}/{fn}"):
        r = json.loads(l); MAN[(r["model"], r["dataset"], r["seed"])] = r
def load(m, d, s):
    r = MAN.get((m, d, s))
    if r is None: return None
    if r.get("reuse_test_file"): f = f"{R}/" + r["reuse_test_file"].replace(".json", ".npz")
    else:
        c = glob.glob(f"{Q}/cases/{DS[d]}/test/{m}__F2__*_g{s}__b20.npz")
        if len(c) != 1: return None
        f = c[0]
    assert json.load(open(f.replace(".npz", ".json")))["checkpoint_hash"] == r["F2_sha256"], f
    rk = np.load(f, allow_pickle=True)["target_rank_within_saved_list"].astype(float) - 1; o = {}
    for k in (5, 10):
        h = (rk >= 0) & (rk < k); o[f"R{k}"] = h.astype(float); o[f"N{k}"] = np.where(h, 1 / np.log2(rk.clip(0) + 2), 0.0)
    return o
out = {}
for d in DS:
    M = {m: [load(m, d, s) for s in SE] for m in ("HP", "HPb", "HP-global", "A")}; assert all(x is not None for v in M.values() for x in v), d
    n = len(M["HP"][0]["N10"]); rng = np.random.default_rng(20261213); W = rng.multinomial(n, np.ones(n) / n, size=10000).astype(np.float32); out[d] = {}
    for m in M: out[d][m] = {k: float(np.mean([a[k].mean() for a in M[m]])) for k in ("R5", "N5", "R10", "N10")}; out[d][m]["sd"] = float(np.std([a["N10"].mean() for a in M[m]], ddof=1)); print(d, m, " ".join("%.4f" % out[d][m][k] for k in ("R5", "N5", "R10", "N10")), "sd %.4f" % out[d][m]["sd"])
    for b in ("HP", "HPb", "A"):
        x = np.mean([p["N10"] - q["N10"] for p, q in zip(M["HP-global"], M[b])], 0); bs = W @ x.astype(np.float32) / n; sd = [float(p["N10"].mean() - q["N10"].mean()) for p, q in zip(M["HP-global"], M[b])]
        out[d][f"global-{b}"] = dict(diff=float(x.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], seed_diff=sd)
        print(f"   HP-global − {b}: {x.mean():+.4f} [{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}] " + " ".join("%+.4f" % t for t in sd))
json.dump(out, open(f"{Q}/paper/f2_hpg.json", "w"), ensure_ascii=False, indent=1)
