"""q24/paper/f2_layers.py (12-15): encoder 층 배분(IPE-ICE) F2 test 비교. 2-2 = HGR(HP). 9(또는 6)셀이 다 있는 변형만. 차이 = 변형 − 2-2, 사용자 단위 paired bootstrap 10,000회.
출력 paper/f2_layers.json"""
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
    base = [load("HP", d, s) for s in SE]; n = len(base[0]["N10"]); rng = np.random.default_rng(20261213); W = rng.multinomial(n, np.ones(n) / n, size=10000).astype(np.float32)
    print(f"== {d} | R@5 N@5 R@10 N@10 | N@10 sd | 변형−2-2 N@10 [CI] 시드별 | best step")
    print("  2-2 (HGR) | " + " ".join("%.4f" % np.mean([b[k].mean() for b in base]) for k in ("R5", "N5", "R10", "N10")) + " | %.4f" % np.std([b["N10"].mean() for b in base], ddof=1))
    for name, m in (("4-0", "HP-i4c0"), ("3-1", "HP-i3c1"), ("1-3", "HP-i1c3"), ("0-4", "HP-i0c4")):
        v = [load(m, d, s) for s in SE]
        if any(x is None for x in v): continue
        x = np.mean([a["N10"] - b["N10"] for a, b in zip(v, base)], 0); bs = W @ x.astype(np.float32) / n; sd = [float(a["N10"].mean() - b["N10"].mean()) for a, b in zip(v, base)]
        r = {k: float(np.mean([a[k].mean() for a in v])) for k in ("R5", "N5", "R10", "N10")}; r.update(sd=float(np.std([a["N10"].mean() for a in v], ddof=1)), diff=float(x.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], seed_diff=sd, best=[MAN[(m, d, s)]["best_step"] for s in SE])
        out.setdefault(d, {})[name] = r
        print(f"  {name} | " + " ".join("%.4f" % r[k] for k in ("R5", "N5", "R10", "N10")) + f" | {r['sd']:.4f} | {r['diff']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] " + " ".join("%+.4f" % t for t in sd) + " | " + "/".join(f"{b//1000}k" for b in r["best"]))
json.dump(out, open(f"{Q}/paper/f2_layers.json", "w"), ensure_ascii=False, indent=1)
