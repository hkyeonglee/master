"""데이터 특성 기준 사례 분리 → SASRec(BCE)·TIGER(A)·HGR(HP) 성능(12-14). 분리 기준은 모형 출력과 무관(학습 데이터·SID만 사용). F2 test, 3시드 평균.
아이템 단위 관계 = 직전→정답 쌍이 학습에 있음. 코드 단위 관계 = 이력(최근 20)에 정답과 첫 코드가 같은 아이템이 있음. 출력 motiv/data_split_perf_<DS>.json"""
import os, sys, json, glob, collections, numpy as np
sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/fw"); import common as C
R = "/data2/home/hklee/ETC/prefix_bridge"; Q = f"{R}/sasprop/joint/q24"; ds = C.DS; d = ds.replace("Raw2014", ""); SE = (42, 43, 44)
M = {(r["model"], r["dataset"], r["seed"]): r for r in map(json.loads, open(f"{Q}/testF2_manifest.jsonl"))}
def f2(m, s):
    r = M[(m, d, s)]
    if r["reuse_test_file"]: return f"{R}/" + r["reuse_test_file"].replace(".json", ".npz")
    c = glob.glob(f"{Q}/cases/{ds}/test/{m}__F2__*_g{s}__b20.npz"); assert len(c) == 1; return c[0]
Z = {"SASRec": [np.load(f"{Q}/cases/{ds}/test/SASRec__sasrec_g{s}_q24__full.npz", allow_pickle=True) for s in SE], "TIGER": [np.load(f2("A", s), allow_pickle=True) for s in SE], "HGR": [np.load(f2("HP", s), allow_pickle=True) for s in SE]}
z0 = Z["TIGER"][0]; n = len(z0["example_id"])
for m in Z:
    for z in Z[m]: assert (z["example_id"] == z0["example_id"]).all()
rk = lambda z: z["target_rank_within_saved_list"].astype(float) - 1
H = {m: [((rk(z) >= 0) & (rk(z) < 10)).astype(float) for z in Z[m]] for m in Z}; N = {m: [np.where((rk(z) >= 0) & (rk(z) < 10), 1 / np.log2(rk(z).clip(0) + 2), 0.0) for z in Z[m]] for m in Z}
inter, codes, _ = C.load(); cd = np.array([list(codes[i]) for i in range(len(codes))]); x = z0["last_history_item_id"].astype(int); y = z0["target_item_id"].astype(int)
ci = z0["train_pair_count"].astype(int); uid = z0["user_id"]
def hist(u): s = inter[u] if u in inter else inter[int(u)]; return s[:-1][-20:]
c1 = np.array([any(cd[i, 0] == cd[int(y[k]), 0] for i in hist(uid[k])) for k in range(n)])
G = (("전체", np.ones(n, bool)), ("아이템 관계 O · 코드 관계 O", (ci > 0) & c1), ("아이템 관계 O · 코드 관계 X", (ci > 0) & ~c1), ("아이템 관계 X · 코드 관계 O", (ci == 0) & c1), ("아이템 관계 X · 코드 관계 X", (ci == 0) & ~c1), ("아이템 관계 O (합)", ci > 0), ("코드 관계 O (합)", c1))
rng = np.random.default_rng(20261213); W = rng.multinomial(n, np.ones(n) / n, size=10000).astype(np.float32); out = {}
def ci_(V, a, b, mk):
    dv = np.mean([V[a][k] - V[b][k] for k in range(3)], 0) * mk; bs = (W @ dv.astype(np.float32)) / (W @ mk.astype(np.float32)); return [float(dv.sum() / mk.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
print(f"== {d}\n| 구간 | 사례 수 (비율) | SASRec | TIGER | HGR | TIGER − SASRec [CI] | HGR − TIGER [CI] |")
for g, mk in G:
    r = {"n": int(mk.sum()), "share": float(mk.mean())}
    for met, V in (("N10", N), ("H10", H)): r[met] = {m: float(np.mean([v[mk].mean() for v in V[m]])) for m in V}; r[met]["T-S"] = ci_(V, "TIGER", "SASRec", mk); r[met]["H-T"] = ci_(V, "HGR", "TIGER", mk)
    out[g] = r; a = r["N10"]; print(f"| {g} | {r['n']:,} ({r['share']:.1%}) | {a['SASRec']:.4f} | {a['TIGER']:.4f} | {a['HGR']:.4f} | {a['T-S'][0]:+.4f} [{a['T-S'][1]:+.4f},{a['T-S'][2]:+.4f}] | {a['H-T'][0]:+.4f} [{a['H-T'][1]:+.4f},{a['H-T'][2]:+.4f}] |")
json.dump({"ds": ds, "groups": out}, open(f"{Q}/motiv/data_split_perf_{d}.json", "w"), ensure_ascii=False, indent=1)
