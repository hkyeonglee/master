"""ETEGRec(공식 설정, 기존 test 사례 파일) 대 HGR·TIGER를 관계 유형·정답 빈도별로 분해(12-22, 새 실행 없음).
구간 정의는 defense_rel.py 주 정의와 동일(코드 관계는 TIGER·HGR이 쓰는 SID 기준; ETEGRec은 자체 SID를 쓰므로 그 SID 기준은 아님).
출력 motiv/defense/etg_<DS>.json"""
import os, sys, json, glob, collections, numpy as np
sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/fw"); import common as C
R = "/data2/home/hklee/ETC/prefix_bridge"; Q = f"{R}/sasprop/joint/q24"; ds = C.DS; d = ds.replace("Raw2014", ""); SE = (42, 43, 44)
M = {(r["model"], r["dataset"], r["seed"]): r for r in map(json.loads, open(f"{Q}/testF2_manifest.jsonl"))}
def f2(m, s):
    r = M[(m, d, s)]
    if r["reuse_test_file"]: return f"{R}/" + r["reuse_test_file"].replace(".json", ".npz")
    c = glob.glob(f"{Q}/cases/{ds}/test/{m}__F2__*_g{s}__b20.npz"); assert len(c) == 1; return c[0]
Z = {"ETEGRec": [np.load(f"{Q}/cases/{ds}/test/ETEGRec__official__etegrec_g{s}__b20.npz", allow_pickle=True) for s in SE], "TIGER": [np.load(f2("A", s), allow_pickle=True) for s in SE], "HGR": [np.load(f2("HP", s), allow_pickle=True) for s in SE]}
z0 = Z["TIGER"][0]; n = len(z0["example_id"])
for m in Z:
    for z in Z[m]: assert (z["example_id"] == z0["example_id"]).all() and (z["target_item_id"] == z0["target_item_id"]).all(), m
rk = lambda z: z["target_rank_within_saved_list"].astype(float) - 1
N = {m: [np.where((rk(z) >= 0) & (rk(z) < 10), 1 / np.log2(rk(z).clip(0) + 2), 0.0) for z in Z[m]] for m in Z}
inter, codes, _ = C.load(); cd = np.array([list(codes[i]) for i in range(len(codes))]); y = z0["target_item_id"].astype(int); ci = z0["train_pair_count"].astype(int); uid = z0["user_id"]
HS = [(inter[u] if u in inter else inter[int(u)])[:-1][-20:] for u in uid]
cm = np.array([any(cd[h, 0] == cd[y[k], 0] for h in HS[k]) for k in range(n)]); im = ci > 0
freq = collections.Counter(i for s in inter.values() for i in s[:-2]); fy = np.array([freq[int(t)] for t in y])
rng = np.random.default_rng(20261213); W = rng.multinomial(n, np.ones(n) / n, size=10000).astype(np.float32)
def cmp(a, b, mk):
    dv = np.mean([N[a][k] - N[b][k] for k in range(3)], 0) * mk; bs = (W @ dv.astype(np.float32)); w = W @ mk.astype(np.float32)
    return {"within": [float(dv.sum() / mk.sum()), float(np.percentile(bs / w, 2.5)), float(np.percentile(bs / w, 97.5))], "contrib": [float(dv.sum() / n), float(np.percentile(bs / n, 2.5)), float(np.percentile(bs / n, 97.5))], "seed": [float((N[a][k] - N[b][k])[mk].mean()) for k in range(3)]}
G = (("Both", im & cm), ("Item-level only", im & ~cm), ("Code-level only", ~im & cm), ("Neither", ~im & ~cm), ("전체", np.ones(n, bool)),
     ("정답 빈도 0-4", fy < 5), ("정답 빈도 5-19", (fy >= 5) & (fy < 20)), ("정답 빈도 20-49", (fy >= 20) & (fy < 50)), ("정답 빈도 50+", fy >= 50))
out = {}
print("==", d)
for g, mk in G:
    r = {"n": int(mk.sum()), "share": float(mk.mean()), "N10": {m: float(np.mean([v[mk].mean() for v in N[m]])) for m in N}, "E-H": cmp("ETEGRec", "HGR", mk), "E-T": cmp("ETEGRec", "TIGER", mk)}
    out[g] = r; e = r["E-H"]; print(f"{g:16s} {r['share']:.1%} T {r['N10']['TIGER']:.4f} H {r['N10']['HGR']:.4f} E {r['N10']['ETEGRec']:.4f} | E-H {e['within'][0]:+.4f} [{e['within'][1]:+.4f},{e['within'][2]:+.4f}] seeds {['%+.4f' % v for v in e['seed']]} contrib {e['contrib'][0]:+.5f} [{e['contrib'][1]:+.5f},{e['contrib'][2]:+.5f}] | E-T {r['E-T']['within'][0]:+.4f}")
json.dump({"ds": ds, "groups": out}, open(f"{Q}/motiv/defense/etg_{d}.json", "w"), ensure_ascii=False, indent=1)
