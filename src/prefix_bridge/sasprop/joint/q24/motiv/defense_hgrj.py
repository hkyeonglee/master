"""hgrj(HGR + 토크나이저 공동 학습) test 집계(12-22). 사전 고정 비교: 주 = hgrj − ETEGRec-bb4, 보조 = hgrj − ETEGRec 공식, hgrj − 기존 HGR(고정 SID).
전체 4지표 + 사용자 단위 paired bootstrap(10,000회), 관계 유형 네 구간(defense_rel.py 주 정의, 코드 관계는 기존 TIGER·HGR SID 기준) 분해. 출력 motiv/defense/hgrj_<DS>.json"""
import os, sys, json, glob, numpy as np
sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/fw"); import common as C
R = "/data2/home/hklee/ETC/prefix_bridge"; Q = f"{R}/sasprop/joint/q24"; ds = C.DS; d = ds.replace("Raw2014", ""); SE = (42, 43, 44)
M = {(r["model"], r["dataset"], r["seed"]): r for r in map(json.loads, open(f"{Q}/testF2_manifest.jsonl"))}
def f2(m, s):
    r = M[(m, d, s)]
    if r["reuse_test_file"]: return f"{R}/" + r["reuse_test_file"].replace(".json", ".npz")
    c = glob.glob(f"{Q}/cases/{ds}/test/{m}__F2__*_g{s}__b20.npz"); assert len(c) == 1; return c[0]
ld = lambda p: np.load(p, allow_pickle=True); T = f"{Q}/cases/{ds}/test"
Z = {"TIGER": [ld(f2("A", s)) for s in SE], "HGR": [ld(f2("HP", s)) for s in SE], "ETEGRec": [ld(f"{T}/ETEGRec__official__etegrec_g{s}__b20.npz") for s in SE],
     "ETEGRec-bb4": [ld(f"{T}/ETEGRec-bb4__official__etegrec_bb4_g{s}__b20.npz") for s in SE], "HGR+JointTok": [ld(f"{T}/HGR+JointTok__official__hgrj_g{s}__b20.npz") for s in SE]}
z0 = Z["TIGER"][0]; n = len(z0["example_id"])
for m in Z:
    for z in Z[m]: assert (z["example_id"] == z0["example_id"]).all() and (z["target_item_id"] == z0["target_item_id"]).all(), m
rk = lambda z: z["target_rank_within_saved_list"].astype(float) - 1
def met(z, k, nd): r = rk(z); h = (r >= 0) & (r < k); return np.where(h, 1 / np.log2(r.clip(0) + 2), 0.0) if nd else h.astype(float)
MT = {"R5": (5, 0), "N5": (5, 1), "R10": (10, 0), "N10": (10, 1)}; V = {t: {m: [met(z, *MT[t]) for z in Z[m]] for m in Z} for t in MT}
inter, codes, _ = C.load(); cd = np.array([list(codes[i]) for i in range(len(codes))]); y = z0["target_item_id"].astype(int); im = z0["train_pair_count"].astype(int) > 0
HS = [(inter[u] if u in inter else inter[int(u)])[:-1][-20:] for u in z0["user_id"]]; cm = np.array([any(cd[h, 0] == cd[y[k], 0] for h in HS[k]) for k in range(n)])
rng = np.random.default_rng(20261213); W = rng.multinomial(n, np.ones(n) / n, size=10000).astype(np.float32)
def cmp(t, a, b, mk):
    dv = np.mean([V[t][a][k] - V[t][b][k] for k in range(3)], 0) * mk; bs = W @ dv.astype(np.float32); w = W @ mk.astype(np.float32)
    return {"within": [float(dv.sum() / mk.sum()), float(np.percentile(bs / w, 2.5)), float(np.percentile(bs / w, 97.5))], "contrib": float(dv.sum() / n), "seed": [float((V[t][a][k] - V[t][b][k])[mk].mean()) for k in range(3)]}
J = "HGR+JointTok"; CP = (("ETEGRec-bb4", "주"), ("ETEGRec", "보조"), ("HGR", "보조"), ("TIGER", "참고")); al = np.ones(n, bool); out = {"ds": ds, "n": n, "overall": {}, "cmp": {}, "groups": {}}
print("==", d, "n", n)
for m in Z:
    out["overall"][m] = {t: {"mean": float(np.mean([v.mean() for v in V[t][m]])), "seed": [float(v.mean()) for v in V[t][m]]} for t in MT}
    print(f"{m:14s}", " ".join(f"{t} {out['overall'][m][t]['mean']:.4f}" for t in MT), "N10 seeds", ["%.4f" % v for v in out["overall"][m]["N10"]["seed"]])
for b, tag in CP:
    out["cmp"][b] = {t: cmp(t, J, b, al) for t in MT}
    print(f"[{tag}] {J} − {b}:", " ".join(f"{t} {out['cmp'][b][t]['within'][0]:+.4f} [{out['cmp'][b][t]['within'][1]:+.4f},{out['cmp'][b][t]['within'][2]:+.4f}]" for t in MT), "N10 seeds", ["%+.4f" % v for v in out["cmp"][b]["N10"]["seed"]])
for g, mk in (("Both", im & cm), ("Item-level only", im & ~cm), ("Code-level only", ~im & cm), ("Neither", ~im & ~cm)):
    r = {"n": int(mk.sum()), "share": float(mk.mean()), "N10": {m: float(np.mean([v[mk].mean() for v in V["N10"][m]])) for m in Z}, "cmp": {b: cmp("N10", J, b, mk) for b, _ in CP}}; out["groups"][g] = r
    print(f"{g:16s} {r['share']:.1%}", " ".join(f"{m} {r['N10'][m]:.4f}" for m in Z), "|", " ".join(f"J−{b} {r['cmp'][b]['within'][0]:+.4f} [{r['cmp'][b]['within'][1]:+.4f},{r['cmp'][b]['within'][2]:+.4f}] 기여 {r['cmp'][b]['contrib']:+.5f}" for b, _ in CP))
json.dump(out, open(f"{Q}/motiv/defense/hgrj_{d}.json", "w"), ensure_ascii=False, indent=1)
