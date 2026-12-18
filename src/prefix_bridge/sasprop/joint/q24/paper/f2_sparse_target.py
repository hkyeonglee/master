"""q24/paper/f2_sparse_target.py (12-14): 정답 아이템 학습 빈도 구간별 TIGER(A) 대 HGR(HP). 규약 F2(200k 고정, 검증 최고 체크포인트) test, beam 20, 같은 사례·SID·trie·이력 제외 규약. 재학습 없음(CPU).
빈도 = 원본 학습 상호작용(각 사용자 s[:-2])에서 아이템 등장 횟수(슬라이딩 윈도·epoch 중복 없음). 차이 = HP − A, 같은 시드 쌍의 3시드 평균. CI = 사용자 단위 paired bootstrap 10,000회(체크포인트 고정, 표본 불확실성만).
출력 paper/f2_sparse_target_<DS>.json"""
import os, sys, json, glob, collections, numpy as np
sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/fw"); import common as C
R = "/data2/home/hklee/ETC/prefix_bridge"; Q = f"{R}/sasprop/joint/q24"; ds = C.DS; d = ds.replace("Raw2014", ""); SE = (42, 43, 44)
M = {(r["model"], r["dataset"], r["seed"]): r for r in map(json.loads, open(f"{Q}/testF2_manifest.jsonl"))}
def f2(m, s):
    r = M[(m, d, s)]
    if r["reuse_test_file"]: return f"{R}/" + r["reuse_test_file"].replace(".json", ".npz")
    c = glob.glob(f"{Q}/cases/{ds}/test/{m}__F2__*_g{s}__b20.npz"); assert len(c) == 1, c
    assert json.load(open(c[0].replace(".npz", ".json")))["checkpoint_hash"] == r["F2_sha256"]; return c[0]
FN = {m: [f2(m, s) for s in SE] for m in ("A", "HP")}; Z = {m: [np.load(f, allow_pickle=True) for f in FN[m]] for m in FN}; z0 = Z["A"][0]; n = len(z0["example_id"])
for m in Z:
    for z in Z[m]: assert (z["example_id"] == z0["example_id"]).all() and (z["target_item_id"] == z0["target_item_id"]).all() and (z["target_sid"] == z0["target_sid"]).all() and int(z["beam"]) == 20 and (z["target_eligible"] == z0["target_eligible"]).all()
def rk(z): return z["target_rank_within_saved_list"].astype(float) - 1
V = {"H10": {m: [((rk(z) >= 0) & (rk(z) < 10)).astype(float) for z in Z[m]] for m in Z}, "N10": {m: [np.where((rk(z) >= 0) & (rk(z) < 10), 1 / np.log2(rk(z).clip(0) + 2), 0.0) for z in Z[m]] for m in Z}}
inter, codes, _ = C.load(); seqs = list(inter.values()) if isinstance(inter, dict) else inter; fr = collections.Counter(i for s in seqs for i in s[:-2])
tg = z0["target_item_id"].astype(int); ft = np.array([fr[int(i)] for i in tg])
allsid = {tuple(int(c) for c in codes[i]) for i in range(len(codes))}; intrie = np.array([tuple(int(c) for c in t) in allsid for t in z0["target_sid"]])
BK = (("전체", 0, 10 ** 9), ("0", 0, 0), ("1-4", 1, 4), ("5-9", 5, 9), ("10-19", 10, 19), ("20-49", 20, 49), ("50+", 50, 10 ** 9))
rng = np.random.default_rng(20261213); W = rng.multinomial(n, np.ones(n) / n, size=10000).astype(np.float32)
out = {"ds": ds, "n": int(n), "files": {m: [os.path.basename(f) for f in FN[m]] for m in FN}, "freq_def": "count of item in train interactions s[:-2] over users", "buckets": {}}
for name, lo, hi in BK:
    mk = (ft >= lo) & (ft <= hi); r = {"n": int(mk.sum()), "share": float(mk.mean()), "n_target_items": int(len(set(tg[mk])))}
    for met in V:
        a = np.array([v[mk].mean() for v in V[met]["A"]]); h = np.array([v[mk].mean() for v in V[met]["HP"]]); dv = np.mean([V[met]["HP"][k] - V[met]["A"][k] for k in range(3)], 0) * mk; bs = (W @ dv.astype(np.float32)) / (W @ mk.astype(np.float32))
        r[met] = {"A": [float(a.mean()), float(a.std(ddof=1))], "HP": [float(h.mean()), float(h.std(ddof=1))], "diff": float((h - a).mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "seed_diff": (h - a).tolist(), "seed_sign": "".join("+" if x > 0 else ("-" if x < 0 else "0") for x in h - a)}
    out["buckets"][name] = r
mk = ft == 0; zr = {"n_cases": int(mk.sum()), "n_target_items": int(len(set(tg[mk]))), "target_sid_in_trie": float(intrie[mk].mean()), "target_eligible": float(z0["target_eligible"][mk].mean())}
for m in Z:
    zr[m] = {"survive_step1-4": np.mean([z["survive"][mk].mean(0) for z in Z[m]], 0).tolist(), "survive_step1-4_seeds": [z["survive"][mk].mean(0).tolist() for z in Z[m]], "in_final_beam20_cnt": [int(z["survive"][mk][:, 3].sum()) for z in Z[m]],
             "hit20_cnt": [int(z["R20"][mk].sum()) for z in Z[m]], "hit10_cnt": [int(v[mk].sum()) for v in V["H10"][m]]}
mk1 = ~mk
for m in Z: zr[m]["ref_survive_freq>=1"] = np.mean([z["survive"][mk1].mean(0) for z in Z[m]], 0).tolist()
out["zero"] = zr; json.dump(out, open(f"{Q}/paper/f2_sparse_target_{d}.json", "w"), ensure_ascii=False, indent=1)
for met in ("N10", "H10"):
    print(f"\n[{d}] {met}\n| 빈도 | 사례 수 (비율) | TIGER | HGR | HGR − TIGER | 95% CI | 시드 부호 |\n|---|---|---|---|---|---|---|")
    for name, r in out["buckets"].items():
        x = r[met]; print(f"| {name} | {r['n']:,} ({r['share']:.1%}) | {x['A'][0]:.4f} ± {x['A'][1]:.4f} | {x['HP'][0]:.4f} ± {x['HP'][1]:.4f} | {x['diff']:+.4f} | [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}] | {x['seed_sign']} |")
print("zero:", json.dumps(zr, ensure_ascii=False))
