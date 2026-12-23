"""심사 피드백 대응 분석(12-22). 기존 F2 test 사례 파일만 사용(새 학습·새 test 실행 없음, CPU).
① 관계 유형 정의·분포 ② 전체 향상에 대한 유형별 기여(비중 × 유형 내 차이) ③ 정의를 바꿔도 결론이 유지되는지 ④ Sports 원인 분석용 통계.
분류 기준은 모형 출력과 무관(학습 데이터·SID만 사용). 출력 motiv/defense/rel_<DS>.json
실행: DS=<X>Raw2014 RUNS_SFX=<_noshuf|_noshuf7> python -I obsgap/tune7.py sasprop/joint/q24/motiv/defense_rel.py"""
import os, sys, json, glob, collections, numpy as np
sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/fw"); import common as C
R = "/data2/home/hklee/ETC/prefix_bridge"; Q = f"{R}/sasprop/joint/q24"; ds = C.DS; d = ds.replace("Raw2014", ""); SE = (42, 43, 44)
os.makedirs(f"{Q}/motiv/defense", exist_ok=True)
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
N = {m: [np.where((rk(z) >= 0) & (rk(z) < 10), 1 / np.log2(rk(z).clip(0) + 2), 0.0) for z in Z[m]] for m in Z}
H = {m: [((rk(z) >= 0) & (rk(z) < 10)).astype(float) for z in Z[m]] for m in Z}
inter, codes, _ = C.load(); cd = np.array([list(codes[i]) for i in range(len(codes))]); x = z0["last_history_item_id"].astype(int); y = z0["target_item_id"].astype(int)
ci = z0["train_pair_count"].astype(int); uid = z0["user_id"]
def seq(u): return inter[u] if u in inter else inter[int(u)]
HS = [seq(u)[:-1][-20:] for u in uid]; assert all(h[-1] == x[k] for k, h in enumerate(HS))
# 학습 구간(사용자별 s[:-2])의 연속 전이 횟수 — 사례 파일의 train_pair_count와 일치 확인
cnt = collections.Counter(C.train_pairs(inter)); assert all(cnt[(int(x[k]), int(y[k]))] == ci[k] for k in range(n)), "train_pair_count 불일치"
succ = collections.defaultdict(dict)
for (a, b), c in cnt.items(): succ[a][b] = c
freq = collections.Counter(i for s in inter.values() for i in s[:-2])
# ---- 관계 정의(주 정의 + 변형)
I = {"I1 직전→정답 쌍 1회 이상(주 정의)": ci > 0, "I2 직전→정답 쌍 2회 이상": ci >= 2,
     "I3 방향 무시(직전→정답 또는 정답→직전)": np.array([cnt[(int(x[k]), int(y[k]))] + cnt[(int(y[k]), int(x[k]))] > 0 for k in range(n)]),
     "I4 최근 20개 중 어느 아이템→정답 쌍": np.array([any(cnt[(int(h), int(y[k]))] > 0 for h in HS[k]) for k in range(n)])}
Cc = {"C1 최근 20개 중 첫 코드 일치(주 정의)": np.array([any(cd[h, 0] == cd[y[k], 0] for h in HS[k]) for k in range(n)]),
      "C2 직전 아이템과 첫 코드 일치": cd[x, 0] == cd[y, 0],
      "C3 최근 5개 중 첫 코드 일치": np.array([any(cd[h, 0] == cd[y[k], 0] for h in HS[k][-5:]) for k in range(n)]),
      "C4 최근 20개 중 앞 두 코드 일치": np.array([any((cd[h, 0] == cd[y[k], 0]) and (cd[h, 1] == cd[y[k], 1]) for h in HS[k]) for k in range(n)])}
rng = np.random.default_rng(20261213); W = rng.multinomial(n, np.ones(n) / n, size=10000).astype(np.float32)
def diff(V, a, b): return np.mean([V[a][k] - V[b][k] for k in range(3)], 0)
def within(V, a, b, mk):
    dv = diff(V, a, b) * mk; bs = (W @ dv.astype(np.float32)) / np.maximum(W @ mk.astype(np.float32), 1); return [float(dv.sum() / max(mk.sum(), 1)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def contrib(V, a, b, mk):
    dv = diff(V, a, b) * mk; bs = (W @ dv.astype(np.float32)) / n; return [float(dv.sum() / n), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def table(im, cm):
    G = (("Both (아이템 O·코드 O)", im & cm), ("Item-level only (아이템 O·코드 X)", im & ~cm), ("Code-level only (아이템 X·코드 O)", ~im & cm), ("Neither (둘 다 X)", ~im & ~cm), ("전체", np.ones(n, bool)))
    o = {}
    for g, mk in G:
        r = {"n": int(mk.sum()), "share": float(mk.mean())}
        for met, V in (("N10", N), ("H10", H)):
            r[met] = {m: float(np.mean([v[mk].mean() for v in V[m]])) if mk.any() else None for m in V}
            r[met]["T-S"] = within(V, "TIGER", "SASRec", mk); r[met]["H-T"] = within(V, "HGR", "TIGER", mk); r[met]["H-S"] = within(V, "HGR", "SASRec", mk)
            r[met]["H-T_seed"] = [float((V["HGR"][k] - V["TIGER"][k])[mk].mean()) if mk.any() else None for k in range(3)]
            r[met]["H-T_contrib"] = contrib(V, "HGR", "TIGER", mk); r[met]["T-S_contrib"] = contrib(V, "TIGER", "SASRec", mk)
        o[g] = r
    return o
out = {"ds": ds, "n": n, "main": table(I["I1 직전→정답 쌍 1회 이상(주 정의)"], Cc["C1 최근 20개 중 첫 코드 일치(주 정의)"]), "variants": {}}
ik0, ck0 = list(I)[0], list(Cc)[0]
for ik in list(I)[1:]: out["variants"][ik + " × " + ck0] = table(I[ik], Cc[ck0])
for ck in list(Cc)[1:]: out["variants"][ik0 + " × " + ck] = table(I[ik0], Cc[ck])
# 기존 집계(motiv/data_split_perf)와 일치 확인
old = json.load(open(f"{Q}/motiv/data_split_perf_{d}.json"))["groups"]
for a, b in (("Both (아이템 O·코드 O)", "아이템 관계 O · 코드 관계 O"), ("Item-level only (아이템 O·코드 X)", "아이템 관계 O · 코드 관계 X"), ("Code-level only (아이템 X·코드 O)", "아이템 관계 X · 코드 관계 O"), ("Neither (둘 다 X)", "아이템 관계 X · 코드 관계 X")):
    assert out["main"][a]["n"] == old[b]["n"] and abs(out["main"][a]["N10"]["HGR"] - old[b]["N10"]["HGR"]) < 1e-9, (a, "기존 집계와 불일치")
# ---- Sports 원인 분석용 통계
im = ci > 0; S = {}
# (a) 학습 전이 구조: 반복 전이 비율, 직전 아이템별 후속 분포
tot = sum(cnt.values()); S["train_transitions"] = tot; S["distinct_pairs"] = len(cnt)
S["share_transitions_in_pairs_seen_2plus"] = float(sum(c for c in cnt.values() if c >= 2) / tot)
S["share_distinct_pairs_seen_2plus"] = float(np.mean([c >= 2 for c in cnt.values()]))
ent, top1, w = [], [], []
for a, dd in succ.items():
    v = np.array(list(dd.values()), float); p = v / v.sum(); ent.append(float(-(p * np.log2(p)).sum())); top1.append(float(p.max())); w.append(v.sum())
w = np.array(w); S["succ_entropy_bits_weighted"] = float(np.average(ent, weights=w)); S["succ_top1_prob_weighted"] = float(np.average(top1, weights=w)); S["succ_out_count_mean"] = float(w.mean())
# 아이템 관계 관측 사례에서 1차 Markov(직전 아이템 뒤 학습 빈도 순) 순위 — 전이의 예측 가능성을 직접 측정(동률은 평균 순위)
def mrank(k):
    dd = succ[int(x[k])]; c = dd[int(y[k])]; v = np.array(list(dd.values())); return 1 + (v > c).sum() + ((v == c).sum() - 1) / 2
mr = np.array([mrank(k) if im[k] else np.inf for k in range(n)])
py = np.array([succ[int(x[k])][int(y[k])] / sum(succ[int(x[k])].values()) if im[k] else 0.0 for k in range(n)])
nd = np.array([len(succ[int(x[k])]) if int(x[k]) in succ else 0 for k in range(n)])
S["item_obs"] = {"n": int(im.sum()), "markov_hit1": float((mr[im] <= 1).mean()), "markov_hit10": float((mr[im] <= 10).mean()), "markov_ndcg10": float(np.where(mr[im] <= 10, 1 / np.log2(mr[im] + 1), 0).mean()),
                 "p_target_given_last_mean": float(py[im].mean()), "p_target_given_last_median": float(np.median(py[im])), "distinct_successors_of_last_median": float(np.median(nd[im])),
                 "N10": {m: float(np.mean([v[im].mean() for v in N[m]])) for m in N}}
# (b) SID와 행동 전이의 정렬: 학습 연속 전이 쌍이 앞 코드를 공유하는 비율 / 무작위 쌍 대비 배수
pa = np.array([a for (a, b), c in cnt.items() for _ in range(c)]); pb = np.array([b for (a, b), c in cnt.items() for _ in range(c)])
r2 = np.random.default_rng(1); pr = r2.permutation(pb)
S["sid_align"] = {}
for L in (1, 2, 3):
    same = (cd[pa, :L] == cd[pb, :L]).all(1).mean(); base = (cd[pa, :L] == cd[pr, :L]).all(1).mean(); S["sid_align"][f"prefix{L}"] = {"train_pair_share": float(same), "random_pair_share": float(base), "lift": float(same / max(base, 1e-12))}
# test 정답 기준: 관측 쌍에서 직전·정답이 앞 코드를 공유하는 비율
S["test_item_obs_last_target_share_c1"] = float((cd[x, 0] == cd[y, 0])[im].mean()); S["test_all_last_target_share_c1"] = float((cd[x, 0] == cd[y, 0]).mean())
# (c) SID 구조: 수준별 사용 코드 수, prefix당 아이템 수
it = np.arange(1, len(cd)) if (cd[0] == cd[0]).all() and 0 not in freq and 0 not in set(y) else np.arange(len(cd))
S["sid"] = {"n_items": int(len(it)), "used_codes_per_level": [int(len(set(cd[it, j].tolist()))) for j in range(4)]}
for L in (1, 2, 3):
    g = collections.Counter(map(tuple, cd[it, :L].tolist())); v = np.array(list(g.values())); S["sid"][f"prefix{L}"] = {"groups": int(len(g)), "items_per_group_mean": float(v.mean()), "items_in_group_size1": float((v == 1).sum() / len(it)), "item_weighted_group_size": float((v * v).sum() / v.sum())}
# (d) 아이템 관계 구간 안: 정답 학습 빈도·쌍 관측 횟수별 구성과 HGR−TIGER
fy = np.array([freq[int(t)] for t in y]); S["item_obs_by_target_freq"] = {}; S["by_pair_count"] = {}
for nm, mk in (("1-19", im & (fy < 20)), ("20+", im & (fy >= 20))): S["item_obs_by_target_freq"][nm] = {"n": int(mk.sum()), "share_in_item_obs": float(mk.sum() / im.sum()), "N10": {m: float(np.mean([v[mk].mean() for v in N[m]])) for m in N}, "H-T": within(N, "HGR", "TIGER", mk)}
for nm, mk in (("0", ci == 0), ("1", ci == 1), ("2", ci == 2), ("3-4", (ci >= 3) & (ci <= 4)), ("5+", ci >= 5)): S["by_pair_count"][nm] = {"n": int(mk.sum()), "share": float(mk.mean()), "N10": {m: float(np.mean([v[mk].mean() for v in N[m]])) for m in N}, "H-T": within(N, "HGR", "TIGER", mk), "H-T_seed": [float((N["HGR"][k] - N["TIGER"][k])[mk].mean()) for k in range(3)], "markov_ndcg10": float(np.where(mr[mk] <= 10, 1 / np.log2(mr[mk] + 1), 0).mean()) if nm != "0" else None}
# (e) 생성 단계별 정답 prefix 생존율(beam 20) — 아이템 관계 구간/그 외
S["survive"] = {}
for nm, mk in (("item_obs", im), ("item_unobs", ~im)): S["survive"][nm] = {m: [float(np.mean([z["survive"][mk][:, j].mean() for z in Z[m]])) for j in range(4)] for m in ("TIGER", "HGR")}
# (g) SID 밀집도와 이득: 정답의 앞 두 코드(c1,c2)를 공유하는 아이템 수별 HGR−TIGER (아이템 관계 구간 / 전체)
g2 = collections.Counter(map(tuple, cd[it, :2].tolist())); gy = np.array([g2[tuple(cd[t, :2].tolist())] for t in y]); S["by_target_prefix2_group"] = {}
for sc, base in (("item_obs", im), ("all", np.ones(n, bool))):
    for nm, mk in (("1", base & (gy == 1)), ("2-3", base & (gy >= 2) & (gy <= 3)), ("4+", base & (gy >= 4))): S["by_target_prefix2_group"][f"{sc}:{nm}"] = {"n": int(mk.sum()), "share_in_scope": float(mk.sum() / base.sum()), "N10": {m: float(np.mean([v[mk].mean() for v in N[m]])) for m in N}, "H-T": within(N, "HGR", "TIGER", mk), "H-T_seed": [float((N["HGR"][k] - N["TIGER"][k])[mk].mean()) for k in range(3)]}
# (f) 데이터 규모·밀도
L_ = np.array([len(s) for s in inter.values()]); S["data"] = {"users": len(inter), "items_in_train": len(freq), "interactions": int(L_.sum()), "inter_per_item": float(L_.sum() / len(it)), "hist_len_test_mean": float(np.mean([len(s) - 1 for s in inter.values()])), "target_freq_lt20_share": float((fy < 20).mean()), "target_freq_median": float(np.median(fy))}
out["sports_diag"] = S
json.dump(out, open(f"{Q}/motiv/defense/rel_{d}.json", "w"), ensure_ascii=False, indent=1)
print("== ", d, n)
for g, r in out["main"].items(): a = r["N10"]; print(f"{g:36s} n {r['n']:6d} ({r['share']:.1%}) S {a['SASRec']:.4f} T {a['TIGER']:.4f} H {a['HGR']:.4f} H-T {a['H-T'][0]:+.4f} [{a['H-T'][1]:+.4f},{a['H-T'][2]:+.4f}] seeds {['%+.4f' % v for v in a['H-T_seed']]} contrib {a['H-T_contrib'][0]:+.5f} [{a['H-T_contrib'][1]:+.5f},{a['H-T_contrib'][2]:+.5f}]")
print(json.dumps(S, ensure_ascii=False)[:3000])
