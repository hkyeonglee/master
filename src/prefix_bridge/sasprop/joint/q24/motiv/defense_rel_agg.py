"""motiv/defense/rel_<DS>.json 3개를 모아 표로 출력(집계만). 표준화(구성 효과 대 유형 내 효과)도 여기서 계산."""
import json
Q="/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24/motiv/defense"; D=("Beauty","Toys","Sports"); J={d:json.load(open(f"{Q}/rel_{d}.json")) for d in D}
G=("Both (아이템 O·코드 O)","Item-level only (아이템 O·코드 X)","Code-level only (아이템 X·코드 O)","Neither (둘 다 X)")
f=lambda v:("%+.4f"%v).replace("0.",".")
print("## 1. 주 정의: 구간별 비중·성능·기여 (N@10)")
for d in D:
    m=J[d]["main"]; tot=m["전체"]["N10"]["H-T"][0]; print(f"\n### {d} (n={J[d]['n']:,}, 전체 HGR−TIGER {f(tot)})\n| 구간 | 사례(비중) | SASRec | TIGER | HGR | TIGER−SASRec [CI] | HGR−TIGER [CI] | 시드별 | 기여(비중×차) [CI] | 전체 대비 |\n|---|---|---|---|---|---|---|---|---|---|")
    for g in G:
        r=m[g];a=r["N10"];c=a["H-T_contrib"]; print(f"| {g} | {r['n']:,} ({r['share']:.1%}) | {a['SASRec']:.3f} | {a['TIGER']:.3f} | {a['HGR']:.3f} | {f(a['T-S'][0])} [{f(a['T-S'][1])},{f(a['T-S'][2])}] | {f(a['H-T'][0])} [{f(a['H-T'][1])},{f(a['H-T'][2])}] | {'/'.join(f(v) for v in a['H-T_seed'])} | {c[0]:+.5f} [{c[1]:+.5f},{c[2]:+.5f}] | {c[0]/tot:+.0%} |")
print("\n## 1b. Hit@10 기준 기여")
for d in D:
    m=J[d]["main"]; tot=m["전체"]["H10"]["H-T"][0]; print(d, "전체", f(tot), " | ".join(f"{g.split(' (')[0]} {f(m[g]['H10']['H-T'][0])} 기여 {m[g]['H10']['H-T_contrib'][0]:+.5f} ({m[g]['H10']['H-T_contrib'][0]/tot:+.0%})" for g in G))
print("\n## 2. 정의 변형 (N@10; 비중 / TIGER−SASRec / HGR−TIGER, *=CI 0 제외)")
st=lambda t:f(t[0])+("*" if t[1]>0 or t[2]<0 else "")
for d in D:
    print(f"\n### {d}\n| 정의 | Both | Item-only | Code-only | Neither |\n|---|---|---|---|---|")
    for nm,t in [("주 정의",J[d]["main"])]+list(J[d]["variants"].items()):
        print(f"| {nm} | "+" | ".join(f"{t[g]['share']:.1%} / {st(t[g]['N10']['T-S'])} / {st(t[g]['N10']['H-T'])}" for g in G)+" |")
print("\n## 3. 표준화: 전체 HGR−TIGER = Σ 비중×유형 내 차")
sh={d:[J[d]["main"][g]["share"] for g in G] for d in D}; dl={d:[J[d]["main"][g]["N10"]["H-T"][0] for g in G] for d in D}
print("| 비중 \\ 유형 내 차 | "+" | ".join(D)+" |\n|---|---|---|---|")
for a in D: print(f"| {a} 비중 | "+" | ".join("%+.4f"%sum(s*x for s,x in zip(sh[a],dl[b])) for b in D)+" |")
print("\n## 4. Sports 진단 통계")
K=J["Beauty"]["sports_diag"].keys()
for d in D:
    S=J[d]["sports_diag"]; print(f"\n### {d}"); 
    for k in ("train_transitions","distinct_pairs","share_transitions_in_pairs_seen_2plus","succ_entropy_bits_weighted","succ_top1_prob_weighted","item_obs","sid_align","test_item_obs_last_target_share_c1","sid","data","survive"): print(k, json.dumps(S[k],ensure_ascii=False))
    for k in ("item_obs_by_target_freq","by_pair_count","by_target_prefix2_group"):
        print(k)
        for nm,r in S[k].items(): print("  ",nm,"n",r["n"],"share %.3f"%(r.get("share",r.get("share_in_item_obs",r.get("share_in_scope")))),{m:round(v,4) for m,v in r["N10"].items()},"H-T",[round(v,4) for v in r["H-T"]], [round(v,4) for v in r.get("H-T_seed",[])], r.get("markov_ndcg10"))
