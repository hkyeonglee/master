"""RESULTS.md 생성: 원본 작업 트리의 test 사례 파일·집계 json만 읽어 발표 자료(HGR_defense_1217)의 수치를 다시 계산한다. 새 평가·학습 없음(CPU).
test, 3개 시드(42·43·44) 평균, beam 20, 이력 제외. 차이의 95% 구간 = 사용자 단위 paired bootstrap 10,000회(numpy default_rng(20261213))."""
import json, glob, numpy as np
R = "/data2/home/hklee/ETC/prefix_bridge"; Q = f"{R}/sasprop/joint/q24"; OUT = "/data2/home/hklee/ETC/HGR_final"
DS = {"Beauty": "BeautyRaw2014", "Toys": "ToysRaw2014", "Sports": "SportsRaw2014"}; SE = (42, 43, 44); KS = ("R5", "N5", "R10", "N10")
MAN = {}
for fn in ("testF2_manifest.jsonl", "testF2_extra_manifest.jsonl"):
    for l in open(f"{Q}/{fn}"):
        r = json.loads(l); MAN[(r["model"], r["dataset"], r["seed"])] = r
def met(f):
    rk = np.load(f, allow_pickle=True)["target_rank_within_saved_list"].astype(float) - 1; o = {}
    for k in (5, 10):
        h = (rk >= 0) & (rk < k); o[f"R{k}"] = h.astype(float); o[f"N{k}"] = np.where(h, 1 / np.log2(rk.clip(0) + 2), 0.0)
    return o
def f2(m, d, s):
    r = MAN[(m, d, s)]
    if r.get("reuse_test_file"): f = f"{R}/" + r["reuse_test_file"].replace(".json", ".npz")
    else: c = glob.glob(f"{Q}/cases/{DS[d]}/test/{m}__F2__*_g{s}__b20.npz"); assert len(c) == 1, (m, d, s, c); f = c[0]
    assert json.load(open(f.replace(".npz", ".json")))["checkpoint_hash"] == r["F2_sha256"], f; return met(f)
LM = json.load(open(f"{Q}/F2_map_letter.json"))
def letter(d, s):   # F2 best 체크포인트가 이전 규약과 같으면(sha 동일) 이전 test 파일, 다르면 F2 test 파일
    c = glob.glob(f"{Q}/cases/{DS[d]}/test/LETTER-TIGER__F2__letter4F2_g{s}__b20.npz")
    if c: return met(c[0])
    c = glob.glob(f"{Q}/cases/{DS[d]}/test/LETTER-TIGER__L*__letter4_g{s}__b20.npz"); assert len(c) == 1, c
    assert json.load(open(c[0].replace(".npz", ".json")))["checkpoint_hash"] == LM[f"LETTER_{d}_g{s}"]["src_best_sha256"]; return met(c[0])
def sas(d, s): return met(f"{Q}/cases/{DS[d]}/test/SASRec__sasrec_g{s}_q24__full.npz")
def get(m, d):
    if m == "SASRec": return [sas(d, s) for s in SE]
    if m == "LETTER": return [letter(d, s) for s in SE]
    return [f2(m, d, s) for s in SE]
f4 = lambda x: ("%.4f" % x).replace("0.", ".", 1) if abs(x) < 1 else "%.4f" % x
f3 = lambda x: ("%.3f" % x).replace("0.", ".", 1)
sg = lambda x: ("+" if x >= 0 else "−") + f4(abs(x))
L = ["# HGR 최종 결과 수치", "", "발표 자료 HGR_defense_1217 기준. test, 3개 시드(42·43·44) 평균, beam 20, 이력에 있는 아이템 제외.", "학습 규약: 200k step 고정, 검증 NDCG@10 최고 체크포인트(SASRec만 자체 조기 종료).", "차이의 [ ] = 95% 구간(사용자 단위 paired bootstrap 10,000회). 생성: `tools/make_results.py`.", ""]
C_ = {d: {} for d in DS}; W = {}
for d in DS:
    for m in ("SASRec", "A", "LETTER", "SST", "TIGER+HCTM", "HP", "HPb", "HP-last-only", "HP-flat-code", "HP-global", "HP-i3c1", "HP-i1c3", "A-param"): C_[d][m] = get(m, d)
    n = len(C_[d]["HP"][0]["N10"]); W[d] = np.random.default_rng(20261213).multinomial(n, np.ones(n) / n, size=10000).astype(np.float32)
mean = lambda d, m, k: float(np.mean([a[k].mean() for a in C_[d][m]]))
def diff(d, a, b):
    x = np.mean([p["N10"] - q["N10"] for p, q in zip(C_[d][a], C_[d][b])], 0); bs = W[d] @ x.astype(np.float32) / len(x)
    return f"{sg(x.mean())} [{sg(np.percentile(bs, 2.5))}, {sg(np.percentile(bs, 97.5))}]"
NM = {"SASRec": "SASRec", "A": "TIGER", "LETTER": "LETTER", "SST": "SST", "TIGER+HCTM": "HCTM (재구현)", "HP": "HGR"}
L += ["## 1. 전체 성능 (R@5 / N@5 / R@10 / N@10)", "", "| 모델 | Beauty | Toys | Sports |", "|---|---|---|---|"]
for m in NM: L.append(f"| {NM[m]} | " + " | ".join(" / ".join(f4(mean(d, m, k)) for k in KS) for d in DS) + " |")
L += ["", "HGR − 상대 모델, N@10:", "", "| 상대 | Beauty | Toys | Sports |", "|---|---|---|---|"]
for m in ("A", "SASRec", "LETTER", "SST", "TIGER+HCTM"): L.append(f"| {NM[m]} | " + " | ".join(diff(d, "HP", m) for d in DS) + " |")
L += ["", "HGR 대 TIGER 상대 향상(N@10): " + ", ".join(f"{d} +{100 * (mean(d, 'HP', 'N10') / mean(d, 'A', 'N10') - 1):.1f}%" for d in DS), ""]
L += ["## 2. 관계 구간별 N@10 (SASRec / TIGER / HGR)", "", "코드 관계 = 최근 이력에 정답과 첫 코드가 같은 아이템이 있음, 아이템 관계 = (직전 아이템 → 정답) 쌍이 학습 데이터에 있음.", "", "| 구간 | Beauty | Toys | Sports |", "|---|---|---|---|"]
RG = {d: json.load(open(f"{Q}/motiv/data_split_perf_{d}.json"))["groups"] for d in DS}
for key, nm in (("아이템 관계 X · 코드 관계 O", "코드 관계만"), ("아이템 관계 O · 코드 관계 X", "아이템 관계만"), ("아이템 관계 O · 코드 관계 O", "둘 다"), ("아이템 관계 X · 코드 관계 X", "둘 다 없음")):
    L.append(f"| {nm} | " + " | ".join(" / ".join(f3(RG[d][key]["N10"][m]) for m in ("SASRec", "TIGER", "HGR")) + f" (사례 {100 * RG[d][key]['share']:.1f}%)" for d in DS) + " |")
L += ["", "## 3. Ablation (N@10)", "", "| 변형 | Beauty | Toys | Sports |", "|---|---|---|---|"]
AB = (("HP", "HGR"), ("HPb", "① 양방향 IPE"), ("HP-last-only", "② h₄만 참조"), ("HP-flat-code", "③ 단일 softmax"), ("HP-global", "전체 이력 IPE (부록)"), ("HP-i3c1", "층 배분 3-1 (부록)"), ("HP-i1c3", "층 배분 1-3 (부록)"), ("A-param", "TIGER, 파라미터 일치 5.44M (부록)"), ("A", "TIGER 4.85M"))
for m, nm in AB: L.append(f"| {nm} | " + " | ".join(f4(mean(d, m, "N10")) for d in DS) + " |")
L += ["", "변형 − HGR, N@10:", "", "| 변형 | Beauty | Toys | Sports |", "|---|---|---|---|"]
for m, nm in AB[1:]: L.append(f"| {nm} | " + " | ".join(diff(d, m, "HP") for d in DS) + " |")
L += ["", "전체 이력 IPE − 양방향 IPE(범위의 효과): " + ", ".join(f"{d} {diff(d, 'HP-global', 'HPb')}" for d in DS), "", "R@10: " + "; ".join(f"{nm} " + "/".join(f4(mean(d, m, "R10")) for d in DS) for m, nm in (("A-param", "TIGER 파라미터 일치"), ("HP-i3c1", "3-1"), ("HP-i1c3", "1-3"), ("HP-global", "전체 이력 IPE"))), ""]
S = json.load(open(f"{Q}/attn/SUMMARY_F2.json"))
L += ["## 4. Decoder attention", "", "최근 5개 아이템의 가중치(최근 순서 1~5, 이력 5개 이상 사례, 디코더 4층·6 head·4단계 평균):", "", "| | TIGER | HGR | 균등 |", "|---|---|---|---|"]
for d in DS:
    v = S[d]; L.append(f"| {d} | " + " / ".join(f3(x) for x in v["decoder"]["A"]["rec_n5"]["mean"]) + " | " + " / ".join(f3(x) for x in v["decoder"]["HP"]["rec_n5"]["mean"]) + f" | {f3(v['chance_last_item_n5'])} |")
L += ["", "깊이별 가중치(생성 단계 평균; HGR = Σᵢ aᵢ·bᵢ,ₖ, TIGER = 각 아이템 k번째 코드 자리의 합; 균등 .25):", "", "| | TIGER c₁~c₄ | HGR h₁~h₄ |", "|---|---|---|"]
for d in DS:
    v = S[d]["decoder"]; L.append(f"| {d} | " + " / ".join(f3(x) for x in np.array(v["A"]["code_step"]["mean"]).mean(0)) + " | " + " / ".join(f3(x) for x in np.array(v["HP"]["code_step"]["mean"]).mean(0)) + " |")
L += ["", "HGR 생성 단계별 h₁ / h₂ / h₃ / h₄:", "", "| 단계 | Beauty | Toys | Sports |", "|---|---|---|---|"]
for t in range(4): L.append(f"| {t + 1}번째 코드 | " + " | ".join(" / ".join("%.2f" % x for x in S[d]["decoder"]["HP"]["code_step"]["mean"][t]).replace("0.", ".") for d in DS) + " |")
L += ["", "## 5. 정답 아이템 학습 빈도별 N@10 (TIGER / HGR)", "", "| 학습 빈도 | Beauty | Toys | Sports |", "|---|---|---|---|"]
FQ = {d: json.load(open(f"{Q}/paper/f2_sparse_target_{d}.json"))["buckets"] for d in DS}
for b in ("0", "1-4", "5-9", "10-19", "20-49", "50+"): L.append(f"| {b} | " + " | ".join(f"{f4(FQ[d][b]['N10']['A'][0])} / {f4(FQ[d][b]['N10']['HP'][0])} (사례 {100 * FQ[d][b]['share']:.1f}%)" for d in DS) + " |")
L += ["", "## 6. 설정", "", "| 항목 | 값 |", "|---|---|", "| 데이터 | Amazon 2014 5-core: Beauty 22,363명/12,101개/198,502건, Toys 19,412/11,924/167,597, Sports 35,598/18,357/296,337 |", "| 학습 사례 | Beauty 131,413 / Toys 109,361 / Sports 189,543 |",
      "| SID | Sentence-T5 → RQ-VAE 3 × 256 + 충돌 구분 코드(길이 4), TIGER·SST·HCTM·HGR 공통 |", "| 모델 | T5 encoder 4층(HGR: IPE 2 + ICE 2) + decoder 4층, d 128, FFN 1024, 6 head × 64, dropout 0.1 |", "| 파라미터 | TIGER 4,846,976 / HGR 5,437,120 / 파라미터 일치 TIGER 5,436,800 |",
      "| 학습 | Adafactor lr 0.01, warmup 10k 후 역제곱근 감쇠, batch 256, 200k step, 최근 이력 20개 |", "| 평가 | 트라이 제약 beam 20, 이력 제외, 시드 42·43·44 |", ""]
open(f"{OUT}/RESULTS.md", "w").write("\n".join(L)); print("\n".join(L))
