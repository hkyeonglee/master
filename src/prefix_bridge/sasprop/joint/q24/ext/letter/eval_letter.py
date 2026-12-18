"""q24 LETTER-TIGER 평가기(eval_letter.py) — q24/eval24.py(sha256 0ebc7025…)의 사본. 바뀐 점만 적는다(나머지 규약 E20은 eval24와 같다).
(1) 인덱스: eval24는 TIGER 인덱스 sha256(expected_hashes.jsonl)을 assert한다. 여기서는 인자 --index(경로)·--sha256을 받아
    (가) 환경변수 INDEX(= tune7의 TOKIDX)와 경로가 같고, (나) 파일 sha256이 인자와 같고, (다) 등록부 letter_index_registry.jsonl의 해당 데이터셋 항목과 같음을 assert하고 메타에 기록한다.
    DEV=1이면 개발용 등록부(letter_index_registry_dev.jsonl)를 쓴다(결과 비교 금지 자료, 출력 protocol_id에 _DEV 표지).
(2) 트라이: joint.py 머리의 "SID 중복" assert 대신 중복 잎을 최소 상품 번호(대표)로 두는 사본을 쓴다(lib_letter.letter_head_src). 단계 4 생존(survive[:,3])은 정답 상품이 속한 잎(대표)의 생존이다(GID[3] = REP).
(3) 목록: lists9 대신 lib_letter.expand_lists(SUP_01 8절 7번 조건 2: 잎 순위 자리에 묶음 상품을 번호 오름차순으로 펼침 → 상한 K → 이력 제외).
    추가 열: target_dup_group_size, n_dup_leaves_in_beam, n_items_expanded, target_rank_alt_order(펼침→이력 제외→상한, 감사용; 공식 순위 아님).
(4) run 점검: CHECK_RUN=1(기본)이면 run의 _DONE.json env_q24에서 INDEX = --index, TAU = EXPECT_TAU(기본 0.7)를 assert. 회귀 점검(기존 A run)은 CHECK_RUN=0.
(5) 점검 편의: NLIM(앞 n사례만), INIT=1(체크포인트 없이 무작위 초기화 모형; DEV 점검 전용), OUTDIR(출력 폴더), EVDEV(장치). test는 ALLOW_TEST=1일 때만(관문 미통과 상태의 실수 방지).
env(eval24와 같음): DS RUNS_SFX SEED ARCH RUN MODEL PROTO CKPT SPLIT BEAM24 TF
사용법: TOKIDX=<idx> DS=.. RUNS_SFX=.. SEED=42 ARCH=A0 RUN=letter4 MODEL=LETTER-TIGER PROTO=L CKPT=best.pt SPLIT=vjudge python obsgap/tune7.py sasprop/joint/q24/ext/letter/eval_letter.py --index <idx> --sha256 <sha>"""
import os, sys, json, hashlib, time, argparse
R_ = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint"; LD = f"{R_}/q24/ext/letter"; os.environ.setdefault("NAME", "Q11")
_ap = argparse.ArgumentParser(); _ap.add_argument("--index", required=True); _ap.add_argument("--sha256", required=True); _A = _ap.parse_args()
sys.path.insert(0, LD); import lib_letter as LL
DEV_MODE = os.environ.get("DEV") == "1"; INIT = os.environ.get("INIT") == "1"; assert not INIT or DEV_MODE, "INIT=1은 DEV=1 점검 전용"
assert os.environ.get("INDEX") == _A.index, ("환경변수 INDEX(TOKIDX)와 --index가 다름", os.environ.get("INDEX"), _A.index)
_sha = LL.sha256_file(_A.index); assert _sha == _A.sha256, ("인덱스 sha256 불일치", _sha, _A.sha256)
exec(LL.letter_head_src()); exec(open(f"{R_}/q8/lib8.py").read()); exec(open(f"{R_}/q9/lib9.py").read()); exec(open(f"{R_}/q10/lib10.py").read()); exec(open(f"{R_}/q11/lib11.py").read())
sys.path.insert(0, f"{R_}/q20"); import lib20 as L20
assert TRIE == 0 and not ATOMIN and not XLAST
_REG = LL.load_registry(f"{LD}/letter_index_registry{'_dev' if DEV_MODE else ''}.jsonl", C.DS); assert _REG is not None, ("등록부에 데이터셋 없음(register_letter.py 먼저)", C.DS)
assert _REG["sha256"] == _sha and os.path.realpath(_REG["index"]) == os.path.realpath(_A.index), ("등록부와 인덱스 불일치", _REG["index"], _REG["sha256"])
_EH = {r["ds"]: r for r in map(json.loads, open(f"{R_}/q24/expected_hashes.jsonl"))}[C.DS]   # 상호작용 파일 sha256은 eval24와 같은 표를 쓴다(인덱스 항목은 TIGER 것이므로 쓰지 않음)
assert inter == json.load(open(C.SPEC["inputs"]["inter"])), "동률 셔플이 켜져 있음(tune7 경유 필요)"
assert LL.sha256_file(C.SPEC["inputs"]["inter"]) == _EH["inter_sha256"], "상호작용 파일 sha256 불일치"
assert codes == {int(k): tuple(int(t[3:-1]) for t in v) for k, v in json.load(open(_A.index)).items()}, "C.load가 --index를 읽지 않음"
REP, GROUPS, GSIZE = LL.dup_tables(I, T4, p3); GID[3] = torch.tensor(REP, device=dev)   # 단계 4 생존 = 정답 상품의 잎(대표) 생존. 1:1 색인이면 GID[3] = arange(N)로 eval24와 같다
assert LL.dup_stats(GROUPS, N)["n_dup_items"] == _REG["n_dup_items"] and len(GROUPS) == _REG["n_dup_groups"], "등록부 중복 통계 불일치"
PROTO = E("PROTO", "L"); CKF = E("CKPT", "best.pt")
ARCH = E("ARCH", "A0"); RUN = E("RUN", "letter4"); MODEL = E("MODEL", "LETTER-TIGER"); SPLIT = E("SPLIT", "vjudge"); B24 = int(E("BEAM24", "20")); DO_TF = E("TF", "0") == "1"
CHECK_RUN = E("CHECK_RUN", "1") == "1"; EXPECT_TAU = E("EXPECT_TAU", "0.7"); NLIM = int(E("NLIM", "0"))
assert SPLIT in ("vjudge", "test") and (SPLIT != "test" or E("ALLOW_TEST") == "1"), "test는 ALLOW_TEST=1(관문 통과 후)일 때만"
rd = f"{C.RUNS}/{RUN}_g{SEED}"
if INIT: ck, ckh, done = "INIT", "init", {"best": {"step": None, "ndcg@10": None}, "steps_done": 0, "stopped": None}
else:
    assert os.path.exists(f"{rd}/_DONE.json"), rd
    ck = f"{rd}/{CKF}"; ckh = hashlib.sha256(open(ck, "rb").read()).hexdigest(); done = json.load(open(f"{rd}/_DONE.json"))
    if CHECK_RUN:
        envq = done.get("env_q24") or {}; assert envq.get("INDEX") and os.path.realpath(envq["INDEX"]) == os.path.realpath(_A.index), ("run이 다른 인덱스로 학습됨", envq.get("INDEX"))
        assert envq.get("TAU") == EXPECT_TAU, ("run의 TAU가 고정값과 다름", envq.get("TAU"), EXPECT_TAU)
if ARCH == "A": m = C.make_model(SEED, dev); assert type(m).__name__ == "Xfer" and m.emb_matrix() is m.base.shared.weight
else: m = L20.build(ARCH, SEED, dev, C); hidden = L20.hidden20
if not INIT: res = m.load_state_dict(torch.load(ck, map_location=dev), strict=True); assert not res.missing_keys and not res.unexpected_keys
m.eval(); npar = sum(p.numel() for p in m.parameters())
ex = vj if SPLIT == "vjudge" else te; cut = 2 if SPLIT == "vjudge" else 1
if NLIM: ex = ex[:NLIM]
HS = lambda e: set(inter[e[0]][:-cut])
for e in ex: assert e[2] == inter[e[0]][-cut] and list(e[3]) == inter[e[0]][:-cut][-20:], "평가 사례 구성 오류(정답·이력 위치)"   # 누수 점검: 이력은 정답 이전 상품만
TS = json.load(open(f"{C.GR}/data/{C.DS}/{C.DS}.inter_ts.json"))
q = [mk(e[0], e[3], e[2]) for e in ex]; n = len(q); K = B24
REC = -np.ones((n, K), np.int32); SCO = np.full((n, K), np.nan, np.float32); RK = np.zeros(n, np.int32); SV = np.zeros((n, 4), bool); NV = np.zeros(n, np.int16)
NCAP = np.zeros(n, np.int16); NEXP = np.zeros(n, np.int16); NDL = np.zeros(n, np.int16); RKA = np.zeros(n, np.int32)
t0 = time.time(); Wn = m.emb_matrix(); bs = 64 if K <= 20 else 24; DUPREP = set(GROUPS)
with torch.no_grad():
    for i in range(0, n, bs):
        b = q[i:i + bs]; x_, attn = enc_of(b, m); enc = m.encode(x_, attn, Wn); g = torch.tensor([e[2] for e in b], device=dev)
        itm, sc, gc, val, sv, _ = beam9(m, enc, dmask(attn), len(b), K, None, Wn, gold=g); SV[i:i + len(b)] = sv.cpu().numpy(); NV[i:i + len(b)] = val.sum(1).cpu().numpy()
        it_np, v_np = itm.cpu().numpy(), val.cpu().numpy()
        for r, (e, (l_, ncap, nexp, alt)) in enumerate(zip(b, LL.expand_lists(itm, sc, val, [HS(ex[i + r]) for r in range(len(b))], K, GROUPS))):
            ids = [a_ for a_, _ in l_][:K]; REC[i + r, :len(ids)] = ids; SCO[i + r, :len(ids)] = [s_ for _, s_ in l_][:K]; RK[i + r] = ids.index(e[2]) + 1 if e[2] in ids else 0
            NCAP[i + r] = ncap; NEXP[i + r] = nexp; NDL[i + r] = sum(1 for j in range(K) if v_np[r][j] and int(it_np[r][j]) in DUPREP); RKA[i + r] = alt.index(e[2]) + 1 if e[2] in alt else 0
el = np.array([e[2] not in HS(e) for e in ex]); hit = lambda k: ((RK >= 1) & (RK <= k)).astype(np.float32)
N10 = np.where((RK >= 1) & (RK <= 10), 1 / np.log2(RK.clip(min=1) + 1), 0).astype(np.float32)
users = np.array([str(e[0]) for e in ex]); eid = np.array([f"{SPLIT}:{u}" for u in users])
tsl, tst = [], []
for e in ex:
    s_ = inter[e[0]]; ts_ = TS.get(e[0]) if isinstance(TS, dict) else None; j = len(s_) - cut
    tst.append(ts_[j] if ts_ is not None and len(ts_) == len(s_) else -1); tsl.append(ts_[j - 1] if ts_ is not None and len(ts_) == len(s_) else -1)
tsl, tst = np.array(tsl, np.int64), np.array(tst, np.int64)
same_day = np.where((tsl >= 0) & (tst >= 0), (tsl // 86400) == (tst // 86400), False)
sid = np.array([list(codes[e[2]]) for e in ex], np.int16); tdg = np.array([GSIZE[e[2]] for e in ex], np.int16)
PID = "E20_trie_beam_hx_all_prior_dupexpand" + ("_DEV" if DEV_MODE else "")
out = dict(dataset=C.DS, split=SPLIT, protocol_id=PID, run_id=f"{RUN}_g{SEED}", model=MODEL, seed=SEED, checkpoint_hash=ckh, beam=K,
           user_id=users, example_id=eid, target_item_id=np.array([e[2] for e in ex], np.int32), last_history_item_id=np.array([e[3][-1] for e in ex], np.int32),
           history_length_items=np.array([len(e[3]) for e in ex], np.int32), history_length_items_full=np.array([len(inter[e[0]]) - cut for e in ex], np.int32),
           train_pair_count=np.array([cnt[(e[3][-1], e[2])] for e in ex], np.int32), target_eligible=el, exclusion_reason=np.where(el, "", "target_in_history"),
           recommended_item_ids=REC, recommended_scores=SCO, target_rank_within_saved_list=RK, R10=hit(10), N10=N10, R20=hit(20),
           target_sid=sid, survive=SV, last_history_timestamp=tsl, target_timestamp=tst, same_day_flag=same_day,
           target_dup_group_size=tdg, n_dup_leaves_in_beam=NDL, n_items_expanded=NEXP, target_rank_alt_order=RKA)
od = E("OUTDIR", f"{R_}/q24/cases/{C.DS}/{SPLIT}"); os.makedirs(od, exist_ok=True); base = f"{od}/{MODEL}__{PROTO}__{RUN}_g{SEED}__b{K}"
out["list_len_after_exclusion"] = (REC >= 0).sum(1).astype(np.int16); out["n_valid_beam"] = NV; out["n_excluded_from_beam"] = (NCAP - (REC >= 0).sum(1)).astype(np.int16)   # 펼쳐 K로 자른 목록 중 이력이라 빠진 수(1:1 색인이면 eval24 정의 NV − 목록 길이와 같음)
np.savez_compressed(base + ".npz", **out)
dupm = tdg > 1
meta = {"protocol": PROTO, "protocol_id": PID, "ckpt_file": CKF, "index": _A.index, "index_sha256": _sha, "index_registry": {k: v for k, v in _REG.items() if k != "groups"}, "inter_sha256": _EH["inter_sha256"], "dataset": C.DS, "split": SPLIT, "model": MODEL, "arch": ARCH, "run": RUN, "seed": SEED, "run_dir": rd, "checkpoint": ck, "checkpoint_hash": ckh, "beam": K, "n_eval": n, "nlim": NLIM, "init_model": INIT, "check_run": CHECK_RUN,
        "run_tau": (done.get("env_q24") or {}).get("TAU"), "n_target_in_history": int((~el).sum()), "example_ids_sha256": hashlib.sha256("\n".join(eid).encode()).hexdigest(), "best_val_step": done["best"]["step"], "best_val_ndcg": done["best"]["ndcg@10"],
        "steps_done": done["steps_done"], "stopped": done["stopped"], "params": npar, "score_def": "sum_k log_softmax_full_vocab(logit_k)[c_k] (트라이 제약 beam, 재정규화 없음)",
        "dup_rule": "SUP_01 8절 7번 조건 2: 잎 순위 자리에 묶음 상품 번호 오름차순 펼침 → 상한 K → 상품 단위 이력 제외", "n_dup_groups": len(GROUPS), "n_dup_items": int(sum(len(v) for v in GROUPS.values())),
        "n_target_in_dup": int(dupm.sum()), "n_target_in_dup_hit10": int((hit(10)[dupm] > 0).sum()), "n_target_in_dup_hit20": int((hit(20)[dupm] > 0).sum()), "n_cases_dup_leaf_in_beam": int((NDL > 0).sum()),
        "n_rank_differs_alt_order": int((RK != RKA).sum()), "n_rank10_differs_alt_order": int((((RK >= 1) & (RK <= 10)) != ((RKA >= 1) & (RKA <= 10))).sum()),
        "R10": float(hit(10).mean()), "N10": float(N10.mean()), "R20": float(hit(20).mean()), "S_k": SV.mean(0).tolist(), "sec": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(meta, open(base + ".json", "w"), indent=1, ensure_ascii=False)
print(MODEL, RUN, C.DS, SEED, SPLIT, "beam", K, "n", n, "R10/N10", round(meta["R10"], 4), round(meta["N10"], 4), "R20", round(meta["R20"], 4), "S_k", [round(v, 3) for v in meta["S_k"]], "정답-이력", meta["n_target_in_history"],
      "정답-중복SID", meta["n_target_in_dup"], "(적중10", meta["n_target_in_dup_hit10"], ") 빔 중복잎 사례", meta["n_cases_dup_leaf_in_beam"], "대안순서 차이", meta["n_rank_differs_alt_order"], flush=True)
if DO_TF:   # 교사 강제: 이력 + 정답 접두사 → 각 자리 전체 어휘 softmax의 정답 코드 NLL·Acc1 (eval24와 같음)
    NLL = np.zeros((n, 4), np.float32); ACC = np.zeros((n, 4), bool); lv = (OFF + CB * torch.arange(4, device=dev))[None]
    with torch.no_grad():
        for i in range(0, n, 128):
            b = q[i:i + 128]; x_, attn = enc_of(b, m); enc = m.encode(x_, attn, Wn); g = torch.tensor([e[2] for e in b], device=dev); y = It[g] + lv
            dec = torch.cat([torch.full_like(y[:, :1], C.PAD), y[:, :-1]], 1); lp = torch.log_softmax(m.decode_logits(enc, attn, dec, Wn).float(), -1)
            NLL[i:i + len(b)] = (-lp.gather(2, y[:, :, None])[:, :, 0]).cpu().numpy(); ACC[i:i + len(b)] = (lp.argmax(-1) == y).cpu().numpy()
    np.savez_compressed(base.replace(f"__b{K}", "__tf") + ".npz", example_id=eid, gt_code_NLL=NLL, gt_code_Acc1=ACC, probability_mask_id="full_vocab_softmax", checkpoint_hash=ckh)
    print("TF NLL_k", NLL.mean(0).round(3).tolist(), "Acc1_k", ACC.mean(0).round(3).tolist(), flush=True)
print("DONE", flush=True)
