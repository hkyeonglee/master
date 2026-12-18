"""SST(TIGER backbone) 평가기(q24/ext/sst/eval_sst.py) — q24/eval24.py(sha256 0ebc7025…0019) 사본. 차이는 입력 쪽뿐이다(SPEC.md 3절).
 이력 → token 열을 sstlib.mk_sst(상품별 가변 길이, 20 상품 자르기 후 토큰화)로, 모형을 sstlib.build_model(A0 + 병합 token 행)로 바꾼다. 빔·점수·이력 제외·저장 형식·assert는 eval24와 같다.
 산출물은 run의 meta.json에 기록된 sst_art(sha256 assert). SST_ART는 양성 대조 전용(기록 없는 run, 예: std). EVAL_N>0이면 앞 N사례만 평가해 q24/ext/sst/chk_cases/에 저장(점검 전용).
env: ARCH=SST(고정) RUN(기본 dsSST) MODEL(기본 SST) 그 밖은 eval24와 같다.
[이하 eval24.py 원문 설명]
q24 공통 평가기(eval24.py) — 생성형 모형(A=std 및 lib20 arch) 사례별 원자료 저장. 규약 E20(PLAN_q24.md 4절).
- 유효 코드열 트라이 제약 beam B(기본 20), 점수 = 전체 어휘 log softmax 합(학습 손실과 같은 정규화), 이력 제외(V: s[:-2] 전체, test: s[:-1] 전체).
- 정답이 이력에 있으면 target_eligible=0, exclusion_reason=target_in_history, 0점으로 분모 유지.
- 단계별: beam pruning 직후 정답 길이 k 접두사 생존 survive[4](q9/lib9.py beam9의 surv), 최종 목록 R20.
- TF=1이면 교사 강제 NLL_k·Acc1_k(전체 어휘 softmax, 트라이 제약 없음; probability_mask_id=full_vocab)도 별도 파일로 저장.
env: DS RUNS_SFX SEED ARCH(A|B|HP|...) RUN(run 폴더 tag, 기본 A→std, 그 밖→ds<ARCH>) MODEL(논문 이름) SPLIT(vjudge|test) BEAM24(기본 20) TF(0|1)
출력: q24/cases/<DS>/<split>/<MODEL>__<RUN>_g<seed>__b<beam>.npz (+ .json 메타), TF: ...__tf.npz"""
import os, sys, json, hashlib, time
R_ = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint"; os.environ.setdefault("NAME", "Q11")
exec(open(f"{R_}/joint.py").read().split('if MODE == "base":')[0]); exec(open(f"{R_}/q8/lib8.py").read()); exec(open(f"{R_}/q9/lib9.py").read()); exec(open(f"{R_}/q10/lib10.py").read()); exec(open(f"{R_}/q11/lib11.py").read())
sys.path.insert(0, f"{R_}/q20"); import lib20 as L20
sys.path.insert(0, f"{R_}/q24/ext/sst"); import sstlib as S   # SST
assert TRIE == 0 and not ATOMIN and not XLAST
_EH = {r["ds"]: r for r in map(json.loads, open(f"{R_}/q24/expected_hashes.jsonl"))}[C.DS]   # q24 assert: 동률 셔플 꺼짐(원 파일 순서), 인덱스·상호작용 파일 sha256
assert inter == json.load(open(C.SPEC["inputs"]["inter"])), "동률 셔플이 켜져 있음(tune7 경유 필요)"
_ip = os.environ.get("INDEX") or C.SPEC["inputs"]["index"]; assert hashlib.sha256(open(_ip, "rb").read()).hexdigest() == _EH["sha256"], ("인덱스 불일치", _ip)
PROTO = E("PROTO", "L"); CKF = E("CKPT", "best.pt")   # q24: 규약 표지(L|P0)와 체크포인트 파일(best.pt | best_p0.pt)
ARCH = E("ARCH", "SST"); assert ARCH == "SST"; RUN = E("RUN", f"ds{ARCH}"); MODEL = E("MODEL", ARCH); SPLIT = E("SPLIT", "vjudge"); B24 = int(E("BEAM24", "20")); DO_TF = E("TF", "0") == "1"
rd = f"{C.RUNS}/{RUN}_g{SEED}"; assert os.path.exists(f"{rd}/_DONE.json"), rd
ck = f"{rd}/{CKF}"; ckh = hashlib.sha256(open(ck, "rb").read()).hexdigest()
_rm = json.load(open(f"{rd}/meta.json")); _sm = _rm.get("sst")   # SST: run이 기록한 산출물(sha256 assert). 기록이 없는 run(std 등)은 SST_ART 필수(양성 대조 전용)
if _sm is None: assert os.environ.get("SST_ART"), "SST 기록 없는 run에는 SST_ART 필요"; ART = S.load_art(C, os.environ["SST_ART"])
else: ART = S.load_art(C, os.environ.get("SST_ART") or _sm["art"]); assert ART["_sha256"] == _sm["art_sha256"] and ART["n_merge"] == _sm["n_merge"], "산출물 sha256 불일치"
if E("EXPECT_CKPT_SHA", ""): assert ckh == E("EXPECT_CKPT_SHA"), ("체크포인트 sha256 불일치(T1)", ck)   # q24 test 경로(eval24와 동일)
if E("EXPECT_PROTO_CKPT", ""): assert f"{PROTO}:{CKF}" == E("EXPECT_PROTO_CKPT"), ("PROTO·CKPT 불일치(T2)", PROTO, CKF)
S.check_codes(ART, codes)
m = S.build_model(SEED, dev, C, ART["n_merge"]); hidden = L20.hidden20
res = m.load_state_dict(torch.load(ck, map_location=dev), strict=True); m.eval(); assert not res.missing_keys and not res.unexpected_keys
done = json.load(open(f"{rd}/_DONE.json")); npar = sum(p.numel() for p in m.parameters())
ex = vj if SPLIT == "vjudge" else te; cut = 2 if SPLIT == "vjudge" else 1
EVN = int(E("EVAL_N", "0")); ex = ex[:EVN] if EVN > 0 else ex   # SST 점검 전용: 앞 N사례
HS = lambda e: set(inter[e[0]][:-cut])
TS = json.load(open(f"{C.GR}/data/{C.DS}/{C.DS}.inter_ts.json"))   # 원본 timestamp(동률 순서는 tune7이 원 순서 유지 → inter와 같은 정렬)
q = [S.mk_sst(ART, e[0], e[3], e[2]) for e in ex]; n = len(q); K = B24   # SST: 가변 길이 이력 token 열
REC = -np.ones((n, K), np.int32); SCO = np.full((n, K), np.nan, np.float32); RK = np.zeros(n, np.int32); SV = np.zeros((n, 4), bool); NV = np.zeros(n, np.int16)
t0 = time.time(); Wn = m.emb_matrix(); bs = 64 if K <= 20 else 24
with torch.no_grad():
    for i in range(0, n, bs):
        b = q[i:i + bs]; x_, attn = enc_of(b, m); enc = m.encode(x_, attn, Wn); g = torch.tensor([e[2] for e in b], device=dev)
        itm, sc, gc, val, sv, _ = beam9(m, enc, dmask(attn), len(b), K, None, Wn, gold=g); SV[i:i + len(b)] = sv.cpu().numpy(); NV[i:i + len(b)] = val.sum(1).cpu().numpy()
        for r, (e, l_) in enumerate(zip(b, lists9(itm, sc, val, [HS(ex[i + r]) for r in range(len(b))]))):
            ids = [a_ for a_, _ in l_][:K]; REC[i + r, :len(ids)] = ids; SCO[i + r, :len(ids)] = [s_ for _, s_ in l_][:K]; RK[i + r] = ids.index(e[2]) + 1 if e[2] in ids else 0
el = np.array([e[2] not in HS(e) for e in ex]); hit = lambda k: ((RK >= 1) & (RK <= k)).astype(np.float32)
N10 = np.where((RK >= 1) & (RK <= 10), 1 / np.log2(RK.clip(min=1) + 1), 0).astype(np.float32)
users = np.array([str(e[0]) for e in ex]); eid = np.array([f"{SPLIT}:{u}" for u in users])
_EID = hashlib.sha256("\n".join(eid).encode()).hexdigest()
if SPLIT == "test": assert EVN == 0 and n == len(inter), ("test 사례 수 ≠ 사용자 수(T3)", n, len(inter))
if E("EXPECT_EID", ""): assert _EID.startswith(E("EXPECT_EID")), ("example_id sha256 불일치(T3)", _EID[:16])
tsl, tst = [], []
for e in ex:
    s_ = inter[e[0]]; ts_ = TS.get(e[0]) if isinstance(TS, dict) else None; j = len(s_) - cut
    tst.append(ts_[j] if ts_ is not None and len(ts_) == len(s_) else -1); tsl.append(ts_[j - 1] if ts_ is not None and len(ts_) == len(s_) else -1)
tsl, tst = np.array(tsl, np.int64), np.array(tst, np.int64)
same_day = np.where((tsl >= 0) & (tst >= 0), (tsl // 86400) == (tst // 86400), False)
sid = np.array([list(codes[e[2]]) for e in ex], np.int16)
out = dict(dataset=C.DS, split=SPLIT, protocol_id="E20_trie_beam_hx_all_prior", run_id=f"{RUN}_g{SEED}", model=MODEL, seed=SEED, checkpoint_hash=ckh, beam=K,
           user_id=users, example_id=eid, target_item_id=np.array([e[2] for e in ex], np.int32), last_history_item_id=np.array([e[3][-1] for e in ex], np.int32),
           history_length_items=np.array([len(e[3]) for e in ex], np.int32), history_length_items_full=np.array([len(inter[e[0]]) - cut for e in ex], np.int32),
           train_pair_count=np.array([cnt[(e[3][-1], e[2])] for e in ex], np.int32), target_eligible=el, exclusion_reason=np.where(el, "", "target_in_history"),
           recommended_item_ids=REC, recommended_scores=SCO, target_rank_within_saved_list=RK, R10=hit(10), N10=N10, R20=hit(20),
           target_sid=sid, survive=SV, last_history_timestamp=tsl, target_timestamp=tst, same_day_flag=same_day)
od = f"{R_}/q24/cases/{C.DS}/{SPLIT}" if EVN <= 0 else f"{R_}/q24/ext/sst/chk_cases/{C.DS}/{SPLIT}"; os.makedirs(od, exist_ok=True); base = f"{od}/{MODEL}__{PROTO}__{RUN}_g{SEED}__b{K}" + (f"__n{EVN}" if EVN > 0 else "")
out["list_len_after_exclusion"] = (REC >= 0).sum(1).astype(np.int16); out["n_valid_beam"] = NV; out["n_excluded_from_beam"] = (NV - (REC >= 0).sum(1)).astype(np.int16)   # 빔 유효 후보 중 이력이라 빠진 수(K>20이면 상위 K 잘림도 포함)
np.savez_compressed(base + ".npz", **out)
meta = {"protocol": PROTO, "ckpt_file": CKF, "index_sha256": _EH["sha256"], "inter_sha256": _EH["inter_sha256"], "dataset": C.DS, "split": SPLIT, "model": MODEL, "arch": ARCH, "run": RUN, "seed": SEED, "run_dir": rd, "checkpoint": ck, "checkpoint_hash": ckh, "beam": K, "n_eval": n,
        "n_target_in_history": int((~el).sum()), "example_ids_sha256": hashlib.sha256("\n".join(eid).encode()).hexdigest(), "best_val_step": (done["p0"]["step"] if (PROTO == "P0" and done.get("p0")) else done["best"]["step"]), "best_val_ndcg": (done["p0"]["best"] if (PROTO == "P0" and done.get("p0")) else done["best"]["ndcg@10"]), "p0": done.get("p0"), "L_stop_step": (done["stopped"] or done["steps_done"]) if PROTO == "L" else None,
        "steps_done": done["steps_done"], "stopped": done["stopped"], "params": npar, "score_def": "sum_k log_softmax_full_vocab(logit_k)[c_k] (트라이 제약 beam, 재정규화 없음)",
        "R10": float(hit(10).mean()), "N10": float(N10.mean()), "R20": float(hit(20).mean()), "S_k": SV.mean(0).tolist(), "sec": round(time.time() - t0, 1), "index": os.environ.get("INDEX") or C.SPEC["inputs"]["index"],
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sst": {"art": ART["_path"], "art_sha256": ART["_sha256"], "n_merge": ART["n_merge"], "vocab_size": ART["vocab_size"], "eval_n": EVN, "avg_hist_tokens_eval": float(np.mean([len(e[1]) for e in q]))}}
json.dump(meta, open(base + ".json", "w"), indent=1, ensure_ascii=False)
print(MODEL, RUN, C.DS, SEED, SPLIT, "beam", K, "n", n, "R10/N10", round(meta["R10"], 4), round(meta["N10"], 4), "R20", round(meta["R20"], 4), "S_k", [round(v, 3) for v in meta["S_k"]], "정답-이력", meta["n_target_in_history"], flush=True)
if DO_TF:   # 교사 강제: 이력 + 정답 접두사 → 각 자리 전체 어휘 softmax의 정답 코드 NLL·Acc1
    NLL = np.zeros((n, 4), np.float32); ACC = np.zeros((n, 4), bool); lv = (OFF + CB * torch.arange(4, device=dev))[None]
    with torch.no_grad():
        for i in range(0, n, 128):
            b = q[i:i + 128]; x_, attn = enc_of(b, m); enc = m.encode(x_, attn, Wn); g = torch.tensor([e[2] for e in b], device=dev); y = It[g] + lv
            dec = torch.cat([torch.full_like(y[:, :1], C.PAD), y[:, :-1]], 1); lp = torch.log_softmax(m.decode_logits(enc, attn, dec, Wn).float(), -1)
            NLL[i:i + len(b)] = (-lp.gather(2, y[:, :, None])[:, :, 0]).cpu().numpy(); ACC[i:i + len(b)] = (lp.argmax(-1) == y).cpu().numpy()
    np.savez_compressed(base.replace(f"__b{K}", "__tf") + ".npz", example_id=eid, gt_code_NLL=NLL, gt_code_Acc1=ACC, probability_mask_id="full_vocab_softmax", checkpoint_hash=ckh)
    print("TF NLL_k", NLL.mean(0).round(3).tolist(), "Acc1_k", ACC.mean(0).round(3).tolist(), flush=True)
print("DONE", flush=True)
