"""점검 2(chk_eval.py, CPU): 평가 규약 재현 양성 대조.
(A) 모형 무관 트라이 빔(etg_lib.trie_beam·beam_lists·eval_cases)에 표준 TIGER 체크포인트를 물려 eval24가 저장한 사례 파일과 대조한다(체크포인트 형식과 무관하게 같은 규약인지).
(B) ETEGRec smoke 체크포인트: stepper의 단계별 log 확률 = 공식 forward(교사 강제), 빔 점수 = 전 상품 전수 채점 점수, 이력 제외·정답-이력 처리, 색인 고정 guard.
test 분할은 쓰지 않는다. 사용법: DS=ToysRaw2014 CUDA_VISIBLE_DEVICES="" python -I obsgap/tune7.py sasprop/joint/q24/ext/etegrec/chk_eval.py --smoke_runs <smoke runs 폴더>"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import etg_lib as L
import common as C
ap = argparse.ArgumentParser(); ap.add_argument("--smoke_runs", default=f"{HERE}/smoke/runs"); ap.add_argument("--n", type=int, default=320); A = ap.parse_args()
FAILS = []; ok = lambda c, msg: (print("[OK]" if c else "[FAIL]", msg, flush=True), FAILS.append(msg) if not c else None)
dev = torch.device("cpu"); torch.set_num_threads(4); inter, tr, vsel, vj, te, N, _ = L.load_data(C); del te; ex = vj[:A.n]; K = 20
# ---------------- (A) 표준 TIGER 회귀
if C.DS == "ToysRaw2014":
    ref = np.load(f"{L.Q24}/cases/ToysRaw2014/vjudge/A__P0__std_g42__b20.npz"); refm = json.load(open(f"{L.Q24}/cases/ToysRaw2014/vjudge/A__P0__std_g42__b20.json"))
    codes = C.load()[1]; I = np.array([codes[i] for i in range(N)], np.int64); m = C.make_model(42, dev); ck = refm["checkpoint"]; assert L.sha256_file(ck) == refm["checkpoint_hash"]
    r_ = m.load_state_dict(torch.load(ck, map_location=dev), strict=True); m.eval()
    def mk_t(b): x, lens = C.T.pad_inputs(b, dev); attn = (torch.arange(x.shape[1])[None, :] < lens[:, None]).long(); return L.TigerStepper(m, x, attn, K, C.OFF, C.PAD)
    out = L.eval_cases(mk_t, I, inter, ex, 2, dev, K=K, bs=32); n = len(ex)
    ok(list(ref["user_id"][:n]) == [str(e[0]) for e in ex], f"(A) 사례 순서 = eval24 사례 파일(앞 {n})")
    for k in ("recommended_item_ids", "target_rank_within_saved_list", "survive", "n_valid_beam", "list_len_after_exclusion", "n_excluded_from_beam", "target_eligible", "R10", "R20"):
        ok(np.array_equal(out[k], ref[k][:n]), f"(A) {k} 완전 일치")
    d = float(np.nanmax(np.abs(out["recommended_scores"] - ref["recommended_scores"][:n]))); ok(d < 1e-3, f"(A) 점수 최대 차 {d:.2e}(CPU 대 GPU 부동소수)")
    ok(np.allclose(out["N10"], ref["N10"][:n]), f"(A) N10 일치: 앞 {n}사례 R10 {out['R10'].mean():.4f} N10 {out['N10'].mean():.4f}")
    cols = L.case_columns(C, inter, ex, 2, "vjudge", I)
    for k in cols: ok(np.array_equal(cols[k], ref[k][:n]), f"(A) 부가 열 {k} 일치")
    del m
# ---------------- (B) ETEGRec smoke 체크포인트
rd = f"{A.smoke_runs}/{C.DS}/etegrec_g42"; done = json.load(open(f"{rd}/_DONE.json")); code = json.load(open(f"{rd}/best.code.json")); I = L.check_codes(code, N); sem = np.load(L.tiger_emb_path(C))
O = L.load_official(); cj = json.load(open(f"{rd}/config.json")); cfg, _ = L.our_config(C.DS, 42, 768, cj["config"]["rqvae_path"], cj["config"]["save_path"], cj["note"]["overrides"])
m, mid = L.build_models(O, cfg, N + 1, None); m.load_state_dict(torch.load(f"{rd}/best.pt", map_location="cpu"), strict=True); mid.load_state_dict(torch.load(f"{rd}/best.pt.rqvae", map_location="cpu"), strict=True)
m.eval(); m.device = dev; mid.eval(); ct = torch.tensor(code)
c2 = L.codes_from_tokenizer(mid, sem, dev); ok(L.code_sha(c2) == L.code_sha(code) == done["final"]["code_sha"], "(B) 저장 색인 = 저장 토크나이저 재계산 색인 = _DONE 기록")
c3 = [list(r) for r in code]; c3[1], c3[2] = c3[2], c3[1]; ok(L.code_sha(c3) != L.code_sha(code), "(B) 색인 두 행만 바꿔도 해시가 달라짐(guard 민감)")
pj = json.load(open(done["joint"]["ckpt"][:-3] + ".code.json")); ok(L.code_sha(pj) == L.code_sha(code), "(B) finetune 단계 색인 = 교대 학습 최고 시점 색인(고정)")
ok(len({tuple(r) for r in I.tolist()}) == N, f"(B) SID 1:1(중복 없음), 넷째 코드 최대 {int(I[:, 3].max())}, 수준별 사용 코드 {[len(set(I[:, l].tolist())) for l in range(4)]}")
b = ex[:64]; x, att = L.etg_inputs(ct, [e[3] for e in b], dev); gold = torch.tensor(I[[e[2] for e in b]])
with torch.no_grad():
    lo = torch.log_softmax(m(input_ids=x.clone(), attention_mask=att, labels=gold).logits, -1).gather(2, gold[:, :, None])[:, :, 0]   # 공식 forward(교사 강제)
    st = L.EtgStepper(m, x, att, 1); ls = []
    for t in range(4): ls.append(st.logp(t).gather(1, gold[:, t:t + 1])[:, 0]); st.advance(torch.arange(len(b)), gold[:, t], t)
    ls = torch.stack(ls, 1)
ok(float((lo - ls).abs().max()) < 1e-4, f"(B) stepper 단계별 log 확률 = 공식 forward 교사 강제(최대 차 {float((lo - ls).abs().max()):.1e})")
ce = float(torch.nn.functional.cross_entropy(m(input_ids=x.clone(), attention_mask=att, labels=gold).logits.reshape(-1, 256), gold.reshape(-1)))
ok(abs(ce + float(lo.mean())) < 1e-5, f"(B) 점수 정규화 = 공식 code_loss(F.cross_entropy, 256 코드)와 같은 softmax(CE {ce:.4f})")
out = L.eval_cases(lambda bb: L.EtgStepper(m, *L.etg_inputs(ct, [e[3] for e in bb], dev), K), I, inter, ex[:64], 2, dev, K=K, bs=32)
TT, GID = L.build_trie(I, dev); nq = 6; dmax = 0.0; top1 = 0; order_ok = True; excl_ok = True; from transformers.modeling_outputs import BaseModelOutput
with torch.no_grad():
    for r in range(nq):
        e = ex[r]; x1, a1 = L.etg_inputs(ct, [e[3]], dev); enc = m.get_encoder()(inputs_embeds=m.get_input_embeddings(x1.clone(), a1), attention_mask=a1, return_dict=True).last_hidden_state; sc = []
        for i in range(0, N, 1024):
            g = torch.tensor(I[i:i + 1024]); lg = m.forward(encoder_outputs=BaseModelOutput(last_hidden_state=enc.expand(len(g), -1, -1)), attention_mask=a1.expand(len(g), -1), labels=g).logits
            sc.append(torch.log_softmax(lg, -1).gather(2, g[:, :, None])[:, :, 0].sum(1))
        sc = torch.cat(sc).numpy(); rec = out["recommended_item_ids"][r]; rs = out["recommended_scores"][r]; v = rec >= 0; H = set(inter[e[0]][:-2])
        dmax = max(dmax, float(np.abs(sc[rec[v]] - rs[v]).max())); order_ok &= bool((np.diff(rs[v]) <= 1e-6).all()); excl_ok &= not (set(rec[v].tolist()) & H)
        full = [i for i in np.argsort(-sc) if i not in H]; top1 += int(full[0] == rec[0])
ok(dmax < 1e-3, f"(B) 빔이 낸 상품 점수 = 전 상품 전수 채점(교사 강제) 점수(최대 차 {dmax:.1e}, {nq}사례×{N}상품)")
ok(order_ok and excl_ok, "(B) 추천 목록이 점수 내림차순이고 이력 상품(s[:-2] 전체)을 포함하지 않음")
print(f"  참고: 빔 1위 = 전수 채점 1위(이력 제외) {top1}/{nq} (빔은 근사 탐색이라 일치가 보장되지는 않음)")
ok(bool(((out["n_valid_beam"] - out["list_len_after_exclusion"]) == out["n_excluded_from_beam"]).all()) and int(out["n_valid_beam"].max()) <= K, "(B) 유효 빔 수 − 목록 길이 = 이력 제외 수")
# 이력 제외 단위 시험: 1위 상품을 이력에 넣으면 빠지고 나머지 순서는 유지, 정답이 이력이면 순위 0·eligible 0
itm = torch.tensor([[5, 3, 9, -1]]); scs = torch.tensor([[-1.0, -0.5, -2.0, float("-inf")]]); val = (itm >= 0) & torch.isfinite(scs)
l0 = L.beam_lists(itm, scs, val, [set()])[0]; l1 = L.beam_lists(itm, scs, val, [{3}])[0]
ok([a for a, _ in l0] == [3, 5, 9] and [a for a, _ in l1] == [5, 9], "(B) beam_lists: 점수순 정렬·무효 잎 제외·이력 상품 제외 뒤 순위 당김")
e = ex[0]; fake = {**inter, e[0]: inter[e[0]][:-2] + [e[2]] + inter[e[0]][-2:]}   # 정답 상품을 이력(s[:-2])에 끼워 넣은 가상 사용자
o2 = L.eval_cases(lambda bb: L.EtgStepper(m, *L.etg_inputs(ct, [x_[3] for x_ in bb], dev), K), I, fake, [e], 2, dev, K=K)
ok(int(o2["target_rank_within_saved_list"][0]) == 0 and not bool(o2["target_eligible"][0]) and o2["exclusion_reason"][0] == "target_in_history" and float(o2["R10"][0]) == 0.0, "(B) 정답이 이력에 있으면 eligible 0·순위 0·0점(분모 유지)")
# 트라이 제약: 색인에 없는 코드열은 나오지 않음(상품 번호로만 반환) + 비제약 대비 확인
with torch.no_grad():
    bb = ex[:16]; xx, aa = L.etg_inputs(ct, [e_[3] for e_ in bb], dev); free = m.generate(input_ids=xx.clone(), attention_mask=aa, n_return_sequences=20).numpy(); valid = {tuple(r) for r in I.tolist()}
    ninv = sum(tuple(s_) not in valid for q_ in free for s_ in q_.tolist())
print(f"  참고: 공식 비제약 빔 20의 출력 {free.shape[0] * 20}개 가운데 색인에 없는 코드열 {ninv}개(트라이 제약에서는 0)")
print("RESULT", "PASS" if not FAILS else f"FAIL {FAILS}", C.DS, flush=True)
