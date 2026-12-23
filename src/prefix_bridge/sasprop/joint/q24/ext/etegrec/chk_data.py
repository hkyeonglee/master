"""점검 1(chk_data.py, CPU): fw/common 분할 → 공식 Dataset·Collator 입력 변환이 사례 수·사용자 순서·내용을 보존하는지, 학습 입력이 s[:-2]에만 의존하는지.
사용법: DS=<DS> CUDA_VISIBLE_DEVICES="" python -I obsgap/tune7.py sasprop/joint/q24/ext/etegrec/chk_data.py"""
import os, sys, json, hashlib, copy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import etg_lib as L
import common as C
ok = lambda c, msg: (print("[OK]" if c else "[FAIL]", msg, flush=True), FAILS.append(msg) if not c else None); FAILS = []
inter, tr, vsel, vj, te, N, _ = L.load_data(C); tr0, vs0, vj0, te0 = C.splits(inter, C.load()[1])
ok((len(tr), len(vsel), len(vj), len(te)) == (len(tr0), len(vs0), len(vj0), len(te0)), f"사례 수 = fw/common.splits: 학습 {len(tr)} / V-sel {len(vsel)} / V-judge {len(vj)} / test {len(te)}")
ok(all([e[0] for e in a] == [e[0] for e in b] for a, b in ((tr, tr0), (vsel, vs0), (vj, vj0), (te, te0))), "사용자 순서 = fw/common.splits(네 분할 모두)")
ok(len(vsel) + len(vj) == len(inter) == len(te) and not ({e[0] for e in vsel} & {e[0] for e in vj}), "V-sel ∪ V-judge = 전체 사용자, 겹침 없음, test = 사용자당 1")
ok(all(C.TR.is_judge(e[0]) for e in vj) and not any(C.TR.is_judge(e[0]) for e in vsel), "V-sel/V-judge = 사용자 sha1 홀짝")
n = L.assert_train_only(inter, tr); L.assert_eval_cases(inter, vsel, 2); L.assert_eval_cases(inter, vj, 2); L.assert_eval_cases(inter, te, 1)
ok(True, f"학습 예시 {n}개 = 사용자별 s[:-2] 연속 접두사(이력 최근 20) 독립 재구성과 일치; V 정답 = s[-2]·이력 s[:-2], test 정답 = s[-1]·이력 s[:-1]")
O = L.load_official(); cfg, _ = L.our_config(C.DS, 42, 768, None, "/nonexistent")
seq = L.to_seqs(tr); ds = O.data.SequentialSplitDataset(config=cfg, n_items=N + 1, inter_seq=seq); col = O.data.Collator(eos_token_id=-1, pad_token_id=0, max_length=cfg["max_length"])
ok(len(ds) == len(tr) and all(ds[i][0] == [x + 1 for x in tr[i][3]] and ds[i][1] == [tr[i][2] + 1] for i in range(0, len(tr), 97)), "공식 Dataset 항목 = (이력 상품 +1, [정답 +1]), 순서 보존")
idx = [0, 1, len(tr) // 2, len(tr) - 1] + list(range(1000, 1060)); b = col([ds[i] for i in idx])
ok(all(b["input_ids"][r, :len(tr[i][3])].tolist() == [x + 1 for x in tr[i][3]] and (b["input_ids"][r, len(tr[i][3]):] == 0).all() and int(b["targets"][r, 0]) == tr[i][2] + 1 for r, i in enumerate(idx)),
   "공식 Collator: 오른쪽 0 채움, 잘림 없음(이력 ≤ 20 < max_length 210), 정답 일치")
code = [[-1] * 4] + [[i % 256, (i // 256) % 256, 7, 0] for i in range(N)]; ct = torch.tensor(code)
x = ct[b["input_ids"]].contiguous().clone().view(len(idx), -1); x2, att2 = L.etg_inputs(ct, [tr[i][3] for i in idx], torch.device("cpu"))
ok(torch.equal(x, x2) and torch.equal((x != -1), att2), "평가기 입력(etg_inputs) = 공식 trainer 입력 구성(코드 표 조회, 채움 -1, mask)")
h = lambda s_: hashlib.sha256(json.dumps(s_).encode()).hexdigest(); h0 = h(seq); rng = np.random.default_rng(0); pert = {u: s[:-2] + [int(v) for v in rng.integers(0, N, 2)] for u, s in inter.items()}
trp = C.T.build_split(pert, C.load()[1], {u: None for u in pert}, "train", 20)
ok(h(L.to_seqs(trp)) == h0, "누수 민감도: 모든 사용자의 s[-2:]를 무작위 상품으로 바꿔도 학습 입력 해시 동일")
full = {u: s + [0, 0] for u, s in inter.items()}; trf = C.T.build_split(full, C.load()[1], {u: None for u in full}, "train", 20)
ok(h(L.to_seqs(trf)) != h0, "누수 민감도: s 전체를 학습 구간으로 주면 해시가 달라짐(검사가 민감함)")
ok(sum(len(q) - 1 for q in seq) == sum(min(t, 20) for s in inter.values() for t in range(1, len(s) - 2)), "학습 이력 토큰 총량 = s[:-2] 기준 기대값")
ep = L.tiger_emb_path(C); emb = np.load(ep, mmap_mode="r"); ok(emb.shape == (N, 768), f"입력 임베딩 {ep} {emb.shape}(기준 TIGER 토크나이저 입력과 같은 파일)")
print("RESULT", "PASS" if not FAILS else f"FAIL {FAILS}", C.DS, flush=True)
