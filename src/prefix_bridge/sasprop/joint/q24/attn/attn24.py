"""q24 attention 배분 분석(attn24.py) — 재학습 없음. PPT 주 결과와 같은 체크포인트(run_manifest의 test·L·beam 20 셀)를 sha256으로 확인하고 읽는다.
입력: test 사례 전부(입력 s[:-1]의 최근 20개, 정답 s[-1]), 교사 강제(정답 접두사). 모든 모형이 같은 사례(example_id sha256 assert).
env: DS RUNS_SFX SEED CASEJSON(= PPT가 쓴 사례 파일의 .json 메타)   실행: obsgap/tune7.py 경유(동률 셔플 끔, 인덱스 지정)
측정(head 평균, 층별):
 [TIGER encoder self-attention] 질의 token마다 self / 같은 아이템의 다른 token(IN) / 다른 아이템 token(OUT). 내부 비중 = IN / (IN + OUT). 우연 수준 = 3 / (4n − 1).
 [제안 방법 encoder] intra 블록: 구조상 같은 아이템 안(자기 이하 자리)만 본다 → 자리별 배분만 기록. inter 블록: 아이템 요약 사이 attention(자기 아이템 / 다른 아이템).
 [decoder cross-attention, 두 모형 공통] 단계 t(c1~c4 예측)마다 아이템별 질량 p_i(TIGER: 4 token 합, 제안: a_i)와 코드 자리별 질량 q_j(TIGER: 자리 j token 합, 제안: Σ_i a_i b_ij).
출력: q24/attn/out/<DS>/<MODEL>_g<seed>.npz (사례별 값) + .json"""
import os, sys, json, hashlib, time
R_ = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint"; os.environ.setdefault("NAME", "Q11")
exec(open(f"{R_}/joint.py").read().split('if MODE == "base":')[0]); exec(open(f"{R_}/q8/lib8.py").read()); exec(open(f"{R_}/q9/lib9.py").read()); exec(open(f"{R_}/q10/lib10.py").read()); exec(open(f"{R_}/q11/lib11.py").read())
sys.path.insert(0, f"{R_}/q20"); import lib20 as L20
assert TRIE == 0 and not ATOMIN and not XLAST
_EH = {r["ds"]: r for r in map(json.loads, open(f"{R_}/q24/expected_hashes.jsonl"))}[C.DS]
assert inter == json.load(open(C.SPEC["inputs"]["inter"])), "동률 셔플이 켜져 있음(tune7 경유 필요)"
_ip = os.environ.get("INDEX") or C.SPEC["inputs"]["index"]; assert hashlib.sha256(open(_ip, "rb").read()).hexdigest() == _EH["sha256"], ("인덱스 불일치", _ip)
MJ = json.load(open(E("CASEJSON"))); ARCH = MJ["arch"]; assert ARCH in ("A", "HP") and MJ["seed"] == SEED if "seed" in MJ else True
assert MJ["dataset"] == C.DS and MJ["split"] == "test"
ck = MJ["checkpoint"]; ckh = hashlib.sha256(open(ck, "rb").read()).hexdigest(); assert ckh == MJ["checkpoint_hash"], ("체크포인트가 PPT 사례 파일과 다름", ck)
if ARCH == "A": m = C.make_model(SEED, dev); assert type(m).__name__ == "Xfer" and m.emb_matrix() is m.base.shared.weight
else: m = L20.build(ARCH, SEED, dev, C)
res = m.load_state_dict(torch.load(ck, map_location=dev), strict=True); m.eval(); assert not res.missing_keys and not res.unexpected_keys
ex = te; users = [str(e[0]) for e in ex]; eid = [f"test:{u}" for u in users]
assert hashlib.sha256("\n".join(eid).encode()).hexdigest() == MJ["example_ids_sha256"], "사례 집합이 PPT 평가와 다름"
q = [mk(e[0], e[3], e[2]) for e in ex]; n = len(q); assert n == len(inter)
Wn = m.emb_matrix(); NL = 4; lv = (OFF + CB * torch.arange(4, device=dev))[None]
ST = {}                                                                     # 분석용 임시 저장
if ARCH == "A":
    for _mod in m.base.modules():                                             # transformers 5: sdpa 경로는 가중치를 돌려주지 않는다 → 같은 식의 eager 경로로(출력 동일성은 아래 NLL 대조로 확인)
        if type(_mod).__name__ == "T5Attention": _mod.config._attn_implementation = "eager"
    _ef, _df = m.base.encoder.forward, m.base.decoder.forward
    def ef(*a, **k): k["output_attentions"] = True; o = _ef(*a, **k); ST["enc"] = [w.float() for w in o.attentions]; return o
    def df(*a, **k): k["output_attentions"] = True; o = _df(*a, **k); ST["x"] = [w.float() for w in o.cross_attentions]; return o
    m.base.encoder.forward, m.base.decoder.forward = ef, df
else:
    import types
    _ts, _hca = m.t5_self, m.hca
    def ts(self, blk, h, pb, mask):                                           # lib20.t5_self와 같은 식으로 가중치만 다시 계산(평가 모드라 dropout 없음)
        sl = blk.layer[0]; a = sl.SelfAttention; N, S, _ = h.shape; nh, dk = a.n_heads, a.key_value_proj_dim; x_ = sl.layer_norm(h)
        sh = lambda t: t.view(N, S, nh, dk).transpose(1, 2)
        w = torch.softmax(((sh(a.q(x_)) @ sh(a.k(x_)).transpose(-1, -2)).float() + pb).masked_fill(~mask, float("-inf")), -1)
        ST.setdefault("intra" if S == 4 and any(blk is b for b in self.intra) else "inter", []).append(w)
        return _ts(blk, h, pb, mask)
    def hca(self, i, hidden, r, h, im):
        self._keep_attn = True; o = _hca(i, hidden, r, h, im); aI, bC = (t.float() for t in self._attn); ST.setdefault("x", []).append((aI, bC))
        layer = self.base.decoder.block[i].layer[1]; a = layer.EncDecAttention; nh, dk = a.n_heads, a.key_value_proj_dim; R, T, _ = hidden.shape; n_ = r.shape[1]   # 두 경로 출력 크기: r 경로(oI) / h 경로(oC), 출력 사영 W_O 뒤(선형이라 합 = 실제 출력)
        vI = a.v(r).view(R, n_, nh, dk).transpose(1, 2).float(); vC = self.vc[i](h).view(R, n_, 4, nh, dk).permute(0, 3, 1, 2, 4).float()
        oI = aI @ vI; oC = torch.einsum("rhtn,rhtnd->rhtd", aI, torch.einsum("rhtnj,rhnjd->rhtnd", bC, vC))
        pj = lambda t: a.o(t.transpose(1, 2).reshape(R, T, nh * dk).to(a.o.weight.dtype)).float()
        uI, uC = pj(oI), pj(oC); assert a.o.bias is None; ST["xo_err"] = max(ST.get("xo_err", 0.), float((o.float() - hidden.float() - uI - uC).abs().max()))
        ST.setdefault("xo", []).append(torch.stack([uI.norm(dim=-1), uC.norm(dim=-1), (uI + uC).norm(dim=-1), F.cosine_similarity(uI, uC, dim=-1)], -1)); return o
    m.t5_self, m.hca = types.MethodType(ts, m), types.MethodType(hca, m)
acc = {}
def put(k, v, i): v = v.detach().cpu().numpy().astype(np.float32); acc.setdefault(k, np.full((n,) + v.shape[1:], np.nan, np.float32))[i:i + len(v)] = v
t0 = time.time(); bs = 128; NLL = np.zeros((n, 4), np.float32)
with torch.no_grad():
    for i in range(0, n, bs):
        b = q[i:i + bs]; ST.clear(); x_, attn = enc_of(b, m); Bn, L = x_.shape; ni = L // 4; enc = m.encode(x_, attn, Wn)
        g = torch.tensor([e[2] for e in b], device=dev); y = It[g] + lv; dec = torch.cat([torch.full_like(y[:, :1], C.PAD), y[:, :-1]], 1)
        lp = torch.log_softmax(m.decode_logits(enc, attn, dec, Wn).float(), -1); NLL[i:i + Bn] = (-lp.gather(2, y[:, :, None])[:, :, 0]).cpu().numpy()
        am = attn.bool(); im = am[:, 3::4]; nv = im.sum(1); put("n_items", nv.float(), i)
        last = (nv - 1).clamp(min=0); ar = torch.arange(Bn, device=dev)
        item_of = torch.arange(L, device=dev) // 4; same = (item_of[:, None] == item_of[None, :]); eye = torch.eye(L, dtype=torch.bool, device=dev)
        qm = am.float()                                                         # 유효 질의 token
        lastq = (item_of[None, :] == last[:, None]).float() * qm                # 마지막 아이템의 token만
        if ARCH == "A":
            IN, OUT, SELF, SAMEPOS, PH = [], [], [], [], []
            for w in ST["enc"]:                                                 # [B, H, L, L]
                wh = w.mean(1); s_ = (wh * eye[None]).sum(-1); in_ = (wh * (same & ~eye)[None]).sum(-1); out_ = (wh * (~same)[None]).sum(-1)
                sp = (wh * ((~same) & ((torch.arange(L, device=dev)[:, None] % 4) == (torch.arange(L, device=dev)[None, :] % 4)))[None]).sum(-1)
                IN.append(in_); OUT.append(out_); SELF.append(s_); SAMEPOS.append(sp)
                ih = (w * (same & ~eye)[None, None]).sum(-1); oh = (w * (~same)[None, None]).sum(-1); PH.append(((ih / (ih + oh).clamp(min=1e-12)) * qm[:, None]).sum(-1) / qm.sum(-1, keepdim=True))   # head별 내부 비중 [B, H]
            IN, OUT, SELF, SAMEPOS = (torch.stack(t, 1) for t in (IN, OUT, SELF, SAMEPOS))   # [B, 층, L]
            sh_ = IN / (IN + OUT).clamp(min=1e-12)                              # token별 내부 비중
            def avg(v, wq): return (v * wq[:, None]).sum(-1) / wq.sum(-1, keepdim=True).clamp(min=1)
            put("enc_share", avg(sh_, qm), i); put("enc_share_last", avg(sh_, lastq), i); put("enc_self", avg(SELF, qm), i); put("enc_in", avg(IN, qm), i); put("enc_out", avg(OUT, qm), i)
            put("enc_out_samepos", avg(SAMEPOS / OUT.clamp(min=1e-12), qm), i)   # 다른 아이템에 준 것 가운데 같은 코드 자리 몫
            put("enc_share_pos", torch.stack([avg(sh_, qm * (torch.arange(L, device=dev)[None] % 4 == j).float()) for j in range(4)], -1), i)   # [B, 층, 질의 코드 자리]
            put("enc_share_head", torch.stack(PH, 1), i)                       # [B, 층, H]
            nout = (nv * 4 - 4).clamp(min=1).float()[:, None, None]             # 다른 아이템의 유효 key 수
            put("enc_in_perkey", avg(IN / 3, qm), i); put("enc_out_perkey", avg(OUT / nout, qm), i)   # key 하나당 평균 가중치
            DL = (-3, -2, -1, 1, 2, 3)
            def offw(wh):                                                       # 거리 맞춘 대조: 상대 위치 δ마다 key가 같은 아이템일 때 / 다른 아이템일 때 평균 가중치 [B, 6, 2]
                row = []
                for dl in DL:
                    dg = torch.diagonal(wh, offset=dl, dim1=-2, dim2=-1); p_ = torch.arange(L - abs(dl), device=dev) + max(-dl, 0); k_ = p_ + dl
                    val = (am[:, p_] & am[:, k_]).float(); ins = (item_of[p_] == item_of[k_]).float()[None]
                    row.append(torch.stack([(dg * val * ins).sum(-1) / (val * ins).sum(-1), (dg * val * (1 - ins)).sum(-1) / (val * (1 - ins)).sum(-1)], -1))
                return torch.stack(row, 1)
            put("enc_off_w", torch.stack([offw(w.mean(1)) for w in ST["enc"]], 1), i)   # [B, 층, 6, 2]
            pb_ = m.base.encoder.block[0].layer[0].SelfAttention.compute_bias(L, L, device=dev).float()   # 위치 bias만으로 만든 attention(내용 점수 0) = 위치만으로 기대되는 값
            wp = torch.softmax(pb_.expand(Bn, -1, -1, -1).masked_fill(~am[:, None, None, :], float("-inf")), -1).mean(1)
            ip_ = (wp * (same & ~eye)[None]).sum(-1); op_ = (wp * (~same)[None]).sum(-1); shp = ip_ / (ip_ + op_).clamp(min=1e-12)
            put("enc_share_posonly", torch.stack([(shp * qm).sum(-1) / qm.sum(-1).clamp(min=1), (shp * lastq).sum(-1) / lastq.sum(-1).clamp(min=1)], -1), i)   # [B, (전체, 마지막 아이템)]
            put("enc_share_posonly_pos", torch.stack([(shp * qm * (torch.arange(L, device=dev)[None] % 4 == j).float()).sum(-1) / (qm * (torch.arange(L, device=dev)[None] % 4 == j).float()).sum(-1).clamp(min=1) for j in range(4)], -1), i)
            put("enc_off_w_posonly", offw(wp), i)
            X = torch.stack([w.mean(1) for w in ST["x"]], 1)                    # [B, 층, T, L]
            P = X.reshape(Bn, NL, 4, ni, 4).sum(-1); Q = X.reshape(Bn, NL, 4, ni, 4).sum(-2)
            PHh = torch.stack([w.reshape(Bn, w.shape[1], 4, ni, 4).sum(-1) for w in ST["x"]], 1)   # head별 아이템 질량 [B, 층, H, T, n]
        else:
            W4 = torch.stack([w.mean(1) for w in ST["intra"]], 1).reshape(len(ST["intra"]), Bn, ni, 4, 4) if False else torch.stack([w.mean(1).reshape(Bn, ni, 4, 4) for w in ST["intra"]], 1)   # [B, 층, n, 질의, 키]
            imf = im.float(); put("intra_w", (W4 * imf[:, None, :, None, None]).sum(2) / nv.clamp(min=1)[:, None, None, None].float(), i)   # 아이템 평균 [B, 층, 4, 4]
            Wr = torch.stack([w.mean(1) for w in ST["inter"]], 1)              # [B, 층, n, n]
            sr = torch.diagonal(Wr, dim1=-2, dim2=-1); put("inter_self", (sr * imf[:, None]).sum(-1) / nv.clamp(min=1)[:, None].float(), i)
            put("inter_self_last", sr[ar, :, last], i)
            put("inter_last_to_prev", Wr[ar, :, last, (last - 1).clamp(min=0)], i)   # 마지막 아이템 요약이 직전 아이템에 준 질량(n ≥ 2에서만 의미)
            P = torch.stack([a.mean(1) for a, _ in ST["x"]], 1)                 # [B, 층, T, n]
            Q = torch.stack([torch.einsum("bhtn,bhtnj->bhtj", a, bc).mean(1) for a, bc in ST["x"]], 1)   # [B, 층, T, 4]
            PHh = torch.stack([a for a, _ in ST["x"]], 1)
            put("x_out_norm", torch.stack(ST["xo"], 1), i); XOERR = max(globals().get("XOERR", 0.), ST["xo_err"])   # [B, 층, T, (|r 경로|, |h 경로|, |합|, cos)]
            put("x_b_last", torch.stack([bc.mean(1)[ar, :, last] for _, bc in ST["x"]], 1), i)   # 마지막 아이템 안 코드 배분 b [B, 층, T, 4]
        put("x_code", Q, i)                                                     # 코드 자리별 질량 [B, 층, T, 4]
        put("x_last", P[ar, :, :, last], i)                                     # 마지막(직전) 아이템 질량 [B, 층, T]
        ent = -(P.clamp(min=1e-12).log() * P).sum(-1); put("x_neff", ent.exp(), i)   # 유효 아이템 수
        eh = -(PHh.clamp(min=1e-12).log() * PHh).sum(-1); put("x_neff_head", eh.exp().mean(2), i); put("x_pmax_head", PHh.max(-1).values.mean(2), i); put("x_last_headmax", PHh[ar, :, :, :, last].max(2).values, i)   # head별로 계산한 뒤 평균(head 평균이 분포를 평평하게 만드는 효과 배제)
        rec = torch.stack([torch.where((last - r_ >= 0)[:, None, None], P[ar, :, :, (last - r_).clamp(min=0)], torch.full_like(P[:, :, :, 0], float("nan"))) for r_ in range(5)], -1); put("x_rec", rec, i)   # 최근 순서 0~4 [B, 층, T, 5]
od = f"{R_}/q24/attn/out/{C.DS}"; os.makedirs(od, exist_ok=True); base = f"{od}/{MJ['model']}_g{SEED}"
tf = np.load(E("CASEJSON").replace("__b20.json", "__tf.npz")) if os.path.exists(E("CASEJSON").replace("__b20.json", "__tf.npz")) else None
if tf is not None: d_ = float(np.abs(tf["gt_code_NLL"] - NLL).max()); assert d_ < 2e-3, ("교사 강제 NLL이 PPT 평가 원자료와 다름", d_)   # 같은 모형·같은 사례 확인(양성 대조)
np.savez_compressed(base + ".npz", example_id=np.array(eid), NLL=NLL, checkpoint_hash=ckh, **acc)
json.dump({"dataset": C.DS, "model": MJ["model"], "arch": ARCH, "seed": SEED, "checkpoint": ck, "checkpoint_hash": ckh, "case_json": E("CASEJSON"), "n": n, "tf_nll_maxdiff": (d_ if tf is not None else None), "xo_err": globals().get("XOERR"), "sec": round(time.time() - t0, 1)}, open(base + ".json", "w"), indent=1, ensure_ascii=False)
print("DONE", C.DS, MJ["model"], SEED, "n", n, "NLL", NLL.mean(0).round(3).tolist(), "tf 대조", (d_ if tf is not None else "없음"), {k: np.nanmean(v, 0).round(3).tolist() for k, v in acc.items() if k in ("enc_share", "x_last", "inter_self")}, flush=True)
