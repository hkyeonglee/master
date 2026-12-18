# q9 공통 정의 — joint.py 머리 + q8/lib8.py 뒤에 exec. 누적 접두사 표현 G_t를 생성기의 출력 표현(AOUT)·다음 단계 입력(BIN)으로 쓴다. TRIE: 코드 임베딩 출력 그대로 정규화만 유효 자식으로(통제).
AOUT = int(E("AOUT", 0)); BIN = int(E("BIN", 0)); TRIE = int(E("TRIE", 0)); GSC = float(E("GSC", 128 ** 0.5)); QIN = int(E("QIN", 0)); QZ = E("QZ", ""); assert not (AOUT and TRIE) and (RMODE == "pfx" or not (AOUT or BIN))
def PARS(g): return [torch.zeros_like(g), P1[g], P2[g], P3[g]]   # 단계 t에서 정답(또는 후보 상품) 경로의 부모 노드
def gtabs(FF, Z):   # 누적 접두사 표현 표(고정 배율 GSC): [G_1(CB), G_2(n2), G_3(n3), G_4 = z(N)]
    if FF is None: return None   # 분해되지 않는 표현(독립 ID 대조): 출력·입력 표현으로 쓰지 않는 조건에서만 허용
    G1 = FF[0]; G2 = G1[U2[:, 0]] + FF[1]; G3 = G2[PAR3] + FF[2]; return [G1 * GSC, G2 * GSC, G3 * GSC, Z * GSC]
def attach_q0(Q, d):   # QIN(보완 B): 디코더 시작 입력 x_0 = e_PAD + W_0·sg(q). W_0는 0으로 초기화(시작점 = 기존 모형)
    if QIN: Q.q0 = nn.Linear(d, d, bias=False).to(dev); nn.init.zeros_(Q.q0.weight)
def start_emb(W, zq, n):   # [n, d]
    e0 = W[C.PAD].expand(n, -1)
    if not QIN or QZ == "zero": return e0
    return e0 + Q.q0((zq.roll(1, 0) if QZ == "shuf" else zq).detach().to(e0.dtype))
def q_add(W, zq, n):   # QIN=2: 모든 디코더 입력 자리에 같은 W_0·sg(q)를 더한다(추가 파라미터 없음). [n, d] 또는 None
    return (start_emb(W, zq, n) - W[C.PAD].expand(n, -1)) if (QIN == 2 and zq is not None) else None
def dec_hidden(m, enc, attn, emb): return m.base.decoder(inputs_embeds=emb, encoder_hidden_states=enc, encoder_attention_mask=attn).last_hidden_state
def path_emb(g, GS, W, zq=None):   # 디코더 입력 열. BIN: [x_0, G_1, G_2, G_3], 아니면 [x_0, e(c_1), e(c_2), e(c_3)]
    x0 = start_emb(W, zq, len(g)) if zq is not None else W[C.PAD].expand(len(g), -1)
    qa = q_add(W, zq, len(g)); rest = torch.stack([GS[0][P1[g]], GS[1][P2[g]], GS[2][P3[g]]], 1) if BIN else F.embedding((It[g] + (OFF + CB * torch.arange(4, device=dev))[None])[:, :3], W)
    return torch.cat([x0[:, None, :], rest if qa is None else rest + qa[:, None, :].to(rest.dtype)], 1)
def step_logp(m, h, t, child, GS, W):
    """h [n,d] = 단계 t의 디코더 상태, child [n,CB] = 자식 노드 번호(-1 = 없음). 반환 log 확률 [n,CB] (없는 자식 -inf).
    AOUT: h·G_t(자식)/√d 를 유효 자식 안에서 정규화. TRIE: 코드 임베딩 로짓을 유효 자식 안에서 정규화. 둘 다 아님: 기존(전체 어휘 정규화)."""
    ok = child >= 0
    if AOUT: lg = ((h * (m.d ** -0.5)).float() @ GS[t].float().T).gather(1, child.clamp(min=0))   # 수준 t의 전 접두사와 내적한 뒤 자식만 고름(자식별 모음보다 빠름, 값은 같음)
    else: lg = gen_logits(m, h, W).float()
    if AOUT or TRIE:
        if not AOUT: lg = lg[:, OFF + CB * t:OFF + CB * (t + 1)]
        return torch.log_softmax(lg.masked_fill(~ok, NI), -1).masked_fill(~ok, NI)
    return torch.log_softmax(lg, -1)[:, OFF + CB * t:OFF + CB * (t + 1)].masked_fill(~ok, NI)
def gen_loss(m, enc, attn, yb, gi, GS, Wl, zq=None):   # 생성 손실(교사 강제). 플래그가 모두 꺼져 있으면 joint8과 같은 식
    if BIN or QIN: h = dec_hidden(m, enc, attn, path_emb(gi, GS, Wl, zq))
    else: h = hidden(m, enc, attn, torch.cat([torch.zeros_like(yb[:, :1]), yb[:, :-1]], 1), Wl)
    if not (AOUT or TRIE): lg = gen_logits(m, h, Wl); return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1)), h, None
    pars = PARS(gi); cd = It[gi]; ls = [-step_logp(m, h[:, t], t, TT[t][pars[t]], GS, Wl).gather(1, cd[:, t:t + 1]).mean() for t in range(4)]
    return sum(ls) / 4, h, [float(l_) for l_ in ls]
@torch.no_grad()
def beam9(m, enc, attn, Bn, B, GS, Wn, step=None, gold=None, want_pruned=False, zq=None, renorm=False):   # renorm: 가산 항을 더한 뒤 유효 자식 안에서 다시 정규화
    """트라이 제약 빔 B. step(t, qi, child, ok, state) → (가산 점수 [nr,CB] 또는 None, 다음 state 표 또는 None). 반환 items, scores, gcum(log P_gen), val, surv[Bn,4], maxpr(버려진 접두사의 최대 점수)."""
    encr = enc.repeat_interleave(B, 0); attn_r = attn.repeat_interleave(B, 0); nr = Bn * B; qi = torch.arange(Bn, device=dev).repeat_interleave(B)
    scores = torch.full((Bn, B), NI, device=dev); scores[:, 0] = 0.0; par = torch.zeros(nr, dtype=torch.long, device=dev); gcum = torch.zeros(nr, device=dev); state = torch.zeros(nr, device=dev); maxpr = torch.full((Bn,), NI, device=dev); surv = torch.zeros((Bn, 4), dtype=torch.bool, device=dev)
    seq = torch.full((nr, 1), C.PAD, dtype=torch.long, device=dev); emb = (start_emb(Wn, zq, Bn).repeat_interleave(B, 0)[:, None, :] if QIN else Wn[C.PAD][None, None, :].expand(nr, 1, -1)); EMB = BIN or QIN; qa = q_add(Wn, zq, Bn); qa = None if qa is None else qa.repeat_interleave(B, 0)
    for t in range(4):
        ch = torch.where(torch.isfinite(scores.reshape(nr, 1)), TT[t][par], torch.full((nr, CB), -1, dtype=torch.long, device=dev)); ok = ch >= 0
        h = (dec_hidden(m, encr, attn_r, emb) if EMB else hidden(m, encr, attn_r, seq, Wn))[:, -1]; lp = step_logp(m, h, t, ch, GS, Wn); add, nxt = step(t, qi, ch.clamp(min=0), ok, state) if step else (None, None)
        st_ = lp if add is None else torch.where(ok, lp + add, torch.full_like(lp, NI))
        if renorm and add is not None: st_ = torch.log_softmax(st_, -1).masked_fill(~ok, NI)
        base = torch.where(torch.isfinite(scores), scores, torch.zeros_like(scores)).reshape(nr, 1); cv = (base + st_).view(Bn, B * CB)
        kk = min(B + (1 if want_pruned else 0), cv.shape[1]); top, ix = cv.topk(kk, 1)
        if want_pruned and kk > B: maxpr = torch.maximum(maxpr, top[:, B]); top, ix = top[:, :B], ix[:, :B]
        bm, ck = ix // CB, ix % CB; srow = ((torch.arange(Bn, device=dev) * B)[:, None] + bm).view(-1); newpar = ch[srow, ck.view(-1)]; gcum = gcum[srow] + torch.nan_to_num(lp[srow, ck.view(-1)], neginf=-1e30)
        seq = torch.cat([seq[srow], ck.view(-1, 1) + OFF + CB * t], 1)
        if EMB and t < 3: ne = (GS[t][newpar.clamp(min=0)] if BIN else F.embedding(ck.view(-1) + OFF + CB * t, Wn)); ne = ne if qa is None else ne + qa.to(ne.dtype); emb = torch.cat([emb[srow], ne[:, None, :].to(emb.dtype)], 1)
        scores = top; par = newpar.clamp(min=0)
        if nxt is not None: state = nxt[srow, ck.view(-1)]
        if gold is not None: surv[:, t] = ((newpar.view(Bn, B) == GID[t][gold][:, None]) & torch.isfinite(top)).any(1)
    itm = newpar.view(Bn, B); return itm, scores, gcum.view(Bn, B), (itm >= 0) & torch.isfinite(scores), surv, maxpr
@torch.no_grad()
def tf_logp9(m, enc, attn, cand, GS, Wn, zq=None):   # 후보 상품 [Bn,K]의 log P_gen(교사 강제, 빔과 같은 정규화)
    Bn, K = cand.shape; g = cand.reshape(-1); pars = PARS(g); cd = It[g]; encK = enc.repeat_interleave(K, 0); attK = attn.repeat_interleave(K, 0)
    if BIN or QIN: h = dec_hidden(m, encK, attK, path_emb(g, GS, Wn, None if zq is None else zq.repeat_interleave(K, 0)))
    else: h = hidden(m, encK, attK, torch.cat([torch.full((len(g), 1), C.PAD, dtype=torch.long, device=dev), (cd + (OFF + CB * torch.arange(4, device=dev))[None])[:, :3]], 1), Wn)
    return sum(step_logp(m, h[:, t], t, TT[t][pars[t]], GS, Wn).gather(1, cd[:, t:t + 1]).squeeze(1) for t in range(4)).view(Bn, K)
def lists9(itm, sc, val, HS):
    od = torch.where(val, sc, torch.full_like(sc, NI)).argsort(1, descending=True).cpu().numpy(); it_ = itm.cpu().numpy(); v_ = val.cpu().numpy(); s_ = sc.cpu().numpy()
    return [[(int(it_[r][j]), float(s_[r][j])) for j in od[r] if v_[r][j] and int(it_[r][j]) not in HS[r]] for r in range(len(HS))]
@torch.no_grad()
def gen_rank9(ex, bs=48):   # 생성기 단독 빔 20의 이력 제외 순위(학습 중 V-sel 감시용)
    zqa, FF, Z = state_eval(ex); Wn = m.emb_matrix(); GS = gtabs(FF, Z); RK = -np.ones(len(ex), np.int32)
    for i in range(0, len(ex), bs):
        b = ex[i:i + bs]; x_, lens_ = C.T.pad_inputs(b, dev); attn = (torch.arange(x_.shape[1], device=dev)[None, :] < lens_[:, None]).long(); itm, sc, gc, val, _, _ = beam9(m, m.encode(x_, attn, Wn), attn, len(b), BEAM, GS, Wn, zq=zqa[i:i + len(b)]); HS = [set(inter[e[0]][:-2]) for e in b]
        for r, (e, l_) in enumerate(zip(b, lists9(itm, sc, val, HS))): ids = [a_ for a_, _ in l_]; RK[i + r] = ids.index(e[2]) if e[2] in ids else -1
    return RK
