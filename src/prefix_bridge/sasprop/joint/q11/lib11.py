# q11 공통 — joint.py 머리 + q8/lib8.py + q9/lib9.py + q10/lib10.py 뒤에 exec. GEN=base(순수 TIGER, TRIE=0) | q9t(Q9_T, TRIE=1; GCK=best|ck_<step>)
GEN = E("GEN", "base"); XLAST = int(E("XLAST", 0)); Q11 = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q11"; DSN = C.DS
TLAYERS = int(E("TLAYERS", 0))
if TLAYERS:   # 용량 대조: 인코더·디코더 층 수를 바꾼 TIGER
    _mk11 = C.T.make_model; C.T.make_model = lambda cj, seed=None, overrides=None: _mk11(cj, seed=seed, overrides={**(overrides or {}), "num_layers": TLAYERS, "num_decoder_layers": TLAYERS})
def load_gen():
    if GEN == "base": assert TRIE == 0; m_ = C.load_model(f"{C.RUNS}/base_g{SEED}", dev)
    elif GEN == "init": m_ = C.make_model(SEED, dev)   # 학습 전 초기화 모형
    elif GEN.startswith("t11:"): assert TRIE == 0; m_ = C.make_model(SEED, dev); m_ = atomize(m_) if ATOMIN else m_; m_.load_state_dict(torch.load(f"{os.path.dirname(OUT)}/{GEN[4:]}_g{SEED}/{E('GCK', 'best')}.pt", map_location=dev, weights_only=False)["m"])
    else: assert TRIE == 1; m_ = C.make_model(SEED, dev); m_.load_state_dict(torch.load(f"{os.path.dirname(OUT)}/Q9_T_g{SEED}/{E('GCK', 'best')}.pt", map_location=dev, weights_only=False)["m"])
    m_.eval(); return m_
class PFF11(nn.Module):
    def __init__(s, h, p): super().__init__(); s.c1 = nn.Linear(h, h); s.c2 = nn.Linear(h, h); s.d1 = nn.Dropout(p); s.d2 = nn.Dropout(p)
    def forward(s, x): return s.d2(s.c2(F.relu(s.d1(s.c1(x))))) + x
class SAS11(nn.Module):   # sasprop/sas_var.py의 SASRec(K=20, tied)과 같은 구조·키
    def __init__(s, N, h=128, nl=2, nh=2, p=0.2, L=20, K=20):
        super().__init__(); s.L = L; s.item_emb = nn.Embedding(N + 1, h, padding_idx=0); s.pos_emb = nn.Embedding(L, h); s.drop = nn.Dropout(p)
        s.aln = nn.ModuleList([nn.LayerNorm(h, eps=1e-8) for _ in range(nl)]); s.att = nn.ModuleList([nn.MultiheadAttention(h, nh, dropout=p, batch_first=True) for _ in range(nl)])
        s.fln = nn.ModuleList([nn.LayerNorm(h, eps=1e-8) for _ in range(nl)]); s.ff = nn.ModuleList([PFF11(h, p) for _ in range(nl)]); s.last = nn.LayerNorm(h, eps=1e-8)
        ii = torch.arange(L)[:, None]; jj = torch.arange(L)[None, :]; s.register_buffer("cm", (jj > ii) | (jj <= ii - K))
    def feats(s, x, emb=None):   # emb: 입력 임베딩을 바깥에서 주는 경우(기울기 분석용)
        B_, T_ = x.shape; h = (s.item_emb(x) if emb is None else emb) * s.item_emb.embedding_dim ** 0.5 + s.pos_emb(torch.arange(T_, device=x.device))[None]
        h = s.drop(h); keep = (x != 0).unsqueeze(-1); h = h * keep
        for i in range(len(s.att)):
            q = s.aln[i](h); o, _ = s.att[i](q, h, h, attn_mask=s.cm[:T_, :T_], need_weights=False); h = q + o; h = s.ff[i](s.fln[i](h)) * keep
        return s.last(h)
    def logits(s, f): return f @ s.item_emb.weight[1:].T
def load_sas(tag="", K=20, nl=2, init=False):   # tag 예: "", "_ep10", "_L4"(K20 4층); K=1은 파일 이름 sas_<DS>_K1_g<seed>
    s_ = SAS11(N, nl=nl, K=K).to(dev)
    if init:
        torch.manual_seed(SEED)
        for n_, w in s_.named_parameters():
            if w.dim() > 1: nn.init.xavier_normal_(w)
    else: st = torch.load(f"{Q11}/out/sas_{DSN}_K{K}{tag}_g{SEED}.pt" if "_ep" not in tag else f"{Q11}/out/sas_{DSN}_K{K}_g{SEED}{tag}.pt", map_location=dev); st = st["m"] if "m" in st else st; s_.load_state_dict(st)
    s_.eval(); return s_
def sas_x(ex): return torch.tensor([[0] * (20 - len(e[3][-20:])) + [i + 1 for i in e[3][-20:]] for e in ex], device=dev)
def mk(u, hist, B_): hist = list(hist)[-20:]; return (u, [t_ for i in hist for t_ in T10.item_tokens(codes[i])], B_, hist)
I_np = I; BY3 = {}; BY2 = {}; BY1 = {}
for v_ in range(N): BY3.setdefault(int(p3[v_]), []).append(v_); BY2.setdefault(int(p2[v_]), []).append(v_); BY1.setdefault(int(p1[v_]), []).append(v_)
def pick_alt(A_, ban, rng, kind):   # A와 (3: 코드 3개 공유, 없으면 2개 / 1: 첫 코드만 공유 / 0: 첫 코드도 다름)인 다른 상품. 반환 (상품, 실제 공유 길이) 또는 (-1, -1)
    if kind == 3:
        for lv, pool in ((3, BY3[int(p3[A_])]), (2, BY2[int(p2[A_])])):
            c = [v for v in pool if v != A_ and v not in ban and (lv == 3 or p3[v] != p3[A_])]
            if c: return int(c[rng.integers(len(c))]), lv
        return -1, -1
    if kind == 1:
        c = [v for v in BY1[int(p1[A_])] if p2[v] != p2[A_] and v not in ban]
        return (int(c[rng.integers(len(c))]), 1) if c else (-1, -1)
    while True:
        v = int(rng.integers(N))
        if p1[v] != p1[A_] and v not in ban: return v, 0
def other_ctx(e, rng):   # 다른 사용자의 학습 이력 조각(A·B 제외, 최대 19개)
    while True:
        o = tr[int(rng.integers(len(tr)))]; h_ = [i for i in o[3] if i not in (e[3][-1], e[2])][-19:]
        if o[0] != e[0] and len(h_) >= 1: return h_
def conds11(orig, new, seed=1):   # 조건별 예 목록(같은 길이·정렬). new = 새 문맥 예(없으면 생성). 반환 (dict, lvl3 배열, 유효 표시)
    rng = np.random.default_rng(seed); D = {k: [] for k in ("orig", "new", "onlyA", "noA", "new_noA", "orig_A3", "orig_A1", "orig_A0", "new_A3", "new_A1", "new_A0")}; lv3 = []; ok = []
    for j, e in enumerate(orig):
        u, B_, H = e[0], e[2], e[3]; A_ = H[-1]; Pn = (new[j][3][:-1] if new is not None else other_ctx(e, rng)); Po = H[:-1]; ban = set(H) | set(Pn) | {B_}
        a3, l3 = pick_alt(A_, ban, rng, 3); a1, l1 = pick_alt(A_, ban, rng, 1); a0, _ = pick_alt(A_, ban, rng, 0); lv3.append(l3); ok.append((a3 >= 0, a1 >= 0, len(Po) >= 1))
        a3 = a3 if a3 >= 0 else a0; a1 = a1 if a1 >= 0 else a0
        D["orig"].append(mk(u, H, B_)); D["new"].append(mk(u, Pn + [A_], B_)); D["onlyA"].append(mk(u, [A_], B_)); D["noA"].append(mk(u, Po if Po else [A_], B_)); D["new_noA"].append(mk(u, Pn, B_))
        for nm, P_ in (("orig", Po), ("new", Pn)):
            for k_, a_ in (("A3", a3), ("A1", a1), ("A0", a0)): D[f"{nm}_{k_}"].append(mk(u, list(P_) + [a_], B_))
    return D, np.array(lv3), np.array(ok)
OFFS = (OFF + CB * torch.arange(4, device=dev))[None]
def dec_in(g): return torch.cat([torch.full((len(g), 1), C.PAD, dtype=torch.long, device=dev), (It[g] + OFFS)[:, :3]], 1)
def dmask(attn):   # XLAST=1: 디코더 교차 주의가 마지막 상품의 4자리(문맥이 섞인 인코더 출력)만 보게 한다. 인코더는 전체 이력을 본다
    if not XLAST: return attn
    L = attn.sum(1); pos = torch.arange(attn.shape[1], device=attn.device)[None]; return ((pos >= (L - TOKL)[:, None]) & (pos < L[:, None])).long()
ATOMIN = int(E("ATOMIN", 0)); TOKL = 1 if ATOMIN else 4   # ATOMIN=1: 인코더 입력을 상품당 원자 토큰 하나(새 상품 임베딩 표)로. 디코더·출력(SID 자기회귀)은 그대로
def enc_of(b, m_):
    if ATOMIN: ln = [len(e[3]) for e in b]; xn = np.zeros((len(b), max(ln)), np.int64); [xn[r].__setitem__(slice(0, ln[r]), e[3]) for r, e in enumerate(b)]; x_ = torch.tensor(xn, device=dev); lens_ = torch.tensor(ln, device=dev)
    else: x_, lens_ = C.T.pad_inputs(b, dev)
    attn = (torch.arange(x_.shape[1], device=dev)[None, :] < lens_[:, None]).long(); return x_, attn
def atomize(m_):   # 원자 입력 표를 모형에 붙이고 encode를 바꾼다
    g = torch.Generator().manual_seed(SEED * 7919 + 3); m_.atom = nn.Parameter((torch.randn(N, m_.d, generator=g) * float(m_.W_in.detach().pow(2).mean().sqrt())).to(dev)); m_.encode = lambda x, attn, W=None: m_.base.encoder(inputs_embeds=F.embedding(x, m_.atom), attention_mask=attn).last_hidden_state; return m_
@torch.no_grad()
def tiger_tf(m_, ex, bs=256):   # 교사 강제 단계별 정답 코드 log 확률 [n,4], 유효 자식 안 순위 [n,4]
    Wn = m_.emb_matrix(); LP = np.zeros((len(ex), 4), np.float32); RK = np.zeros((len(ex), 4), np.int32)
    for i in range(0, len(ex), bs):
        b = ex[i:i + bs]; x_, attn = enc_of(b, m_); enc = m_.encode(x_, attn, Wn); g = torch.tensor([e[2] for e in b], device=dev); h = hidden(m_, enc, dmask(attn), dec_in(g), Wn); pars = PARS(g); cd = It[g]
        for t in range(4): lp = step_logp(m_, h[:, t], t, TT[t][pars[t]], None, Wn); gl = lp.gather(1, cd[:, t:t + 1]); LP[i:i + len(b), t] = gl[:, 0].cpu().numpy(); RK[i:i + len(b), t] = (lp > gl).sum(1).cpu().numpy()
    return LP, RK
@torch.no_grad()
def tiger_beam(m_, ex, HSf, bs=64):   # 빔 20: 이력 제외 순위(-1 = 빔 밖), 단계별 정답 접두사 유지
    Wn = m_.emb_matrix(); RK = -np.ones(len(ex), np.int32); SV = np.zeros((len(ex), 4), bool)
    for i in range(0, len(ex), bs):
        b = ex[i:i + bs]; x_, attn = enc_of(b, m_); enc = m_.encode(x_, attn, Wn); g = torch.tensor([e[2] for e in b], device=dev); itm, sc, gc, val, sv, _ = beam9(m_, enc, dmask(attn), len(b), BEAM, None, Wn, gold=g); SV[i:i + len(b)] = sv.cpu().numpy()
        for r, (e, l_) in enumerate(zip(b, lists9(itm, sc, val, [HSf(e) for e in b]))): ids = [a_ for a_, _ in l_]; RK[i + r] = ids.index(e[2]) if e[2] in ids else -1
    return RK, SV
@torch.no_grad()
def tiger_exact(m_, ex, HSf, chunk=6000):   # 전 상품의 정확한 log P(트리 전수). 반환: 이력 제외 정확 순위, 정답 log P, 유효 상품 확률 합
    Wn = m_.emb_matrix(); RK = np.zeros(len(ex), np.int32); LPB = np.zeros(len(ex), np.float32); MASS = np.zeros(len(ex), np.float32); dec = torch.cat([torch.full((n3, 1), C.PAD, dtype=torch.long, device=dev), U3 + OFFS[:, :3]], 1); a3 = torch.arange(n3, device=dev); par = [torch.zeros(n3, dtype=torch.long, device=dev), U3[:, 0], PAR3, a3]
    for q, e in enumerate(ex):
        x_, attn = enc_of([e], m_); enc = m_.encode(x_, attn, Wn); attn = dmask(attn); path = torch.zeros(n3, device=dev); L4 = []
        for i in range(0, n3, chunk):
            sl = slice(i, min(n3, i + chunk)); c = sl.stop - sl.start; h = hidden(m_, enc.expand(c, -1, -1), attn.expand(c, -1), dec[sl], Wn)
            for t in range(3): path[sl] += step_logp(m_, h[:, t], t, TT[t][par[t][sl]], None, Wn).gather(1, U3[sl, t:t + 1])[:, 0]
            L4.append(step_logp(m_, h[:, 3], 3, TT[3][par[3][sl]], None, Wn))
        ilp = path[P3] + torch.cat(L4)[P3, It[:, 3]]; MASS[q] = float(ilp.exp().sum()); LPB[q] = float(ilp[e[2]]); ilp[list(HSf(e))] = NI; RK[q] = int((ilp > ilp[e[2]]).sum()) if e[2] not in HSf(e) else N
    return RK, LPB, MASS
@torch.no_grad()
def sas_eval(s_, ex, HSf, bs=512):   # SASRec: 정답 log P, 이력 제외 순위, SID 트리로 주변화한 단계별 조건부 log 확률·자식 안 순위
    n = len(ex); LPB = np.zeros(n, np.float32); RK = np.zeros(n, np.int32); LP = np.zeros((n, 4), np.float32); SR = np.zeros((n, 4), np.int32); X = sas_x(ex)
    for i in range(0, n, bs):
        b = ex[i:i + bs]; lp = torch.log_softmax(s_.logits(s_.feats(X[i:i + bs])[:, -1]).float(), -1); g = torch.tensor([e[2] for e in b], device=dev); pr = lp.exp(); Bn = len(b)
        M = [torch.zeros(Bn, CB, device=dev).index_add_(1, P1, pr), torch.zeros(Bn, n2, device=dev).index_add_(1, P2, pr), torch.zeros(Bn, n3, device=dev).index_add_(1, P3, pr), pr]; gid = [P1[g], P2[g], P3[g], g]; pars = PARS(g); prev = torch.ones(Bn, device=dev)
        for t in range(4):
            cur = M[t].gather(1, gid[t][:, None])[:, 0]; LP[i:i + Bn, t] = (cur.clamp(min=1e-30).log() - prev.clamp(min=1e-30).log()).cpu().numpy(); prev = cur
            ch = TT[t][pars[t]]; v = (M[t].gather(1, ch.clamp(min=0)) if t > 0 else M[0]).masked_fill(ch < 0, -1.0); SR[i:i + Bn, t] = (v > cur[:, None]).sum(1).cpu().numpy()
        LPB[i:i + Bn] = lp.gather(1, g[:, None])[:, 0].cpu().numpy(); mk_ = lp.clone()
        hs_ = [list(HSf(e)) for e in b]; mk_[torch.tensor([r for r, h_ in enumerate(hs_) for _ in h_], device=dev, dtype=torch.long), torch.tensor([i for h_ in hs_ for i in h_], device=dev, dtype=torch.long)] = NI   # 한 번의 색인 대입(GPU 혼잡 시 행별 대입이 매우 느림)
        gm = mk_.gather(1, g[:, None]); rk = (mk_ > gm).sum(1); rk[gm[:, 0] == NI] = N; RK[i:i + Bn] = rk.cpu().numpy()
    return LPB, RK, LP, SR

# ds.py와 같은 SASRec 변형 로더(공용)
def load_sas2(inrep, outrep, K_):   # q11/sas2x2.py 모형(입력·출력 표현 2×2). 원본 sas_var.py의 SASRec 클래스 + sas2_cls.py
    src = open("/data2/home/hklee/ETC/prefix_bridge/sasprop/sas_var.py").read(); cls = src[src.index("class PFF(nn.Module):"):src.index("inter, codes, _ = C.load()")]; ns = {"nn": nn, "torch": torch, "F": F, "K": K_, "UNTIED": 0, "np": np}; exec(cls, ns); exec(open(f"{Q11}/sas2_cls.py").read(), ns)
    CODE = torch.tensor([list(codes[i]) for i in range(N)]) + torch.arange(4)[None] * 256; s_ = ns["SAS2"](N, 128, 2, 2, 0.2, 20, CODE, inrep, outrep).to(dev); s_.load_state_dict(torch.load(f"{Q11}/out/sas2_{DSN}_{inrep}_{outrep}_K{K_}_g{SEED}{E('EPTAG', '')}.pt", map_location=dev)["m"]); s_.eval(); return s_
def load_sassid(rep, K_):   # sasprop/sas_sid.py의 SASRec(SID 조합 상품 표현) 클래스를 원본 소스에서 그대로 가져와 q11/out/sassid_*.pt를 읽는다
    src = open("/data2/home/hklee/ETC/prefix_bridge/sasprop/sas_sid.py").read(); cls = src[src.index("class PFF(nn.Module):"):src.index("inter, codes, _ = C.load()")]; ns = {"nn": nn, "torch": torch, "F": F, "REP": rep, "K": K_, "UNTIED": 0, "LVL": 0, "np": np}; exec(cls, ns)
    CODE = torch.tensor([list(codes[i]) for i in range(N)]) + torch.arange(4)[None] * 256; s_ = ns["SASRec"](N, 128, 2, 2, 0.2, 20, CODE).to(dev); s_.load_state_dict(torch.load(f"{Q11}/out/sassid_{DSN}_{rep}_K{K_}_g{SEED}{E('EPTAG', '')}.pt", map_location=dev)["m"]); s_.eval(); return s_
def load_any(tag, K_, nl=2): return load_sassid(tag[4:], int(K_)) if tag.startswith('sid-') else load_sas2(tag.split('-')[1], tag.split('-')[2], int(K_)) if tag.startswith('s2-') else load_sas(tag, int(K_), int(nl))
