# q8 공통 정의 — joint8.py·eval8.py가 joint.py 머리 부분(데이터·트라이·Extra·hidden·gen_logits·nd) 뒤에 exec 한다.
# 상품 표현 Rep(RMODE): pfx(제안: 접두사별 MLP의 가산 분해) | sum(대조 B: 공유 SID 임베딩의 단순 합) | cat(대조 C: SID 전체를 MLP 하나로) | id(대조 A: 독립 상품 ID 임베딩)
# 질의 Query8(QMODE): h1(기존: 디코더 첫 상태) | prev(직전 상품 표현) | pool(주의 풀링) | sa(상품 단위 자기주의 NL층). 출력부는 모든 방식이 같다: q = LN(W_q · 입력).
from collections import Counter
ES = float(E("ESCALE", 0.0884)); LH = 20; RMODE = E("RMODE", "pfx"); QMODE = E("QMODE", "sa"); NL = int(E("NL", 1)); NHEAD = int(E("NHEAD", 2)); QDROP = float(E("QDROP", 0.2))
DECOMP = RMODE in ("pfx", "sum", "code", "dec"); need_h = QMODE == "h1"; DTAB = int(E("DTAB", 0))   # dec: 상품 표현 고정 + 접두사 표현 분리 학습(개정 5)
PAR3 = torch.tensor(np.array([k[0] for k in sorted(k3, key=k3.get)]), device=dev)
cnt = Counter()
for u_, s_ in inter.items():
    p_ = s_[:-2]
    for k_ in range(len(p_) - 1): cnt[(p_[k_], p_[k_ + 1])] += 1
NOBS = np.array([cnt[(e[3][-1], e[2])] for e in vj]); GID = [P1, P2, P3, torch.arange(N, device=dev)]; NI = float("-inf"); DIAG = {"maxdiff": 0.0}
def hist_of(ex): return torch.tensor([[0] * (LH - len(e[3][-LH:])) + [i + 1 for i in e[3][-LH:]] for e in ex], device=dev)   # 왼쪽 채움, 0 = 빈 자리, 상품 번호 +1. e[3]은 정답 이전 이력만 담는다


class Rep(Extra):
    def __init__(s, d, mode):
        super().__init__(d); s.mode = mode   # Extra: wq(미사용), pa·pb(접두사 MLP 4개). pfx에서는 기존 체크포인트와 키가 같다
        if mode == "id": s.emb = nn.Embedding(N, d); nn.init.normal_(s.emb.weight, std=d ** -0.5)
        if mode == "cat": s.ca = nn.Linear(4 * d, 4 * d); s.cb = nn.Linear(4 * d, d)
        if mode == "code": s.ga = nn.ModuleList([nn.Linear(d, 4 * d) for _ in range(4)]); s.gb = nn.ModuleList([nn.Linear(4 * d, d) for _ in range(4)])   # 대조 B′: 코드별 MLP의 합(접두사 조건 없음)
        if mode == "dec":   # 새 누적 접두사 표현 G_1..G_3: 새 접두사 MLP 3개(DTAB=0) 또는 접두사별 자유 벡터(DTAB=1). pa·pb(기존 MLP)는 z* 계산용으로 고정
            s.ga2 = nn.ModuleList([nn.Linear(t * d, 4 * d) for t in (1, 2, 3)]); s.gb2 = nn.ModuleList([nn.Linear(4 * d, d) for _ in range(3)])
            if DTAB: s.tab = nn.ParameterList([nn.Parameter(torch.zeros(k_, d)) for k_ in (CB, n2, n3)])
        if mode == "sum": s.alpha = nn.Parameter(torch.ones(())); s.register_buffer("ainit", torch.zeros((), dtype=torch.bool))   # 대조 B: 배율 스칼라 하나(첫 호출 때 z 노름 평균이 1이 되게 초기화)
    def cum(s, W):   # W = 배율을 곱한 공유 임베딩 행렬. 반환 (단계별 표 [F1(CB), F2(n2), F3(n3), F4(N)] 또는 None, 상품 표현 Z[N, d])
        if s.mode == "id": return None, s.emb.weight
        if s.mode == "dec":
            Zs = s.items(W); G1, G2, G3 = s.cumdec(W); return [G1, G2 - G1[U2[:, 0]], G3 - G2[PAR3], Zs - G3[P3]], Zs
        Ev = s.lev(W)
        if s.mode == "cat": return None, s.cb(F.relu(s.ca(torch.cat([Ev[l][It[:, l]] for l in range(4)], -1))))
        if s.mode == "pfx": FF = list(s.tables(W))
        else:
            if s.mode == "code": Ev = [s.gb[t](F.relu(s.ga[t](Ev[t]))) for t in range(4)]
            FF = [Ev[0], Ev[1][U2[:, 1]], Ev[2][U3[:, 2]], Ev[3][It[:, 3]]]
        G2 = FF[0][U2[:, 0]] + FF[1]; G3 = G2[PAR3] + FF[2]; Z = G3[P3] + FF[3]
        if s.mode == "sum":
            if not bool(s.ainit):
                with torch.no_grad(): s.alpha.fill_(1.0 / float(Z.norm(dim=-1).mean())); s.ainit.fill_(True)
            FF = [f * s.alpha for f in FF]; Z = Z * s.alpha
        return FF, Z
    def cumdec(s, W):   # 누적 접두사 표현 [G1(CB), G2(n2), G3(n3)]
        if DTAB: return list(s.tab)
        Ev = s.lev(W); g = lambda t, e: s.gb2[t](F.relu(s.ga2[t](e))); G1 = g(0, Ev[0]); G2 = G1[U2[:, 0]] + g(1, torch.cat([Ev[0][U2[:, 0]], Ev[1][U2[:, 1]]], -1))
        return [G1, G2, G2[PAR3] + g(2, torch.cat([Ev[0][U3[:, 0]], Ev[1][U3[:, 1]], Ev[2][U3[:, 2]]], -1))]
    def used(s):
        if s.mode == "dec": return list(s.tab.parameters()) if DTAB else list(s.ga2.parameters()) + list(s.gb2.parameters())
        if s.mode == "pfx": return list(s.pa.parameters()) + list(s.pb.parameters())
        if s.mode == "sum": return [s.alpha]
        if s.mode == "code": return list(s.ga.parameters()) + list(s.gb.parameters())
        if s.mode == "cat": return list(s.ca.parameters()) + list(s.cb.parameters())
        return list(s.emb.parameters())
def cumG(FF):   # 단계별 표 → 수준 1~3의 누적 표현 [G1(CB), G2(n2), G3(n3)] (접두사 수준 보조 손실용)
    G2 = FF[0][U2[:, 0]] + FF[1]; return [FF[0], G2, G2[PAR3] + FF[2]]


class Query8(nn.Module):
    def __init__(s, d, mode, nl=1, nh=2, p=0.2):
        super().__init__(); s.mode = mode; s.d = d; s.nl = nl; s.nh = nh; s.wq = nn.Linear(d, d, bias=False); s.ln = nn.LayerNorm(d, eps=1e-8); s.drop = nn.Dropout(p)
        if mode in ("pool", "sa"): s.lin = nn.LayerNorm(d, eps=1e-8); s.pos = nn.Embedding(LH, d)
        if mode == "pool": s.w = nn.Parameter(torch.zeros(d))
        if mode == "sa":
            s.aln = nn.ModuleList([nn.LayerNorm(d, eps=1e-8) for _ in range(nl)]); s.att = nn.ModuleList([nn.MultiheadAttention(d, nh, dropout=p, batch_first=True) for _ in range(nl)])
            s.fln = nn.ModuleList([nn.LayerNorm(d, eps=1e-8) for _ in range(nl)]); s.f1 = nn.ModuleList([nn.Linear(d, d) for _ in range(nl)]); s.f2 = nn.ModuleList([nn.Linear(d, d) for _ in range(nl)])
            s.register_buffer("cm", torch.triu(torch.ones(LH, LH, dtype=torch.bool), 1)); s.register_buffer("eye", torch.eye(LH, dtype=torch.bool))
    def forward(s, h1, hist, Z):   # hist [B, LH] (0 = 빈 자리), Z [N, d]
        if s.mode == "h1": return s.ln(s.wq(h1))
        tab = torch.cat([torch.zeros(1, s.d, device=Z.device, dtype=Z.dtype), Z])
        if s.mode == "prev": return s.ln(s.wq(s.drop(tab[hist[:, -1]])))
        keep = hist != 0; x = s.drop(s.lin(tab[hist]) + s.pos(torch.arange(LH, device=hist.device))[None]) * keep[..., None]
        if s.mode == "pool":
            a = ((x @ s.w) * s.d ** -0.5).masked_fill(~keep, NI); u = (torch.softmax(a, 1)[..., None] * x).sum(1)
        else:
            # 차단 = 미래 위치(인과) 또는 빈 자리 키. 빈 자리 질의 행은 전부 차단되면 NaN이 되므로 자기 자신만 열어 두고 출력은 0으로 지운다
            blk = (s.cm[None] | ~keep[:, None, :]) & ~(s.eye[None] & ~keep[:, :, None]); blk = blk.repeat_interleave(s.nh, 0)
            for i in range(s.nl):
                q_ = s.aln[i](x); o, _ = s.att[i](q_, x, x, attn_mask=blk, need_weights=False); x = q_ + o; y = s.fln[i](x); x = (s.drop(s.f2[i](F.relu(s.drop(s.f1[i](y))))) + y) * keep[..., None]
            u = x[:, -1]   # 왼쪽 채움이므로 마지막 자리가 항상 마지막 유효 상품
        return s.ln(s.wq(u))


@torch.no_grad()
def h1_of(ex):
    out = []; Wn = m.emb_matrix()
    for i in range(0, len(ex), 512):
        b = ex[i:i + 512]; x_, lens_ = C.T.pad_inputs(b, dev); attn = (torch.arange(x_.shape[1], device=dev)[None, :] < lens_[:, None]).long(); enc = m.encode(x_, attn, Wn)
        out.append(hidden(m, enc, attn, torch.full((len(b), 1), C.PAD, dtype=torch.long, device=dev), Wn)[:, 0])
    return torch.cat(out)

@torch.no_grad()
def state_eval(ex):   # 현재 모형(eval 모드)의 질의 q, 단계별 표, 상품 표현
    m.eval(); X.eval(); Q.eval(); FF, Z = X.cum(m.emb_matrix().detach() * ES); h1 = h1_of(ex) if need_h else None; hv = hist_of(ex)
    zq = torch.cat([Q(h1[i:i + 2048] if need_h else None, hv[i:i + 2048], Z) for i in range(0, len(ex), 2048)]); return zq, FF, Z

@torch.no_grad()
def item_rank(zq, Z, ex):   # 상품 점수 S(i|H) = q·z_i 로 전 상품 직접 순위(이력 제외). 진단 전용
    RK = np.zeros(len(ex), np.int64)
    for i in range(0, len(ex), 1024):
        b = ex[i:i + 1024]; S = zq[i:i + 1024].float() @ Z.float().T
        for r, e in enumerate(b): S[r, list(set(inter[e[0]][:-2]))] = NI
        g = torch.tensor([e[2] for e in b], device=dev); RK[i:i + len(b)] = (S > S.gather(1, g[:, None])).sum(1).cpu().numpy()
    return RK

@torch.no_grad()
def beam8(ex, zq_all, FF, Z, lams, do_add=True, do_rr=True, do_p=False, bs=48):
    """트라이 제약 빔 20. G: 생성기 단독(log P_gen). add_λ: 단계 점수 log p_gen(c|·) + λ·q·f_t(c_<t, c) 누적 = log P_gen(i|H) + λ·S(i|H) (분해 가능한 표현만).
    rr_λ: 생성기 단독 빔의 최종 20개를 log P_gen + λ·S로 재정렬(생성 완료 후 재정렬). P: 접두사 점수 단독 빔(λ·s_t만).
    반환 RK[이름] = 이력 제외 순위(-1 = 빔 밖), SV[이름] = 단계별 정답 접두사 생존."""
    n = len(ex); Wn = m.emb_matrix(); dec = FF is not None
    runs = [("G", True, 0.0)] + ([(f"add_{l:g}", True, l) for l in lams] if do_add and dec else []) + ([("P", False, 1.0)] if do_p and dec else [])
    RK = {k: -np.ones(n, np.int32) for k in [r[0] for r in runs] + ([f"rr_{l:g}" for l in lams] if do_rr else [])}; SV = {r[0]: np.zeros((n, 4), bool) for r in runs}; MX = 0.0
    for i in range(0, n, bs):
        b = ex[i:i + bs]; Bn = len(b); x_, lens_ = C.T.pad_inputs(b, dev); attn = (torch.arange(x_.shape[1], device=dev)[None, :] < lens_[:, None]).long(); enc = m.encode(x_, attn, Wn)
        encr = enc.repeat_interleave(BEAM, 0); attn_r = attn.repeat_interleave(BEAM, 0); nr = Bn * BEAM; qi = torch.arange(Bn, device=dev).repeat_interleave(BEAM)
        zq = zq_all[i:i + Bn].float(); LM = [zq @ f.float().T for f in FF] if dec else None; g = torch.tensor([e[2] for e in b], device=dev); HS = [set(inter[e[0]][:-2]) for e in b]
        for nm, ug, lam in runs:
            scores = torch.full((Bn, BEAM), NI, device=dev); scores[:, 0] = 0.0; seq = torch.full((nr, 1), C.PAD, dtype=torch.long, device=dev); par = torch.zeros(nr, dtype=torch.long, device=dev); gcum = torch.zeros(nr, device=dev)
            for t in range(4):
                lo, hi = OFF + CB * t, OFF + CB * (t + 1); child = TT[t][par]; ok = child >= 0
                lp = torch.log_softmax(gen_logits(m, hidden(m, encr, attn_r, seq, Wn)[:, -1], Wn).float(), -1)[:, lo:hi] if ug else torch.zeros(nr, CB, device=dev)
                st = lp + lam * LM[t][qi[:, None], child.clamp(min=0)] if lam else lp
                st = torch.where(ok, st, torch.full_like(st, NI))
                top, ix = (scores.view(nr, 1) + st).view(Bn, BEAM * CB).topk(BEAM, 1); bm, ck = ix // CB, ix % CB; srow = ((torch.arange(Bn, device=dev) * BEAM)[:, None] + bm).view(-1); gcum = gcum[srow] + lp[srow, ck.view(-1)]
                seq = torch.cat([seq[srow], ck.view(-1, 1) + OFF + CB * t], 1); scores = top; newpar = child[srow, ck.view(-1)]; par = newpar.clamp(min=0)
                SV[nm][i:i + Bn, t] = ((newpar.view(Bn, BEAM) == GID[t][g][:, None]) & torch.isfinite(top)).any(1).cpu().numpy()
            itm = newpar.view(Bn, BEAM); val = (itm >= 0) & torch.isfinite(scores); items = itm.cpu().numpy(); sc = scores.cpu().numpy(); valn = val.cpu().numpy()
            for r, e in enumerate(b):
                rx = [int(z) for z, v_ in zip(items[r], valn[r]) if v_ and z not in HS[r]]; RK[nm][i + r] = rx.index(e[2]) if e[2] in rx else -1
            if nm == "G" and do_rr:
                Sit = (zq[:, None, :] * Z.float()[itm.clamp(min=0)]).sum(-1)
                for l in lams:
                    s2 = torch.where(val, scores + l * Sit, torch.full_like(scores, NI)); od = s2.argsort(1, descending=True).cpu().numpy()
                    for r, e in enumerate(b):
                        rx = [int(items[r][j]) for j in od[r] if valn[r][j] and int(items[r][j]) not in HS[r]]; RK[f"rr_{l:g}"][i + r] = rx.index(e[2]) if e[2] in rx else -1
            if nm.startswith("add_"):   # 항등 확인: 빔 누적 점수 = 같은 경로의 log P_gen(i|H) + λ·S(i|H)
                df = (scores - (gcum.view(Bn, BEAM) + lam * (zq[:, None, :] * Z.float()[itm.clamp(min=0)]).sum(-1)))[val]
                if df.numel(): DIAG["maxdiff"] = max(DIAG["maxdiff"], float(df.abs().max()))
    return RK, SV
