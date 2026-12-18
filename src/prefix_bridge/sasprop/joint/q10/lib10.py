# q10 공통 정의(PREREG_q10). joint.py 머리 + q8/lib8.py + q9/lib9.py 뒤에 exec.
T10 = C.T; LAMS10 = [0.25, 0.5, 1.0, 1.5, 2.0]
def last_of(ex): return torch.tensor([e[3][-1] for e in ex], device=dev)
def code_emb10(Wt, items): return F.embedding(It[items] + (OFF + CB * torch.arange(4, device=dev))[None], Wt) * ES   # [n,4,d] 네 코드 임베딩
class ZA10(nn.Module):   # 직전 상품 표현: sum = A1(매개변수 없음), mlp = A2
    def __init__(s, d, kind):
        super().__init__(); s.kind = kind
        if kind == "mlp": s.a = nn.Linear(4 * d, 4 * d); s.b = nn.Linear(4 * d, d)
    def forward(s, Wt, items): e = code_emb10(Wt, items); return e.sum(1) if s.kind == "sum" else s.b(F.relu(s.a(e.flatten(1))))
class Res10(nn.Module):   # 단계별 W_t(0 초기화). 반환 [n,4,d]
    def __init__(s, d):
        super().__init__(); s.W = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(4)])
        for l_ in s.W: nn.init.zeros_(l_.weight)
    def forward(s, z): return torch.stack([l_(z) for l_ in s.W], 1)
HK10 = {"res": None, "hn": None}
def hook10(mod, args):   # 마지막 디코더 층 FFN 입력(= 교차 주의 출력)에 Residual 가산
    if HK10["res"] is None: return None
    h = args[0]; r = HK10["res"][:, :h.shape[1]].to(h.dtype); HK10["hn"] = (float(h.norm(dim=-1).mean()), float(r.norm(dim=-1).mean())); return (h + r,) + tuple(args[1:])
def attach10(m_): return m_.base.decoder.block[-1].layer[2].register_forward_pre_hook(hook10)
def lse_up10(S, idx, n):   # [B,m] → 묶음 idx별 logsumexp [B,n]
    ix = idx[None].expand_as(S); mx = torch.full((S.shape[0], n), NI, device=S.device, dtype=S.dtype).scatter_reduce(1, ix, S, "amax", include_self=True)
    return mx + torch.zeros((S.shape[0], n), device=S.device, dtype=S.dtype).scatter_add(1, ix, (S - mx[:, idx]).exp()).log()
def marg10(S):   # 상품 점수 [B,N] → 접두사 값 [V1(CB), V2(n2), V3(n3), V4 = S]
    V3 = lse_up10(S, P3, n3); V2 = lse_up10(V3, PAR3, n2); return [lse_up10(V2, U2[:, 0], CB), V2, V3, S]
def swap_sets10(n=3000, seed=0):   # 학습에서 1회만 본 전이: 원래 학습 이력(orig)과 앞 이력을 다른 사용자 것으로 바꾼 이력(new)
    rng = np.random.default_rng(seed); cand = [e for e in tr if cnt[(e[3][-1], e[2])] == 1 and len(e[3]) >= 2]; pick = [cand[i] for i in rng.choice(len(cand), min(n, len(cand)), replace=False)]; new = []
    for e in pick:
        A_, B_ = e[3][-1], e[2]
        while True:
            o = tr[int(rng.integers(len(tr)))]; h_ = [i for i in o[3] if i not in (A_, B_)][-19:]
            if o[0] != e[0] and len(h_) >= 1: break
        hist = h_ + [A_]; new.append((e[0], [t_ for i in hist for t_ in T10.item_tokens(codes[i])], B_, hist))
    return pick, new
def hs_of10(sp, e): return set(inter[e[0]][:-2]) if sp in ("vsel", "vj") else set(e[3])
class Path10(nn.Module):   # 2단계 관계 점수 경로. kind: B1(코드) / B2(접두사) / B3(상품 전체)
    def __init__(s, d, kind, za):
        super().__init__(); s.kind = kind; s.za = ZA10(d, za)
        if kind == "B1": s.W = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(4)])
        else: s.X = Rep(d, "pfx")
    def nparams(s): return sum(p_.numel() for p_ in s.za.parameters()) + (sum(p_.numel() for p_ in s.W.parameters()) if s.kind == "B1" else sum(p_.numel() for p_ in s.X.used()))
    def tabs(s, Wout):   # 질의와 무관한 후보 표
        if s.kind == "B1": return [Wout[OFF + CB * t:OFF + CB * (t + 1)] * ES for t in range(4)], None
        return s.X.cum(Wout * ES)
    def code_scores(s, z, TB, t, child):   # 교사 강제·빔 공용: 자식 노드 [n,CB]의 단계 점수(B1·B2)
        if s.kind == "B1": return s.W[t](z) @ TB[t].T
        return (z @ TB[t].T).gather(1, child.clamp(min=0))
    def item_scores(s, z, TB, Z):   # 상품 점수 [n,N]. B1(Item Loss 변형): 코드 점수의 합, B2·B3: z·z_B
        if s.kind == "B1": return sum((s.W[t](z) @ TB[t].T)[:, It[:, t]] for t in range(4))
        return z @ Z.T
