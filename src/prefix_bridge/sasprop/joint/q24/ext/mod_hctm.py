"""TIGER+HCTM(재구현) — q24 외부 기준선 모듈 훅(arch = X_hctm). 명세·근거·편차는 q24/ext/hctm/SPEC.md.
원문: Hierarchical Conditional Transition Memory, arXiv 2612.03251(2026-12-02), 5.2~5.5절 식 (3)~(6), 6.3절, 부록 D.1~D.3. 공개 코드 없음(원문만 보고 구현).
표준 TIGER(fw/common.make_model, 같은 시드·같은 초기값)에 메모리 경로 두 개를 잔차로 더한다.
  (가) Item-Internal Token Memory(encoder): 상품 안 자리 j ∈ {2, 3, 4}에서 주소 (s_{j−1}, s_j) → 해시 → 학습 표 V_tok ∈ R^{4096×d}의 한 행 m_tok.
       해시(D.1): z = 코드 + 256·수준(= token − OFF), h0 = 17, h1 = (1000003·h0 + z_j + 97) mod 4096, h2 = (1000003·h1 + z_{j−1} + 194) mod 4096, 행 = h2.
       상품의 첫 자리(j = 1)와 채움 자리에는 더하지 않는다("같은 상품에 속한 인접 token 쌍만 유효").
  (나) Prefix-Conditioned Transition Memory(decoder): 주소 = 이력의 가장 최근 상품의 앞 두 코드 (c1, c2). 학습 구간(s[:-2]) 전이 횟수로 만든 색인에서
       후속 상품 접두사 (ĉ1, ĉ2)를 빈도순 최대 K = 8개 읽고, slot별 학습 점수(초기값 = log 학습 후속 확률)의 유효 slot softmax π로
       Δ_ℓ = Σ_j π_j · E_ℓ[ĉ_ℓ^(j)] (ℓ = 1, 2; E_1·E_2는 수준별 별도 학습 embedding 표 256×d)를 만든다. 후보 집합은 색인 구축 뒤 고정.
       Δ_1은 decoder 자리 0(c1을 예측하는 상태), Δ_2는 자리 1(c2를 예측하는 상태)에 더한다. 자리 2·3에는 더하지 않는다.
  (다) gate(식 (5)): g = σ(W_r h + b_r), m̃ = g ⊙ m. h = 더하는 자리의 현재 hidden(해당 block 출력). W_r ∈ R^{d×d}, 가지(tok / trans)마다 하나.
  (라) 주입(식 (6), 6.3절): 각 stack의 block 0과 block 3 출력 뒤(마지막은 final layer norm 앞)에 h ← h + m̃. 두 주입 자리는 같은 메모리 벡터와 같은 gate 매개변수를 쓴다.
계산 경로: HF T5Stack은 손대지 않고 block 0·3에 forward hook을 건다(표준 경로 그대로 → 메모리 0이면 표준 TIGER와 비트 단위로 같다).
encode는 [encoder 출력(L 자리); Δ_1; Δ_2]를 이어 붙여 돌려준다(L + 2 자리). dec_hidden이 앞 L 자리만 cross-attention memory로 쓰고 뒤 2 자리를 전이 메모리로 읽는다.
  → 빔 탐색(beam9, xfer.beam_search)이 enc를 행 단위로 복제해도 사례별 전이 메모리가 따라간다. 평가기가 넘기는 mask(길이 L)는 그대로다.
점검용 속성 hctm.mode: "on"(기본) | "mem0"(두 메모리 벡터를 0으로; 양성 대조) | "gate0"(gate 출력을 0으로) | "tok"(가만) | "trans"(나만). state_dict에 들어가지 않는다."""
import hashlib, types
from collections import Counter
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

B_TOK = 4096        # D.1: hashed bigram table 4,096 rows
H0, MULT, ADD = 17, 1000003, 97   # D.1 해시 상수
K_SUCC = 8          # D.1: 주소당 후속 접두사 최대 8개
LAYERS = (0, 3)     # 6.3절: "after Layers 0 and 3 of each respective stack"
SIDLEN = 4
GEN_OFFSET = 31     # HCTM 초기화 생성기 시드 = seed · 7919 + 31(골격 난수 흐름과 분리)


def bigram_slot(z_cur, z_prev):
    """D.1 해시. 자리 t에서 끝나는 bigram: r = 0에 z_t, r = 1에 z_{t−1}. 정수 tensor(int64) 또는 파이썬 int."""
    h = (MULT * H0 + z_cur + ADD * 1) % B_TOK
    return (MULT * h + z_prev + ADD * 2) % B_TOK


def build_index(inter, codes, K=K_SUCC):
    """전이 색인. 학습 구간 s[:-2]의 인접 상품 쌍만 센다(검증 s[-2]·시험 s[-1]이 들어간 쌍은 쓰지 않는다).
    반환 dict: keys [nk] (c1·256 + c2, 오름차순), cand [nk, K, 2], valid [nk, K], logp [nk, K](log 학습 후속 확률 = 횟수 / 그 주소의 전체 전이 수), n_pairs."""
    cnt = Counter(); n_pairs = 0; expect = 0
    for u, s in inter.items():
        p = s[:-2]; expect += max(len(s) - 3, 0)                               # 누수 assert용: 사용자당 학습 전이 수 = len(s) − 3
        for a, b in zip(p[:-1], p[1:]):
            ca, cb = codes[a], codes[b]; cnt[(ca[0] * 256 + ca[1], cb[0] * 256 + cb[1])] += 1; n_pairs += 1
    assert n_pairs == expect == sum(cnt.values()), ("학습 전이 수 불일치(s[:-2] 밖 상호작용 사용 의심)", n_pairs, expect)
    by = {}
    for (a, b), c in cnt.items(): by.setdefault(a, []).append((b, c))
    keys = sorted(by); nk = len(keys)
    cand = np.zeros((nk, K, 2), np.int64); valid = np.zeros((nk, K), bool); logp = np.zeros((nk, K), np.float32)
    for r, a in enumerate(keys):
        tot = sum(c for _, c in by[a]); top = sorted(by[a], key=lambda t: (-t[1], t[0]))[:K]   # 빈도 내림차순, 동률은 접두사 사전순(H.1의 동률 규칙)
        for j, (b, c) in enumerate(top): cand[r, j] = (b // 256, b % 256); valid[r, j] = True; logp[r, j] = np.log(c / tot)
    return {"keys": np.array(keys, np.int64), "cand": cand, "valid": valid, "logp": logp, "n_pairs": n_pairs}


def index_sha(ix): return hashlib.sha256(b"".join(np.ascontiguousarray(ix[k]).tobytes() for k in ("keys", "cand", "valid", "logp"))).hexdigest()


class HCTM(nn.Module):
    def __init__(self, d, ix, off, gen):
        super().__init__()
        self.d, self.off = d, off
        self.v_tok = nn.Embedding(B_TOK, d)                                     # (가) V_tok
        self.e1 = nn.Embedding(256, d); self.e2 = nn.Embedding(256, d)          # (나) 수준별 후보 코드 embedding(출력층 행과 별개)
        self.g_tok = nn.Linear(d, d); self.g_trans = nn.Linear(d, d)            # (다) 가지별 gate
        nk, K = ix["valid"].shape; nv = int(ix["valid"].sum())
        self.slot = nn.Parameter(torch.empty(nv))                               # 유효 slot마다 학습 점수 하나(무효 slot은 매개변수를 두지 않는다)
        sidx = np.zeros((nk + 1, K), np.int64); sidx[1:][ix["valid"]] = np.arange(nv)   # 행 0 = 색인에 없는 주소(유효 slot 없음 → Δ = 0)
        k2r = np.zeros(65536, np.int64); k2r[ix["keys"]] = np.arange(1, nk + 1)
        self.register_buffer("k2r", torch.tensor(k2r)); self.register_buffer("sidx", torch.tensor(sidx))
        self.register_buffer("valid", torch.tensor(np.concatenate([np.zeros((1, K), bool), ix["valid"]])))
        self.register_buffer("cand", torch.tensor(np.concatenate([np.zeros((1, K, 2), np.int64), ix["cand"]])))
        with torch.no_grad():                                                   # 원문에 초기화 언급 없음 → PyTorch 기본 초기화와 같은 분포(nn.Embedding N(0, 1), nn.Linear U(±1/√d))를 별도 생성기로
            for e in (self.v_tok, self.e1, self.e2): e.weight.copy_(torch.randn(e.weight.shape, generator=gen))
            for l in (self.g_tok, self.g_trans):
                b = d ** -0.5; l.weight.copy_((torch.rand(l.weight.shape, generator=gen) * 2 - 1) * b); l.bias.copy_((torch.rand(l.bias.shape, generator=gen) * 2 - 1) * b)
            self.slot.copy_(torch.tensor(ix["logp"][ix["valid"]]))              # D.1: "initialized to the log of its training successor probability"
        self.mode = "on"; self._tok = None; self._dl = None; self.nchk = 0; self.keep = False; self.last = {}

    def tok_slots(self, x, attn):
        """bigram 행 번호 [B, L]과 유효 자리 mask [B, L](상품 안 둘째~넷째 자리이면서 채움이 아닌 자리)."""
        Bn, L = x.shape; z = x - self.off; zp = torch.cat([z[:, :1], z[:, :-1]], 1)
        ok = (torch.arange(L, device=x.device)[None] % SIDLEN != 0) & attn.bool()
        return torch.where(ok, bigram_slot(z, zp), torch.zeros_like(z)), ok

    def tok_mem(self, x, attn):                                                 # (가) m_tok [B, L, d]
        sl, ok = self.tok_slots(x, attn); return self.v_tok(sl) * ok[:, :, None].to(self.v_tok.weight.dtype)

    def src_key(self, x, attn):                                                 # 가장 최근 이력 상품의 (c1, c2) → 주소 번호
        n = attn.sum(1); ar = torch.arange(x.shape[0], device=x.device)
        c1 = x[ar, n - 4] - self.off; c2 = x[ar, n - 3] - self.off - 256
        if not self.training or self.nchk < 20:                                 # 학습 중에는 처음 20회만 검사(매 step GPU 동기화 방지)
            self.nchk += 1; assert bool(((n >= 4) & (n % 4 == 0)).all()) and bool(((c1 >= 0) & (c1 < 256) & (c2 >= 0) & (c2 < 256)).all()), "이력이 상품당 4 token·오른쪽 채움 형식이 아님"
        return c1 * 256 + c2

    def mix(self, key):                                                         # 식 (4)의 π [B, K]와 후보 [B, K, 2]
        row = self.k2r[key]; v = self.valid[row]; s = self.slot[self.sidx[row]].float()
        s = torch.where(v, s, torch.full_like(s, float("-inf"))); s = torch.where(v.any(1, keepdim=True), s, torch.zeros_like(s))
        return torch.softmax(s, -1) * v, self.cand[row]

    def trans_mem(self, x, attn):                                               # (나) Δ [B, 2, d]
        pi, cd = self.mix(self.src_key(x, attn)); pi = pi.to(self.e1.weight.dtype)
        if self.keep: self.last["pi"] = pi.detach(); self.last["cand"] = cd
        return torch.stack([(pi[:, :, None] * self.e1(cd[:, :, 0])).sum(1), (pi[:, :, None] * self.e2(cd[:, :, 1])).sum(1)], 1)

    def gate(self, lin, h):
        g = torch.sigmoid(lin(h))
        return torch.zeros_like(g) if self.mode == "gate0" else g

    def hook_enc(self, mod, inp, out):                                          # 식 (5)·(6): encoder block 출력 h ← h + σ(W_tok h + b_tok) ⊙ m_tok
        if self._tok is None: return None
        assert isinstance(out, tuple); h = out[0]; g = self.gate(self.g_tok, h)
        if self.keep: self.last.setdefault("g_tok", []).append(g.detach())
        return (h + g * self._tok.to(h.dtype),) + tuple(out[1:])

    def hook_dec(self, mod, inp, out):                                          # decoder block 출력의 자리 0·1에 Δ_1·Δ_2
        if self._dl is None: return None
        assert isinstance(out, tuple); h = out[0]; n = min(h.shape[1], 2); g = self.gate(self.g_trans, h[:, :n])
        if self.keep: self.last.setdefault("g_trans", []).append(g.detach())
        return (torch.cat([h[:, :n] + g * self._dl[:, :n].to(h.dtype), h[:, n:]], 1),) + tuple(out[1:])


def build(seed, dev, C, inter=None, codes=None):
    """lib20 외부 모듈 훅(arch X_hctm). inter·codes는 점검 전용 인자(None이면 C.load(): tune7 경유 시 동률 셔플 꺼짐·지정 인덱스)."""
    m = C.make_model(seed, dev)                                                 # 표준 TIGER와 같은 생성·초기화(같은 시드면 base state_dict 동일)
    assert not m.t2 and m.t1 is None and not m.pool and C.CB == 256 and len(m.base.encoder.block) == 4 and len(m.base.decoder.block) == 4
    if inter is None: inter, codes, _ = C.load()
    ix = build_index(inter, codes)
    assert ix["n_pairs"] == len(C.train_pairs(inter)), "색인 전이 수 ≠ fw/common.train_pairs(s[:-2]) 수"   # 누수 assert(공통 모듈의 학습 전이 정의와 대조)
    m.hctm = HCTM(m.d, ix, C.OFF, torch.Generator().manual_seed(seed * 7919 + GEN_OFFSET)).to(dev); m.hctm_index_sha = index_sha(ix); m.hctm_n_pairs = ix["n_pairs"]
    H = m.hctm
    for i in LAYERS: m.base.encoder.block[i].register_forward_hook(H.hook_enc); m.base.decoder.block[i].register_forward_hook(H.hook_dec)

    def encode(self, x, attn, W=None):
        W = self.emb_matrix() if W is None else W; H = self.hctm; assert x.shape[1] % SIDLEN == 0, x.shape
        mt = H.tok_mem(x, attn); dl = H.trans_mem(x, attn)
        if H.mode in ("mem0", "trans"): mt = torch.zeros_like(mt)
        if H.mode in ("mem0", "tok"): dl = torch.zeros_like(dl)
        H._tok = mt
        try: out = self.base.encoder(inputs_embeds=F.embedding(x, W), attention_mask=attn).last_hidden_state
        finally: H._tok = None
        return torch.cat([out, dl.to(out.dtype)], 1)                            # [B, L + 2, d]: 뒤 2 자리 = Δ_1, Δ_2(gate 전)

    def dec_hidden(self, enc, attn, dec_ids, W=None):
        W = self.emb_matrix() if W is None else W; H = self.hctm; L = attn.shape[1]; assert enc.shape[1] == L + 2, (enc.shape, attn.shape)
        H._dl = enc[:, L:]
        try: return self.base.decoder(inputs_embeds=F.embedding(dec_ids, W), encoder_hidden_states=enc[:, :L], encoder_attention_mask=attn).last_hidden_state
        finally: H._dl = None

    def decode_logits(self, enc, attn, dec_ids, W=None):                        # Xfer.decode_logits와 같은 계산(t2 없음)
        W = self.emb_matrix() if W is None else W; return F.linear(self.dec_hidden(enc, attn, dec_ids, W) * (self.d ** -0.5), W)

    for f in (encode, dec_hidden, decode_logits): setattr(m, f.__name__, types.MethodType(f, m))
    return m
