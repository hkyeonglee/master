"""q20 Dual-State 모형(lib20.py; PREREG_q20.md). 표준 TIGER(Xfer + T5)의 부품을 그대로 쓴다.
arch: B(item, layer-wise) | C(code, late) | D(item, late; 제안) | Dn(D에서 추천 상태 R의 직접 경로 제거)
통제 대조(개정 2): Bs(B에서 결합 MLP 대신 코드 embedding 4개의 합 × 0.5; 추가 매개변수 없음) | Ap(A의 encoder 입력에 코드별 MLP 128 → 1277 → 128; B와 매개변수 수 맞춤, 처리 단위는 코드)
관계 구분(개정 3): E(코드 단위 입력, encoder self-attention의 key·value projection을 상품 안 쌍 / 상품 사이 쌍으로 분리) | Ec(E와 같되 묶음 경계를 2 token 어긋나게; 채우지 않은 자리 안에서 돌려 묶어 묶음 크기·쌍 수를 E와 같게 유지)
q21 탐색 1(PREREG_q21.md): P(접두사 노드 표현: encoder·decoder 입력 token = 코드 누적합 / √k) | R4(Bs의 상품 벡터를 4자리에 반복; 길이 통제) | X(encoder 상대 위치 = 상품 간 거리 + 상품 내 자리 쌍 편향) | PX(P + X)
q21 탐색 3: R2(Bs의 상품 벡터를 2자리에 반복; 40 token) | Ao(표준 encoder 출력을 상품별 평균 → decoder 메모리 20자리; encoder self-attention은 코드 단위 그대로)
q21 탐색 3(계속): H5(표준 TIGER 그대로, encoder·cross-attention이 마지막 상품 5개 = 20 token만 보게 mask; 이력 길이를 줄인 것과 같다)
q23 Hierarchical Generative Recommendation(HGR): encoder = intra-item self-attention(T5 블록 2개, 상품마다 코드 4개, HP는 causal·HPb는 bidirectional) → z_i = h_{i,4} → inter-item self-attention(T5 블록 2개, 상품 거리 상대 위치), memory = 상품 단위 r(n) + 코드 단위 h(4n).
  decoder = 표준 masked self-attention 유지, 층마다 cross-attention을 계층형으로: a_i = softmax_i(q^I·k^I(r_i)), b_ij = 상품 안 softmax_j(q^C·k^C(h_ij)), o = Σ a_i v^I_i + Σ_i a_i Σ_j b_ij v^C_ij → 기존 W_O·residual·FFN.
  HE = encoder만 계층형(decoder는 표준 cross-attention이 [r; h]를 한 memory로) | HD = decoder만 계층형(표준 encoder, r_i = 상품 마지막 코드 자리 출력, h = 전체 출력) | HP = 둘 다(제안) | HPb = HP의 intra-item을 bidirectional로
  ablation(뒤에 실행): HPi = o^I만, HPc = o^C만(a_i 가중 유지), HPn = 코드 memory를 a·b 대신 전체 코드 한 번의 softmax로, HPs = 코드 쪽 q·k·v를 상품 쪽과 공유, HPx = inter-item 블록 없이 r = z
q22: F(decoder 연산 순서 변경: (SA→FF)×3 → SA4 → CA1~4 → FF4; 매개변수·연산 수 동일, cross-attention 결과가 self-attention으로 돌아가지 않음) | EF(E의 encoder + F의 decoder)
q21 탐색 3(계속): BsH5(Bs 그대로, 마지막 상품 5개만 보게 mask)
q21 탐색 2: BsP(Bs의 encoder + decoder 입력을 생성한 코드의 누적합 / √k로; "미완성 상품 token")
- item: encoder 입력을 상품 벡터(코드 embedding 4개 → MLP)로. 이력 token 열 x [B, L](L = 4·상품 수, 오른쪽 채움)와 token 단위 mask를 그대로 받아 안에서 상품 단위로 바꾼다.
- late: decoder = 이력을 보지 않는 식별 stream(T5 decoder block 3개, cross-attention 없음) + 단계마다 한 번의 interaction(q = I + R → cross-attention → feed-forward → layer norm).
상태를 모형에 저장하지 않는다(R은 encoder 출력과 mask에서 매번 계산)."""
import types
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


ISQ = torch.tensor([1.0, 2 ** -0.5, 3 ** -0.5, 0.5])   # 누적합의 크기 보정 1/√k (k = 1..4)


def xattn(layer, hidden, enc, mask):
    """T5LayerCrossAttention과 같은 계산을 직접 수행(pre-LN, 점수 = q·k, 위치 편향 없음, 자리 가림). hidden [R, T, d], enc [R, S, d], mask [R, S]"""
    a = layer.EncDecAttention; nh, dk = a.n_heads, a.key_value_proj_dim; Rn = hidden.shape[0]; h = layer.layer_norm(hidden)
    q = a.q(h).view(Rn, -1, nh, dk).transpose(1, 2); k = a.k(enc).view(Rn, -1, nh, dk).transpose(1, 2); v = a.v(enc).view(Rn, -1, nh, dk).transpose(1, 2)
    sc = (q @ k.transpose(-1, -2)).float().masked_fill(mask[:, None, None, :] == 0, float("-inf")); w = F.dropout(torch.softmax(sc, -1), p=a.dropout, training=layer.training).to(v.dtype)
    return hidden + layer.dropout(a.o((w @ v).transpose(1, 2).reshape(Rn, -1, nh * dk)))


def build(arch, seed, dev, C):
    if arch.startswith("X_"):                                                 # q24 외부 기준선 모듈 훅: q24/ext/mod_<이름>.py의 build(seed, dev, C)가 Xfer 기반 모형을 돌려준다(encode·dec_hidden·decode_logits 계약)
        import importlib.util; sp = importlib.util.spec_from_file_location(f"mod_{arch[2:]}", f"/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24/ext/mod_{arch[2:]}.py"); md = importlib.util.module_from_spec(sp); sp.loader.exec_module(md)
        m = md.build(seed, dev, C); m.arch = arch; return m
    assert arch in ("B", "C", "D", "Dn", "Bs", "Ap", "E", "Ec", "P", "R4", "X", "PX", "BsP", "R2", "Ao", "H5", "BsH5", "F", "EF", "HE", "HD", "HP", "HPb", "HPi", "HPc", "HPn", "HPs", "HPx", "HPm", "Aw", "A0", "HPxp", "HPl"); typed = arch in ("E", "Ec", "EF"); fdec = arch in ("F", "EF"); henc = arch in ("HE", "HP", "HPb", "HPi", "HPc", "HPn", "HPs", "HPx", "HPm", "HPxp", "HPl"); hdec = arch in ("HD", "HP", "HPb", "HPi", "HPc", "HPn", "HPs", "HPx", "HPm", "HPxp", "HPl"); cum = arch in ("P", "PX", "BsP"); bs = arch in ("Bs", "BsP", "BsH5"); axis = arch in ("X", "PX"); item = arch[0] in "BD"; late = arch[0] in "CD"; useR = late and arch != "Dn"
    cfg = C.TR.build_cfg("E0"); base = C.T.make_model(C.CONFIG_JSON, seed=seed, overrides=({"num_decoder_layers": 3} if late else ({"d_ff": 1312} if arch == "Aw" else None)))   # q24 Aw: FFN 폭만 1024→1312(HP와 매개변수 차 320개)
    m = C.Xfer(base, np.zeros((3, 256, 32), np.float32), {k: v for k, v in cfg.items() if k not in ("perm", "normperm", "teacher")}, seed=seed)
    m.arch = arch; d = m.d; assert not m.t2 and m.t1 is None
    if late:
        for blk in base.decoder.block: blk.layer[1] = nn.Identity()          # 식별 stream: cross-attention 제거(이력을 보지 않음)
        aux = C.T.make_model(C.CONFIG_JSON, seed=seed + 7919, overrides={"num_decoder_layers": 1})
        m.xl = aux.decoder.block[0].layer[1]; m.xf = aux.decoder.block[0].layer[2]; m.xn = aux.decoder.final_layer_norm; m.xd = nn.Dropout(base.config.dropout_rate)
    if typed:                                                                 # 상품 사이 쌍용 key·value projection(encoder 층마다; T5 초기화를 그대로 쓰려고 다른 시드의 모형에서 가져온다)
        aux2 = C.T.make_model(C.CONFIG_JSON, seed=seed + 104729)
        m.k2 = nn.ModuleList([b.layer[0].SelfAttention.k for b in aux2.encoder.block]); m.v2 = nn.ModuleList([b.layer[0].SelfAttention.v for b in aux2.encoder.block]); m.shift = 2 if arch == "Ec" else 0
    if henc:                                                                  # q23: 앞 블록 2개 = intra-item, 다른 시드 T5의 앞 블록 2개 = inter-item(첫 블록에 자기 상대 위치 표가 있음). 남는 표준 블록 2개는 지워 블록 수를 A와 같게 둔다
        aux3 = C.T.make_model(C.CONFIG_JSON, seed=seed + 15485863); base.encoder.block = nn.ModuleList([] if arch == "HPm" else list(base.encoder.block[:2])); m.intra = base.encoder.block   # q24 HPm: intra-item 블록 없음(미사용 매개변수를 남기지 않음)
        m.inter = nn.ModuleList([] if arch in ("HPx", "HPxp") else list(aux3.encoder.block[:2])); m.ln_c = type(base.encoder.final_layer_norm)(base.config.d_model, eps=base.config.layer_norm_epsilon)   # 코드 단위 memory용 final layer norm(T5LayerNorm)
    torch.manual_seed(seed * 7919 + 20)
    if hdec and arch not in ("HPs",):                                          # q23: 층마다 코드 단위 query·key·value(상품 단위는 기존 cross-attention의 q·k·v·o를 쓴다)
        inner = base.config.num_heads * base.config.d_kv; nl = len(base.decoder.block)
        m.qc = nn.ModuleList([nn.Linear(base.config.d_model, inner, bias=False) for _ in range(nl)]); m.kc = nn.ModuleList([nn.Linear(base.config.d_model, inner, bias=False) for _ in range(nl)]); m.vc = nn.ModuleList([nn.Linear(base.config.d_model, inner, bias=False) for _ in range(nl)])
        for blk, q_, k_, v_ in zip(base.decoder.block, m.qc, m.kc, m.vc):    # T5 초기화 규약: 기존 cross-attention의 q·k·v와 같은 분포(가중치 값을 복사하지는 않음)
            a_ = blk.layer[1].EncDecAttention; nn.init.normal_(q_.weight, 0, float(a_.q.weight.std())); nn.init.normal_(k_.weight, 0, float(a_.k.weight.std())); nn.init.normal_(v_.weight, 0, float(a_.v.weight.std()))
    if arch == "HPxp":                                                        # q24 HP-no-inter 위치 보존 변형: 상품 역순 위치(최근 = 0) embedding, 0 초기화. qc·kc·vc 초기화 뒤에 만들고 난수 상태를 되돌려 HPx와 공유 매개변수 초기값을 같게(SUP_02 C2)
        _rs = torch.get_rng_state(); m.ipos = nn.Embedding(20, base.config.d_model); nn.init.zeros_(m.ipos.weight); torch.set_rng_state(_rs)
    if axis: m.lb = nn.Parameter(torch.zeros(base.config.num_heads, 4, 4))   # q21 X: 상품 내 자리 쌍 편향(0 초기화)
    if item and not bs: m.fuse = nn.Sequential(nn.Linear(4 * d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))
    if arch == "Ap": m.pre = nn.Sequential(nn.Linear(d, 1277), nn.ReLU(), nn.Linear(1277, d))   # 코드별 MLP(상품으로 묶지 않음)
    m = m.to(dev)

    def hm(attn): n = attn.sum(1, keepdim=True); t = torch.arange(attn.shape[1], device=attn.device)[None]; return ((t >= n - 20) & (t < n)).to(attn.dtype)   # q21 탐색 3 H5: 마지막 상품 5개(20 token)만 남기는 mask(오른쪽 채움)
    def emask(attn): return (hm(attn)[:, 3::4] if arch == "BsH5" else attn[:, 3::4]) if item else (attn[:, 1::2] if arch == "R2" else (hm(attn) if arch == "H5" else attn))   # encoder 자리 mask(상품 단위면 상품당 한 자리; R2는 상품당 두 자리)
    def dmask(attn): return attn[:, 3::4] if arch == "Ao" else emask(attn)    # decoder가 읽는 메모리의 mask(Ao는 encoder 출력을 상품별로 평균한 20자리)

    def encode(self, x, attn, W=None):
        W = self.emb_matrix() if W is None else W; e = F.embedding(x, W)
        if bs: Bn, L = x.shape; assert L % 4 == 0; e = e.reshape(Bn, L // 4, 4, d).sum(2) * 0.5
        elif item: Bn, L = x.shape; assert L % 4 == 0; e = self.fuse(e.reshape(Bn, L // 4, 4 * d))
        elif arch == "Ap": e = self.pre(e)
        elif cum: Bn, L = x.shape; assert L % 4 == 0; e = (e.reshape(Bn, L // 4, 4, d).cumsum(2) * ISQ.to(e.device, e.dtype)[None, None, :, None]).reshape(Bn, L, d)   # q21 P: 접두사 노드(누적합 / √k)
        elif arch == "R4": Bn, L = x.shape; assert L % 4 == 0; e = (e.reshape(Bn, L // 4, 4, d).sum(2, keepdim=True) * 0.5).expand(-1, -1, 4, -1).reshape(Bn, L, d)   # q21 R4: 상품 벡터를 4자리에 반복
        elif arch == "R2": Bn, L = x.shape; assert L % 4 == 0; e = (e.reshape(Bn, L // 4, 4, d).sum(2, keepdim=True) * 0.5).expand(-1, -1, 2, -1).reshape(Bn, L // 2, d)   # q21 탐색 3 R2: 상품 벡터를 2자리에 반복(자리 수 용량-반응)
        if arch == "Ao": Bn, L = x.shape; assert L % 4 == 0; return self.base.encoder(inputs_embeds=e, attention_mask=attn).last_hidden_state.reshape(Bn, L // 4, 4, d).mean(2)   # q21 탐색 3 Ao: 표준 encoder(코드 단위 80자리) 출력을 상품별로 평균 → decoder는 상품 단위 20자리를 읽는다
        if henc: return self.enc_hier(e, attn)
        if typed or axis: return self.enc_typed(e, attn)
        return self.base.encoder(inputs_embeds=e, attention_mask=emask(attn)).last_hidden_state

    def enc_typed(self, e, am):                                               # T5 encoder를 직접 수행하되 self-attention의 key·value만 쌍 종류별로 나눈다. e [B, L, d], am [B, L]
        st = self.base.encoder; Bn, L, _ = e.shape; h = st.dropout(e); t = torch.arange(L, device=e.device)
        if axis: pass
        elif self.shift == 0: g = t // 4; intra = (g[:, None] == g[None, :])[None, None]                 # E: 실제 상품 경계
        else:                                                                                          # Ec: 채우지 않은 자리 안에서 2 token 돌려 묶는다(맨 앞 2개와 맨 뒤 2개가 한 묶음) → 모든 token의 같은 묶음 상대 수가 E와 같은 4, 채움 자리와 섞이지 않음
            n = am.sum(1, keepdim=True).long(); g = torch.where(t[None] < n, ((t[None] + self.shift) % n.clamp(min=1)) // 4, -1 - t[None]); intra = (g[:, :, None] == g[:, None, :])[:, None]
        a0 = st.block[0].layer[0].SelfAttention
        if axis:                                                                                       # q21 X: 상대 위치 = 상품 간 거리(같은 구간 표) + 상품 내 자리 쌍 편향
            it = t if getattr(self, "_tokdist", False) else t // 4; lv = t % 4;   # _tokdist는 구현 점검용(token 거리로 되돌림)
            bk = a0._relative_position_bucket(it[None, :] - it[:, None], bidirectional=True, num_buckets=a0.relative_attention_num_buckets, max_distance=a0.relative_attention_max_distance)
            pb = (a0.relative_attention_bias(bk).permute(2, 0, 1) + self.lb[:, lv[:, None], lv[None, :]])[None].float(); intra = None
        else: pb = a0.compute_bias(L, L, device=e.device).float()
        for i, blk in enumerate(st.block):
            sl = blk.layer[0]; a = sl.SelfAttention; nh, dk = a.n_heads, a.key_value_proj_dim; x_ = sl.layer_norm(h)
            def sh(t): return t.view(Bn, L, nh, dk).transpose(1, 2)
            q = sh(a.q(x_)); k0 = sh(a.k(x_)); v0 = sh(a.v(x_))
            if typed: k1 = sh(self.k2[i](x_)); v1 = sh(self.v2[i](x_)); sc = torch.where(intra, q @ k0.transpose(-1, -2), q @ k1.transpose(-1, -2)).float() + pb
            else: sc = (q @ k0.transpose(-1, -2)).float() + pb
            w = F.dropout(torch.softmax(sc.masked_fill(am[:, None, None, :] == 0, float("-inf")), -1), p=a.dropout, training=a.training).to(v0.dtype)
            o = ((w * intra) @ v0 + (w * (~intra)) @ v1) if typed else (w @ v0)
            h = sl.dropout(a.o(o.transpose(1, 2).reshape(Bn, L, nh * dk))) + h; h = blk.layer[-1](h)
        return st.dropout(st.final_layer_norm(h))

    def rec_state(self, enc, attn):                                           # 추천 상태 R [R, d]
        am = emask(attn); n = am.sum(1); ar = torch.arange(enc.shape[0], device=enc.device)
        if item: return enc[ar, n - 1]
        idx = (n[:, None] - 4 + torch.arange(4, device=enc.device)[None]); return enc.gather(1, idx[:, :, None].expand(-1, -1, enc.shape[-1])).mean(1)

    def dec_in(self, dec_ids, W):                                             # decoder 입력 embedding. q21 P: 시작 token 뒤는 생성한 코드의 누적합 / √k(접두사 노드)
        E_ = F.embedding(dec_ids, W)
        if cum and E_.shape[1] > 1: E_ = torch.cat([E_[:, :1], E_[:, 1:].cumsum(1) * ISQ.to(E_.device, E_.dtype)[None, :E_.shape[1] - 1, None]], 1)
        return E_

    def id_state(self, dec_ids, W):                                           # 식별 상태 I [R, T, d]: 접두사만의 함수
        return self.base.decoder(inputs_embeds=F.embedding(dec_ids, W)).last_hidden_state

    def t5_self(self, blk, h, pb, mask):                                     # q23: T5 encoder 블록 하나를 직접 수행(pre-LN self-attention + FF). h [N, S, d], pb [1|N, H, S, S], mask bool [1|N, 1, S|1, S]
        sl = blk.layer[0]; a = sl.SelfAttention; N, S, _ = h.shape; nh, dk = a.n_heads, a.key_value_proj_dim; x_ = sl.layer_norm(h)
        def sh(t): return t.view(N, S, nh, dk).transpose(1, 2)
        q, k, v = sh(a.q(x_)), sh(a.k(x_)), sh(a.v(x_)); sc = ((q @ k.transpose(-1, -2)).float() + pb).masked_fill(~mask, float("-inf"))
        w = F.dropout(torch.softmax(sc, -1), p=a.dropout, training=a.training).to(v.dtype)
        h = h + sl.dropout(a.o((w @ v).transpose(1, 2).reshape(N, S, nh * dk))); return blk.layer[-1](h)

    def enc_hier(self, e, attn):                                              # q23: intra-item(상품마다 코드 4개) → z_i = h_{i,4} → inter-item. 반환 = [r(n); h(4n)] [B, 5n, d]
        st = self.base.encoder; Bn, L, d = e.shape; n = L // 4; x = st.dropout(e).reshape(Bn * n, 4, d)
        if arch == "HPm":                                                     # q24 HP-no-intra: code memory = 입력 token 표현(같은 ln_c), 상품 요약 = 유효 코드 4개의 평균(상품 단위 mask는 inter·decoder에서 적용)
            h = st.dropout(self.ln_c(x)).reshape(Bn, L, d); z = x.mean(1).reshape(Bn, n, d); im = attn[:, 3::4].bool()
        else:
            pbi = self.intra[0].layer[0].SelfAttention.compute_bias(4, 4, device=e.device).float()
            mi = (torch.ones(4, 4, dtype=torch.bool, device=e.device).tril() if arch != "HPb" else torch.ones(4, 4, dtype=torch.bool, device=e.device))[None, None]
            for blk in self.intra: x = self.t5_self(blk, x, pbi, mi)
            h = st.dropout(self.ln_c(x)).reshape(Bn, L, d); z = x[:, 3].reshape(Bn, n, d); im = attn[:, 3::4].bool()
        if arch == "HPxp": nv = im.sum(1, keepdim=True); rev = (nv - 1 - torch.arange(n, device=e.device)[None]).clamp(0, 19); z = z + self.ipos(rev).to(z.dtype)
        if len(self.inter):
            pbr = self.inter[0].layer[0].SelfAttention.compute_bias(n, n, device=e.device).float(); mr = im[:, None, None, :]
            for blk in self.inter: z = self.t5_self(blk, z, pbr, mr)
        r = st.dropout(st.final_layer_norm(z)); return torch.cat([r, h], 1)

    def mems(self, enc, attn):                                                # q23: decoder가 읽는 두 memory와 mask. 상품 단위 r [R, n, d], 코드 단위 h [R, 4n, d]
        n = attn.shape[1] // 4; im = attn[:, 3::4]
        if arch == "HPl": R_, _, d_ = enc.shape; return enc[:, :n], enc[:, n:].reshape(R_, n, 4, d_)[:, :, 3], im   # q24 "마지막 표현만": 코드 memory를 아이템별 h4 하나로(아이템 memory 경로는 그대로)
        if henc: return enc[:, :n], enc[:, n:], im
        return enc[:, 3::4], enc, im                                          # HD: 표준 encoder 출력에서 상품 마지막 코드 자리 = 상품 표현

    def hca(self, i, hidden, r, h, im):                                       # q23: 계층형 cross-attention(층 i). 상품 단위 = 기존 cross-attention의 q·k·v, 코드 단위 = qc·kc·vc(HPs는 공유), 출력 = 기존 W_O
        layer = self.base.decoder.block[i].layer[1]; a = layer.EncDecAttention; nh, dk = a.n_heads, a.key_value_proj_dim; R, T, _ = hidden.shape; n = r.shape[1]; hn = layer.layer_norm(hidden)
        qI = a.q(hn).view(R, T, nh, dk).transpose(1, 2); kI = a.k(r).view(R, n, nh, dk).transpose(1, 2); vI = a.v(r).view(R, n, nh, dk).transpose(1, 2)
        sI = (qI @ kI.transpose(-1, -2)).float().masked_fill(im[:, None, None, :] == 0, float("-inf")); aI = F.dropout(torch.softmax(sI, -1), p=a.dropout, training=layer.training).to(vI.dtype)
        qcm, kcm, vcm = (a.q, a.k, a.v) if arch == "HPs" else (self.qc[i], self.kc[i], self.vc[i])
        qC = qcm(hn).view(R, T, nh, dk).transpose(1, 2); cpi = h.shape[1] // n; kC = kcm(h).view(R, n, cpi, nh, dk).permute(0, 3, 1, 2, 4); vC = vcm(h).view(R, n, cpi, nh, dk).permute(0, 3, 1, 2, 4)   # cpi: 아이템당 코드 memory 수(HPl은 1)
        sC = torch.einsum("rhtd,rhnjd->rhtnj", qC, kC).float()
        if arch == "HPn":                                                     # ablation: 상품 가중 없이 전체 코드(4n개)에 한 번의 softmax
            bC = torch.softmax(sC.flatten(-2).masked_fill(im.repeat_interleave(4, 1)[:, None, None, :] == 0, float("-inf")), -1).view_as(sC)
            oC = torch.einsum("rhtnj,rhnjd->rhtd", F.dropout(bC, p=a.dropout, training=layer.training).to(vC.dtype), vC)
        else:
            bC = F.dropout(torch.softmax(sC, -1), p=a.dropout, training=layer.training).to(vC.dtype)   # 상품 안에서만 정규화
            oC = torch.einsum("rhtn,rhtnd->rhtd", aI, torch.einsum("rhtnj,rhnjd->rhtnd", bC, vC))
        oI = aI @ vI; o = oI if arch == "HPi" else (oC if arch == "HPc" else oI + oC)
        if getattr(self, "_keep_attn", False): self._attn = (aI.detach(), bC.detach())   # 분석용
        return hidden + layer.dropout(a.o(o.transpose(1, 2).reshape(R, T, nh * dk)))

    def dec_hier(self, x, enc, attn):                                         # q23: 표준 decoder 순서(SA → CA → FF) 그대로, CA만 계층형
        st = self.base.decoder; Bn, T, _ = x.shape; hd = st.dropout(x); a0 = st.block[0].layer[0].SelfAttention; r, h, im = self.mems(enc, attn)
        pb = a0.compute_bias(T, T, device=x.device).float(); causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        for i, blk in enumerate(st.block):
            sl = blk.layer[0]; a = sl.SelfAttention; nh, dk = a.n_heads, a.key_value_proj_dim; x_ = sl.layer_norm(hd)
            def sh(t): return t.view(Bn, T, nh, dk).transpose(1, 2)
            q, k, v = sh(a.q(x_)), sh(a.k(x_)), sh(a.v(x_)); sc = ((q @ k.transpose(-1, -2)).float() + pb).masked_fill(~causal, float("-inf"))
            w = F.dropout(torch.softmax(sc, -1), p=a.dropout, training=a.training).to(v.dtype); hd = hd + sl.dropout(a.o((w @ v).transpose(1, 2).reshape(Bn, T, nh * dk)))
            hd = self.hca(i, hd, r, h, im); hd = blk.layer[2](hd)
        return st.dropout(st.final_layer_norm(hd))

    def dec_manual(self, x, enc, am, fstyle):                                # q22: T5 decoder를 직접 수행. fstyle=False면 표준 순서(점검용), True면 F의 순서
        st = self.base.decoder; Bn, T, _ = x.shape; h = st.dropout(x); a0 = st.block[0].layer[0].SelfAttention
        pb = a0.compute_bias(T, T, device=x.device).float(); causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        def SA(i, h):
            sl = st.block[i].layer[0]; a = sl.SelfAttention; nh, dk = a.n_heads, a.key_value_proj_dim; x_ = sl.layer_norm(h)
            def sh(t): return t.view(Bn, T, nh, dk).transpose(1, 2)
            q, k, v = sh(a.q(x_)), sh(a.k(x_)), sh(a.v(x_)); sc = ((q @ k.transpose(-1, -2)).float() + pb).masked_fill(~causal, float("-inf"))
            w = F.dropout(torch.softmax(sc, -1), p=a.dropout, training=a.training).to(v.dtype)
            return h + sl.dropout(a.o((w @ v).transpose(1, 2).reshape(Bn, T, nh * dk)))
        def CA(i, h): return xattn(st.block[i].layer[1], h, enc, am)
        def FF(i, h): return st.block[i].layer[2](h)
        if not fstyle:
            for i in range(len(st.block)): h = FF(i, CA(i, SA(i, h)))
        else:
            n = len(st.block)
            for i in range(n - 1): h = FF(i, SA(i, h))
            h = SA(n - 1, h)
            for i in range(n): h = CA(i, h)
            h = FF(n - 1, h)
        return st.dropout(st.final_layer_norm(h))

    def dec_hidden(self, enc, attn, dec_ids, W=None):
        W = self.emb_matrix() if W is None else W; am = dmask(attn)
        if fdec: return self.dec_manual(self.dec_in(dec_ids, W), enc, am, not getattr(self, "_fstd", False))
        if hdec: return self.dec_hier(self.dec_in(dec_ids, W), enc, attn)
        if henc: return self.base.decoder(inputs_embeds=self.dec_in(dec_ids, W), encoder_hidden_states=enc, encoder_attention_mask=torch.cat([attn[:, 3::4], attn], 1)).last_hidden_state   # HE: [r; h]를 한 memory로 표준 cross-attention
        if not late: return self.base.decoder(inputs_embeds=self.dec_in(dec_ids, W), encoder_hidden_states=enc, encoder_attention_mask=am).last_hidden_state
        q = self.id_state(dec_ids, W)
        if useR: q = q + self.rec_state(enc, attn)[:, None, :].to(q.dtype)
        return self.xd(self.xn(self.xf(xattn(self.xl, q, enc, am))))

    def decode_logits(self, enc, attn, dec_ids, W=None):
        W = self.emb_matrix() if W is None else W; return F.linear(self.dec_hidden(enc, attn, dec_ids, W) * (self.d ** -0.5), W)

    for f in (encode, enc_typed, t5_self, enc_hier, mems, hca, dec_hier, dec_in, rec_state, id_state, dec_manual, dec_hidden, decode_logits): setattr(m, f.__name__, types.MethodType(f, m))
    return m


def hidden20(m, enc, attn, dec, W): return m.dec_hidden(enc, attn, dec, W)     # joint.py의 hidden을 대체(판정용 빔 경로)
