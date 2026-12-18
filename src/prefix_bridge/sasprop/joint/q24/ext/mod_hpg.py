"""q24 ablation 'hpg' (12-17, 사용자 지시; arch X_hpg, MODEL HP-global): IPE의 attention 범위를 아이템 내부(4개 코드) → 이력 전체 코드(4n개)로 넓힌다.
HP와 다른 점은 enc_hier 앞 단계 하나뿐: 같은 블록 2개(m.intra)를 전체 코드열에 양방향으로 적용(상대 위치 편향 = 같은 표를 토큰 거리로 조회, 표준 TIGER encoder와 같은 방식, padding은 key mask).
그 뒤는 HP 그대로: h = ln_c(출력)(코드 memory 4n), z_i = 아이템 넷째 자리 출력 → ICE 2블록 → r, decoder HCA(α = a × b). 매개변수 수·초기값 = HP. lib20.py 미수정(외부 모듈 훅).
대조: HPb(아이템 내부 양방향)와의 차이 = attention 범위, HP와의 차이 = 범위 + 방향."""
import types, torch


def build(seed, dev, C):
    import lib20
    m = lib20.build("HP", seed, dev, C)

    def enc_hier(self, e, attn):
        st = self.base.encoder; Bn, L, d = e.shape; n = L // 4; x = st.dropout(e)
        pb = self.intra[0].layer[0].SelfAttention.compute_bias(L, L, device=e.device).float(); mk = attn.bool()[:, None, None, :]
        for blk in self.intra: x = self.t5_self(blk, x, pb, mk)
        h = st.dropout(self.ln_c(x)); z = x[:, 3::4]; im = attn[:, 3::4].bool()
        pbr = self.inter[0].layer[0].SelfAttention.compute_bias(n, n, device=e.device).float(); mr = im[:, None, None, :]
        for blk in self.inter: z = self.t5_self(blk, z, pbr, mr)
        r = st.dropout(st.final_layer_norm(z)); return torch.cat([r, h], 1)

    m.enc_hier = types.MethodType(enc_hier, m); m.hpg = True; return m
