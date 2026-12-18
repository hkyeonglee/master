"""토크나이저→생성기 전달 경로를 얹은 TIGER T5 래퍼 (DESIGN.md v1 3절: T1-init, T1-tie, T3-L1/LS-L1; T2는 v1에서 삭제, 코드만 남김).

모든 경로를 끄면(cfg = {}) 기존 T5ForConditionalGeneration(input_ids, labels)와 같은 계산이어야 한다
(tests/equiv.py가 손실·기울기·빔 결과를 비교). genrec_repro 코드는 import만 한다.

임베딩 행렬 W (공유, T5 v1.0 tie): 입력 임베딩 = W[x], 출력 logit = (h · d^-1/2) Wᵀ.
  T1 init: 코드 토큰 행을 코드북 투영으로 덮어쓴 뒤 자유 학습.
  T1 tie : 코드 토큰 행 = C_k P_k + δ_k (P_k 학습, δ_k 0에서 시작). 충돌 토큰(레벨 4)은 자유.
  T2     : 디코더 위치 p(≥1)의 입력에 ẑ_{≤p} Q를 더함, ẑ_{≤p} = Σ_{j≤p} C_j[c_j].
  T3     : 위치 0..2(레벨 1..3)에서 KL(q_k ‖ p_k), p_k는 레벨 블록 안 softmax, q_k는 정답 아이템의 코드 거리 softmax.
"""
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/hklee/ETC/genrec_repro")
from genrec.backends import tiger_orig_lib as T  # noqa: E402

OFF, CB = T.OFF, T.CB


def orth_proj(din, dout, seed):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(dout, din, generator=g)
    q, _ = torch.linalg.qr(A)          # [dout, din], 정규 직교 열
    return q.T.contiguous()            # [din, dout]


class Xfer(nn.Module):
    def __init__(self, base, C, cfg, seed=0):
        """base: T5ForConditionalGeneration, C: [3, 256, 32] 코드북(통제 조건이면 순열된 것), cfg: 경로 설정."""
        super().__init__()
        self.base, self.cfg = base, dict(cfg)
        self.d = base.config.d_model
        C = np.asarray(C, dtype=np.float32)
        if cfg.get("t1") is not None:
            C = C - C.mean(1, keepdims=True)        # 레벨별 중심화 (Loveland형 평균 이동)
        self.register_buffer("C", torch.as_tensor(C))
        self.t1 = cfg.get("t1")
        if self.t1 is not None:
            P = torch.stack([orth_proj(self.C.shape[2], self.d, seed * 10 + k) for k in range(3)])
            # 코드 투영의 원소 RMS를 기존 무작위 초기화(N(0, initializer_factor²))의 RMS에 맞춘다
            W0 = base.shared.weight.detach()
            for k in range(3):
                rms_code = (self.C[k] @ P[k]).pow(2).mean().sqrt()
                rms_rand = W0[OFF + CB * k: OFF + CB * (k + 1)].pow(2).mean().sqrt()
                P[k] *= rms_rand / rms_code
            if self.t1 == "init":
                with torch.no_grad():
                    for k in range(3):
                        base.shared.weight[OFF + CB * k: OFF + CB * (k + 1)] = self.C[k] @ P[k]
            elif self.t1 == "tie":
                self.P = nn.Parameter(P)
                self.delta = nn.Parameter(torch.zeros(3, CB, self.d))
            else:
                raise ValueError(self.t1)
        self.t2 = bool(cfg.get("t2"))
        if self.t2:
            g = torch.Generator().manual_seed(seed * 10 + 7)
            self.Q = nn.Parameter(torch.randn(self.C.shape[2], self.d, generator=g) * float(cfg.get("t2_init", 0.05)))
        self.lam_kd = float(cfg.get("t3_lambda", 0.0))
        self.kd_levels = list(cfg.get("t3_levels", [0, 1, 2]))
        self.lam_delta = float(cfg.get("t1_delta_l2", 0.0))
        # 레벨 1 코드 임베딩 부분 공유 (POOL_PREREG.md). group: E_c = G_g(c) + D_c, 벌점 mean_c w_c‖D_c‖² / mean_c‖E_c‖².
        # shrink: 군집 없이 D_c = E_c (빈도 적응형 L2 대조). 기준 크기는 조건 공통, 초기값은 T1-init과 같다.
        self.pool = cfg.get("pool")
        if self.pool:
            assert self.t1 == "init"
            E1 = base.shared.weight.detach()[OFF:OFF + CB].clone()
            self.register_buffer("pool_w", torch.tensor(self.pool["w"], dtype=torch.float32))
            self.pool_lam = float(self.pool["lam"])
            if self.pool["mode"] == "group":
                g = torch.tensor(self.pool["groups"], dtype=torch.long)
                self.register_buffer("pool_g", g)
                G = torch.zeros(int(g.max()) + 1, self.d).index_add_(0, g, E1) / torch.bincount(g)[:, None].float()
                self.pool_G = nn.Parameter(G)
                self.pool_D = nn.Parameter(E1 - G[g])

    # ------------------------------------------------------------------ 임베딩
    def emb_matrix(self):
        W = self.base.shared.weight
        if self.pool and self.pool["mode"] == "group":
            W = torch.cat([W[:OFF], self.pool_G[self.pool_g] + self.pool_D, W[OFF + CB:]], 0)
        if self.t1 == "tie":
            code = torch.einsum("kcz,kzd->kcd", self.C, self.P) + self.delta
            W = torch.cat([W[:OFF], code.reshape(-1, self.d), W[OFF + 3 * CB:]], 0)
        return W

    def zcum(self, dec_ids):
        """dec_ids [N, t] (위치 0 = PAD) → [N, t, 32]. 위치 p ≥ 1은 레벨 1..p 코드벡터 합(레벨 4 토큰은 제외)."""
        N, t = dec_ids.shape
        z = torch.zeros(N, t, self.C.shape[2], device=dec_ids.device)
        run = torch.zeros(N, self.C.shape[2], device=dec_ids.device)
        for p in range(1, t):
            lvl = p - 1
            if lvl < 3:
                c = dec_ids[:, p] - OFF - CB * lvl
                ok = (c >= 0) & (c < CB)
                run = run + self.C[lvl][c.clamp(0, CB - 1)] * ok[:, None]
            z[:, p] = run
        return z

    # ------------------------------------------------------------------ 전방 계산
    def encode(self, x, attn, W=None):
        W = self.emb_matrix() if W is None else W
        return self.base.encoder(inputs_embeds=F.embedding(x, W), attention_mask=attn).last_hidden_state

    def decode_logits(self, enc, attn, dec_ids, W=None):
        W = self.emb_matrix() if W is None else W
        de = F.embedding(dec_ids, W)
        if self.t2:
            de = de + self.zcum(dec_ids) @ self.Q
        h = self.base.decoder(inputs_embeds=de, encoder_hidden_states=enc,
                              encoder_attention_mask=attn).last_hidden_state
        return F.linear(h * (self.d ** -0.5), W)

    def loss(self, x, attn, y, q=None):
        """y [B, 4] 정답 토큰, q [B, 3, 256] T3 교사 분포(경로 꺼짐이면 None). 반환: 총손실, 구성 dict."""
        W = self.emb_matrix()
        enc = self.encode(x, attn, W)
        dec = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)       # HF _shift_right (start = PAD = 0)
        logits = self.decode_logits(enc, attn, dec, W)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        parts = {"ce": ce.detach()}
        total = ce
        if self.lam_kd > 0:
            kd = 0.0
            for k in self.kd_levels:
                lp = torch.log_softmax(logits[:, k, OFF + CB * k: OFF + CB * (k + 1)].float(), -1)
                qk = q[:, k].float()
                kd = kd + (qk * (torch.log(qk.clamp_min(1e-12)) - lp)).sum(-1).mean()
            kd = kd / len(self.kd_levels)
            parts["kd"] = kd.detach()
            total = total + self.lam_kd * kd
        if self.t1 == "tie" and self.lam_delta > 0:
            reg = self.delta.pow(2).mean()
            parts["delta_l2"] = reg.detach()
            total = total + self.lam_delta * reg
        if self.pool and self.pool_lam > 0:
            E1 = W[OFF:OFF + CB]
            scale = E1.detach().pow(2).sum(1).mean().clamp_min(1e-12)       # 모든 조건 공통 기준 크기
            D = self.pool_D if self.pool["mode"] == "group" else E1         # shrink = 군집 임베딩 0인 경우
            r = D.pow(2).sum(1) / scale
            reg = (self.pool_w * r).mean()
            parts["pool"] = reg.detach()
            total = total + self.pool_lam * reg
        return total, parts


@torch.no_grad()
def beam_search(model, x, lens, K=20, trie=None):
    """tiger_orig_lib.beam_search와 같은 절차를 Xfer 전방 계산으로 수행."""
    B, L = x.shape
    attn = (torch.arange(L, device=x.device)[None, :] < lens[:, None]).long()
    W = model.emb_matrix()
    enc = model.encode(x, attn, W).repeat_interleave(K, 0)
    attn_r = attn.repeat_interleave(K, 0)
    V = W.shape[0]
    scores = torch.full((B, K), float("-inf"), device=x.device)
    scores[:, 0] = 0.0
    seq = torch.full((B * K, 1), T.PAD, dtype=torch.long, device=x.device)
    for t in range(T.LEVELS):
        logits = model.decode_logits(enc, attn_r, seq, W)
        logp = torch.log_softmax(logits[:, -1, :].float(), dim=-1)
        if trie is not None:
            lo = OFF + CB * t
            codes = seq[:, 1:] - (OFF + CB * torch.arange(t, device=x.device))[None, :]
            m = trie.mask(t, codes)
            masked = torch.full_like(logp, float("-inf"))
            masked[:, lo:lo + CB] = torch.where(m, logp[:, lo:lo + CB],
                                                torch.full_like(m, float("-inf"), dtype=logp.dtype))
            logp = masked
        cand = (scores.view(B * K, 1) + logp).view(B, K * V)
        top, idx = cand.topk(K, dim=1)
        beam, tok = idx // V, idx % V
        base = (torch.arange(B, device=x.device) * K)[:, None]
        seq = torch.cat([seq[(base + beam).view(-1)], tok.view(-1, 1)], dim=1)
        scores = top
    return seq[:, 1:].view(B, K, T.LEVELS), scores


def teacher_q_mass(r, C, level, target_mass=0.9):
    """레벨 하나: 정답 코드 질량의 아이템 평균이 target_mass가 되도록 온도 τ를 이분 탐색 (DESIGN v1 4절)."""
    d2 = (r[:, level] ** 2).sum(1)[:, None] + (C[level] ** 2).sum(1)[None] - 2 * r[:, level] @ C[level].T
    d2 = np.maximum(d2, 0)
    d2 = d2 - d2.min(1, keepdims=True)
    lo, hi = 1e-8, 1e3
    for _ in range(200):
        tau = np.sqrt(lo * hi)
        e = np.exp(-d2 / tau)
        m = (e.max(1) / e.sum(1)).mean()
        if m > target_mass:
            lo = tau
        else:
            hi = tau
    q = np.exp(-d2 / tau)
    q = (q / q.sum(1, keepdims=True)).astype(np.float32)
    return q, float(tau), float((q.max(1)).mean())


def teacher_ls(q, codes_level):
    """균등 평활 대조: 정답 질량은 q와 같게, 나머지는 255개 코드에 균등."""
    n = q.shape[0]
    m = q[np.arange(n), codes_level]
    out = np.repeat(((1 - m) / (CB - 1))[:, None], CB, 1).astype(np.float32)
    out[np.arange(n), codes_level] = m
    return out


def teacher_q(r, C, tau_mult):
    """정답 아이템별 레벨 k 잔차 r_k 기준 코드 거리 softmax q [N, 3, 256]. 온도 = τ배 × (레벨별 1등 거리 제곱 중앙값)."""
    out = np.zeros((r.shape[0], 3, CB), dtype=np.float32)
    for k in range(3):
        d2 = (r[:, k] ** 2).sum(1)[:, None] + (C[k] ** 2).sum(1)[None] - 2 * r[:, k] @ C[k].T
        d2 = np.maximum(d2, 0)
        tau = tau_mult * np.median(d2.min(1))
        lg = -(d2 - d2.min(1, keepdims=True)) / tau
        e = np.exp(lg)
        out[:, k] = e / e.sum(1, keepdims=True)
    return out


def teacher_q_null(q, codes, seed):
    """T3 통제: 정답 코드 질량은 그대로, 나머지 255개 코드의 질량 배치를 아이템마다 고정 무작위 순열."""
    rng = np.random.default_rng(seed)
    out = q.copy()
    for i in range(q.shape[0]):
        for k in range(3):
            others = np.delete(np.arange(CB), codes[i, k])
            out[i, k, others] = q[i, k, rng.permutation(others)]
    return out


def ndcg_hit(ranked, target, ks=(5, 10)):
    out = {}
    for k in ks:
        r = ranked[:k]
        out[f"recall@{k}"] = 1.0 if target in r else 0.0
        out[f"ndcg@{k}"] = 1.0 / math.log2(r.index(target) + 2) if target in r else 0.0
    return out
