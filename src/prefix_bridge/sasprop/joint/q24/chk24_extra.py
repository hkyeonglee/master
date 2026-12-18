"""q24 추가 구현 점검: A0 = 표준 TIGER(std)와 동일, Aw FFN 폭·매개변수, HPm(no-intra) encoder 성질, HPn(flat-code) 정규화."""
import os, sys
R_ = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint"; os.environ.setdefault("NAME", "Q11")
exec(open(f"{R_}/joint.py").read().split('if MODE == "base":')[0]); exec(open(f"{R_}/q8/lib8.py").read()); exec(open(f"{R_}/q9/lib9.py").read()); exec(open(f"{R_}/q10/lib10.py").read()); exec(open(f"{R_}/q11/lib11.py").read())
sys.path.insert(0, f"{R_}/q20"); import lib20 as L20
hidden = L20.hidden20; ex = [mk(e[0], e[3], e[2]) for e in vj[:64]]; x, attn = enc_of(ex, None); g = torch.tensor([e[2] for e in ex], device=dev); lv = (OFF + CB * torch.arange(4, device=dev))[None]
y = It[g] + lv; dec = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)
std = C.make_model(SEED, dev).eval(); a0 = L20.build("A0", SEED, dev, C).eval()
sd1, sd2 = std.state_dict(), a0.state_dict(); print("(A0) 키 집합 동일", set(sd1) == set(sd2), "| 값 max 차", max(float((sd1[k].float() - sd2[k].float()).abs().max()) for k in sd1))
with torch.no_grad():
    W = std.emb_matrix(); l1 = std.decode_logits(std.encode(x, attn, W), attn, dec, W); W2 = a0.emb_matrix(); l2 = a0.decode_logits(a0.encode(x, attn, W2), attn, dec, W2); print("(A0) logit max 차", float((l1 - l2).abs().max()))
aw = L20.build("Aw", SEED, dev, C); dff = {b.layer[-1].DenseReluDense.wi.out_features for st_ in (aw.base.encoder, aw.base.decoder) for b in st_.block}
hp = L20.build("HP", SEED, dev, C); na, nh = sum(p.numel() for p in aw.parameters()), sum(p.numel() for p in hp.parameters())
print("(Aw) FFN 폭", dff, "| 층 수 enc/dec", len(aw.base.encoder.block), len(aw.base.decoder.block), "| 매개변수", na, "HP", nh, "차", nh - na, f"({100 * (nh - na) / nh:.4f}%)", "| attention 차원", aw.base.config.num_heads, aw.base.config.d_kv, aw.base.config.d_model)
m = L20.build("HPm", SEED, dev, C).eval(); W = m.emb_matrix(); Bn, L = x.shape; n = L // 4
print("(HPm) intra 블록 수", len(m.intra), "| inter 블록 수", len(m.inter), "| 매개변수", sum(p.numel() for p in m.parameters()))
with torch.no_grad():
    enc = m.encode(x, attn, W); r, h = enc[:, :n], enc[:, n:]; e = F.embedding(x, W)
    print("(HPm) code memory h − ln_c(입력 embedding) max 차", float((h - m.ln_c(e)).abs().max()))
    cap = {}; hk = m.inter[0].register_forward_pre_hook(lambda mod, args: None); hk.remove()
    z = e.reshape(Bn, n, 4, -1).mean(2); zz = z.clone()
    pbr = m.inter[0].layer[0].SelfAttention.compute_bias(n, n, device=dev).float(); mr = attn[:, 3::4].bool()[:, None, None, :]
    for blk in m.inter: zz = m.t5_self(blk, zz, pbr, mr)
    rr = m.base.encoder.final_layer_norm(zz); keep = attn[:, 3::4].bool(); print("(HPm) r − inter(mean of 4 codes) max 차(유효 상품)", float((r - rr)[keep].abs().max()))
    x2 = x.clone(); x2[:, 2] = torch.where(attn[:, 2].bool(), (x2[:, 2] - OFF - 2 * CB + 5) % CB + OFF + 2 * CB, x2[:, 2]); e2 = m.encode(x2, attn, W)
    print("(HPm) 첫 상품 셋째 코드 변경 → 같은 상품 h_1,h_2,h_4 변화", float((e2[:, n:][:, [0, 1, 3]] - h[:, [0, 1, 3]]).abs().max()), "(0이어야 정상) | 다른 상품 r 변화(>0 정상)", float((e2[:, 1:n] - r[:, 1:]).abs().max()))
mn = L20.build("HPn", SEED, dev, C).eval(); W = mn.emb_matrix()
with torch.no_grad():
    enc = mn.encode(x, attn, W); mn._keep_attn = True; mn.decode_logits(enc, attn, dec, W); aI, bC = mn._attn; mn._keep_attn = False
    tot = bC.float().flatten(-2).sum(-1); im4 = attn[:, 3::4].repeat_interleave(4, 1)
    print("(HPn) 코드 가중 b의 전체 코드 합 min/max", float(tot.min()), float(tot.max()), "| 채움 코드 가중 max", float((bC.float().flatten(-2) * (im4[:, None, None, :] == 0)).max()), "| 상품별 합이 1이 아님(평면 softmax)", float((bC.float().sum(-1) - 1).abs().max()) > 1e-3)
print("DONE")
