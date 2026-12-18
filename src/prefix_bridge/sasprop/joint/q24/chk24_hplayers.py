"""층 배분 변형 점검: 블록 수, 매개변수 수, 공유 블록 초기값 = HP, 평가 forward 유한, 학습 모드 loss·모든 매개변수 gradient, optimizer에 들어갈 매개변수 수."""
import os, sys
R_ = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint"; os.environ.setdefault("NAME", "Q11")
exec(open(f"{R_}/joint.py").read().split('if MODE == "base":')[0]); exec(open(f"{R_}/q8/lib8.py").read()); exec(open(f"{R_}/q9/lib9.py").read()); exec(open(f"{R_}/q10/lib10.py").read()); exec(open(f"{R_}/q11/lib11.py").read())
sys.path.insert(0, f"{R_}/q20"); import lib20 as L20
ex = [mk(e[0], e[3], e[2]) for e in vj[:32]]; x, attn = enc_of(ex, None); g = torch.tensor([e[2] for e in ex], device=dev); lv = (OFF + CB * torch.arange(4, device=dev))[None]; y = It[g] + lv; dec = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)
hp = L20.build("HP", SEED, dev, C); sa = hp.state_dict(); print("HP 매개변수", sum(p.numel() for p in hp.parameters()))
for arch in ("X_hp13", "X_hp31", "X_hp40", "X_hp04"):
    m = L20.build(arch, SEED, dev, C); sb = m.state_dict(); com = [k for k in sa if k in sb and sa[k].shape == sb[k].shape]
    print(f"[{arch}] intra {len(m.intra)} inter {len(m.inter)} | 매개변수 {sum(p.numel() for p in m.parameters())} | HP와 공통 키 {len(com)}/{len(sa)} 초기값 max 차 {max(float((sa[k].float() - sb[k].float()).abs().max()) for k in com)}")
    m.eval()
    with torch.no_grad(): W = m.emb_matrix(); lg = m.decode_logits(m.encode(x, attn, W), attn, dec, W); print("   평가 logit 유한", bool(torch.isfinite(lg).all()), tuple(lg.shape))
    m.train(); torch.manual_seed(0); lg = m.decode_logits(m.encode(x, attn), attn, dec); loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1)); loss.backward()
    ng = [k for k, p in m.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0)]; print("   학습 loss", float(loss), "| gradient 없는 매개변수", ng)
print("DONE")
