"""층 배분 변형 점검: 블록 수, 매개변수 수, 공유 블록 초기값 = HP, 평가 forward 유한, 학습 모드 loss·모든 매개변수 gradient, optimizer에 들어갈 매개변수 수."""
import os, sys
R_ = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint"; os.environ.setdefault("NAME", "Q11")
exec(open(f"{R_}/joint.py").read().split('if MODE == "base":')[0]); exec(open(f"{R_}/q8/lib8.py").read()); exec(open(f"{R_}/q9/lib9.py").read()); exec(open(f"{R_}/q10/lib10.py").read()); exec(open(f"{R_}/q11/lib11.py").read())
sys.path.insert(0, f"{R_}/q20"); import lib20 as L20
ex = [mk(e[0], e[3], e[2]) for e in vj[:32]]; x, attn = enc_of(ex, None); g = torch.tensor([e[2] for e in ex], device=dev); lv = (OFF + CB * torch.arange(4, device=dev))[None]; y = It[g] + lv; dec = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)
hp = L20.build("HP", SEED, dev, C); sa = hp.state_dict(); print("HP 매개변수", sum(p.numel() for p in hp.parameters()))
for arch in ("X_hpg",):
    m = L20.build(arch, SEED, dev, C); sb = m.state_dict(); com = [k for k in sa if k in sb and sa[k].shape == sb[k].shape]
    print(f"[{arch}] intra {len(m.intra)} inter {len(m.inter)} | 매개변수 {sum(p.numel() for p in m.parameters())} | HP와 공통 키 {len(com)}/{len(sa)} 초기값 max 차 {max(float((sa[k].float() - sb[k].float()).abs().max()) for k in com)}")
    m.eval()
    with torch.no_grad(): W = m.emb_matrix(); lg = m.decode_logits(m.encode(x, attn, W), attn, dec, W); print("   평가 logit 유한", bool(torch.isfinite(lg).all()), tuple(lg.shape))
    m.train(); torch.manual_seed(0); lg = m.decode_logits(m.encode(x, attn), attn, dec); loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1)); loss.backward()
    ng = [k for k, p in m.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0)]; print("   학습 loss", float(loss), "| gradient 없는 매개변수", ng)
print("DONE")
# 추가 점검: (1) HP는 다른 아이템을 바꿔도 h가 불변, hpg는 변함 (2) padding 자리를 바꿔도 유효 자리 출력 불변
for arch in ("HP", "X_hpg"):
    m = L20.build(arch, SEED, dev, C); m.eval()
    with torch.no_grad():
        W = m.emb_matrix(); n = attn.shape[1] // 4; e1 = m.encode(x, attn, W); nv = attn.sum(1); ok = nv >= 8; x2 = x.clone()
        first = (attn.float().argmax(1))                                   # 첫 유효 token 자리
        for b in range(x.shape[0]):
            if ok[b]: f = int(first[b]); x2[b, f:f + 4] = x[b, f + 4:f + 8]   # 첫 유효 아이템을 둘째 아이템 코드로 교체
        e2 = m.encode(x2, attn, W); hh1, hh2 = e1[:, n:], e2[:, n:]; dl = []
        for b in range(x.shape[0]):
            if ok[b]: f = int(first[b]); l = int(f + nv[b]); dl.append(float((hh1[b, l - 4:l] - hh2[b, l - 4:l]).abs().max()))
        x3 = x.clone(); x3[attn == 0] = x[attn == 1][0]; e3 = m.encode(x3, attn, W); vm = attn.bool()
        print(f"[{arch}] 첫 아이템 교체 시 마지막 아이템 h 변화 max {max(dl):.6f} | padding token 교체 시 유효 h 변화 max {float((e1[:, n:][vm] - e3[:, n:][vm]).abs().max()):.2e}, 유효 r 변화 {float((e1[:, :n][vm[:, 3::4]] - e3[:, :n][vm[:, 3::4]]).abs().max()):.2e}")
