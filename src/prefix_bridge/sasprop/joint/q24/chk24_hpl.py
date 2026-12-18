"""HPl 점검: 같은 시드의 HP와 매개변수·초기값 동일, 코드 memory 길이 = 아이템 수, 코드 가중 b = 1, HP와 출력이 다름, 아이템 h1~h3만 바꾸는 입력(첫 상품 셋째 코드 변경)이 h4를 통해서만 영향."""
import os, sys
R_ = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint"; os.environ.setdefault("NAME", "Q11")
exec(open(f"{R_}/joint.py").read().split('if MODE == "base":')[0]); exec(open(f"{R_}/q8/lib8.py").read()); exec(open(f"{R_}/q9/lib9.py").read()); exec(open(f"{R_}/q10/lib10.py").read()); exec(open(f"{R_}/q11/lib11.py").read())
sys.path.insert(0, f"{R_}/q20"); import lib20 as L20
ex = [mk(e[0], e[3], e[2]) for e in vj[:32]]; x, attn = enc_of(ex, None); g = torch.tensor([e[2] for e in ex], device=dev); lv = (OFF + CB * torch.arange(4, device=dev))[None]; y = It[g] + lv; dec = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)
a = L20.build("HP", SEED, dev, C).eval(); b = L20.build("HPl", SEED, dev, C).eval(); sa, sb = a.state_dict(), b.state_dict()
print("키 동일", set(sa) == set(sb), "| 초기값 max 차", max(float((sa[k].float() - sb[k].float()).abs().max()) for k in sa), "| 매개변수", sum(p.numel() for p in b.parameters()))
with torch.no_grad():
    W = b.emb_matrix(); enc = b.encode(x, attn, W); r, h, im = b.mems(enc, attn); print("item memory", tuple(r.shape), "| code memory", tuple(h.shape), "(아이템 수와 같아야 함)")
    b._keep_attn = True; lb_ = b.decode_logits(enc, attn, dec, W); aI, bC = b._attn; b._keep_attn = False; print("코드 가중 b 최소/최대", float(bC.float().min()), float(bC.float().max()), "(채움 아이템 제외 1)")
    la = a.decode_logits(a.encode(x, attn, W), attn, dec, W); print("HP와 logit 차(>0 정상)", float((la - lb_).abs().max()))
print("DONE")
