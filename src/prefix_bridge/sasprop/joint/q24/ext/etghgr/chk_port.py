"""q24/ext/etghgr/chk_port.py: hgr_model.HGRModel의 구조 연산이 q20/lib20.py의 HP와 같은지 대조(같은 가중치·같은 입력 embedding·eval 모드).
(1) enc_hier 출력 [r; h] (2) dec_hier 출력 (3) forward(교사 강제)와 encoder_outputs 단계별 경로(EtgStepper)의 logits 일치 (4) 채움 상품 값을 바꿔도 유효 출력 불변.
사용: DS=ToysRaw2014 python -I obsgap/tune7.py sasprop/joint/q24/ext/etghgr/chk_port.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ETG = os.path.join(os.path.dirname(HERE), "etegrec"); sys.path.insert(0, ETG); sys.path.insert(0, HERE); sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q20")
import numpy as np, torch
import etg_lib as L, hgr_model as HM, common as C, lib20 as L20
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); torch.manual_seed(0)
O = L.load_official(); cfg, _ = L.our_config(C.DS, 42, 768, "x", "/tmp/x"); cfg.update(HM.BB)
m, _ = HM.build_models(O, cfg, 101, None); m = m.to(dev).eval(); m.device = dev
ref = L20.build("HP", 42, dev, C).eval()
pairs = [(m.model.encoder.block, ref.intra), (m.inter, ref.inter), (m.ln_c, ref.ln_c), (m.model.encoder.final_layer_norm, ref.base.encoder.final_layer_norm), (m.model.decoder, ref.base.decoder), (m.qc, ref.qc), (m.kc, ref.kc), (m.vc, ref.vc)]
nload = 0
for a, b in pairs:
    sa, sb = a.state_dict(), b.state_dict(); assert set(sa) == set(sb), sorted(set(sa) ^ set(sb))
    sa = {k: v for k, v in sa.items() if k != "embed_tokens.weight"}   # decoder의 token 표(입력 embedding을 직접 넣으므로 구조 연산에 쓰이지 않음; 어휘 크기가 다름)
    for k in sa: assert sa[k].shape == sb[k].shape, (k, sa[k].shape, sb[k].shape)
    mk = b.load_state_dict(sa, strict=False); assert not mk.unexpected_keys and set(mk.missing_keys) <= {"embed_tokens.weight"}; nload += sum(v.numel() for v in sa.values())
print("[OK] 구조 부품 키·크기 일치, 옮긴 값 수", nload, flush=True)
Bn, n, d = 16, 20, 128; e = torch.randn(Bn, 4 * n, d, device=dev); ln = torch.randint(1, n + 1, (Bn,), device=dev); ln[0] = n; ln[1] = 1
attn = (torch.arange(4 * n, device=dev)[None] < 4 * ln[:, None])
with torch.no_grad():
    a = m.enc_hier(e, attn); b = ref.enc_hier(e, attn.long()); im = attn[:, 3::4]; vr = torch.cat([im, attn], 1)
    d1 = (a - b)[vr].abs().max().item(); print("[OK] enc_hier 최대 차(유효 자리)", d1); assert d1 < 1e-5
    x = torch.randn(Bn, 4, d, device=dev); da = m.dec_hier(x, a, attn); db = ref.dec_hier(x, b, attn.long()); d2 = (da - db).abs().max().item(); print("[OK] dec_hier 최대 차", d2); assert d2 < 1e-5
    e2 = e.clone(); e2[~attn] = torch.randn_like(e2[~attn]) * 5; a2 = m.enc_hier(e2, attn); d3 = (m.dec_hier(x, a2, attn) - da).abs().max().item(); print("[OK] 채움 자리 값 변경 시 decoder 출력 차", d3); assert d3 < 1e-5
    # (3) 공식 호출 규약: 교사 강제 forward와 단계별 경로
    code = torch.randint(0, 256, (101, 4), device=dev); code[0] = -1; items = torch.zeros(Bn, n, dtype=torch.long, device=dev)
    for r_ in range(Bn): items[r_, :ln[r_]] = torch.randint(1, 101, (int(ln[r_]),), device=dev)
    ids = code[items].view(Bn, -1); am = (ids != -1).bool(); lab = code[torch.randint(1, 101, (Bn,), device=dev)]
    out = m(input_ids=ids.clone(), attention_mask=am, labels=lab); assert out.logits.shape == (Bn, 4, 256) and out.seq_project_latents.shape == (Bn, 128) and out.dec_latents.shape == (Bn, 768)
    st = L.EtgStepper(m, ids, am, 1); mx = 0
    for t in range(4):
        lp = st.logp(t); mx = max(mx, (lp - torch.log_softmax(out.logits[:, t], -1)).abs().max().item()); st.advance(torch.arange(Bn, device=dev), lab[:, t], t)
    print("[OK] 교사 강제 forward = 단계별(encoder_outputs) 경로, 최대 차", mx); assert mx < 1e-4
    g = m.generate(input_ids=ids.clone(), attention_mask=am, n_return_sequences=10); assert g.shape == (Bn, 10, 4); print("[OK] 공식 my_beam_search 출력 형", tuple(g.shape))
npar = sum(p.numel() for n_, p in m.named_parameters() if not n_.startswith("semantic_embedding")); print("추천기 학습 매개변수", npar, "| lib20 HP 전체", sum(p.numel() for p in ref.parameters()))
print("PASS")
