"""q24 매개변수 수 집계(CPU). 사용: DS=ToysRaw2014 RUNS_SFX=_noshuf7 python q24/params24.py A,B,HP,..."""
import os, sys, json
sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/fw"); sys.path.insert(0, "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q20")
import torch, common as C, lib20 as L20
cfg = json.load(open(C.CONFIG_JSON)) if isinstance(C.CONFIG_JSON, str) and os.path.exists(C.CONFIG_JSON) else C.CONFIG_JSON
print("config", {k: cfg.get(k) for k in ("d_model", "d_ff", "d_kv", "num_heads", "num_layers", "num_decoder_layers", "feed_forward_proj", "vocab_size", "dropout_rate")} if isinstance(cfg, dict) else cfg)
dev = torch.device("cpu"); out = {}
for a in sys.argv[1].split(","):
    m = C.make_model(42, dev) if a == "A" else L20.build(a, 42, dev, C)
    tot = sum(p.numel() for p in m.parameters()); tr = sum(p.numel() for p in m.parameters() if p.requires_grad); out[a] = (tot, tr); print(a, tot, tr, flush=True)
