"""생성기 내부 공동 학습(PREREG_joint.md). 래퍼 obsgap/tune7.py로 실행(원 순서 규약). fw/*.py·genrec_repro는 읽기만.
env: MODE=train|base  SEED  LAM(로짓 결합 λ)  BETA(상품 손실 β)  NAME(런 이름)  TRUN(MODE=base일 때 fw 런 이름)  TEST=1(test 평가 포함)
출력 sasprop/joint/out/<DS><SFX>/<NAME>_g<seed>/ {best.pt, ckpt.pt, log.jsonl, eval.npz, done.json}"""
import os, sys, json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import common as C
E = os.environ.get; MODE = E("MODE", "train"); SEED = int(E("SEED", 42)); LAM = float(E("LAM", 1)); BETA = float(E("BETA", 1)); NAME = E("NAME", "joint"); TEST = int(E("TEST", 0)); BEAM = 20
dev = torch.device("cuda:0"); OUT = f"/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/out/{C.DS}{C.RUNS_SFX}/{NAME}_g{SEED}"; os.makedirs(OUT, exist_ok=True)
inter, codes, _ = C.load(); tr, vsel, vj, te = C.splits(inter, codes); N = len(codes); I = np.array([codes[i] for i in range(N)], np.int64); OFF, CB = C.OFF, C.CB
# 접두사 표(레벨별 고유 접두사 번호)와 트라이
k2, k3 = {}, {}; p1 = I[:, 0].copy(); p2 = np.zeros(N, np.int64); p3 = np.zeros(N, np.int64)
for v in range(N):
    p2[v] = k2.setdefault((int(I[v, 0]), int(I[v, 1])), len(k2)); p3[v] = k3.setdefault((int(p2[v]), int(I[v, 2])), len(k3))
n2, n3 = len(k2), len(k3); T2 = -np.ones((CB, CB), np.int64); T3 = -np.ones((n2, CB), np.int64); T4 = -np.ones((n3, CB), np.int64)
for (c1, c2), j in k2.items(): T2[c1, c2] = j
for (j2, c3), j in k3.items(): T3[j2, c3] = j
for v in range(N): assert T4[p3[v], I[v, 3]] == -1, "SID 중복"; T4[p3[v], I[v, 3]] = v
T1 = np.arange(CB, dtype=np.int64)[None, :].copy(); T1[0, [c for c in range(CB) if c not in set(p1.tolist())]] = -1
TT = [torch.tensor(t, device=dev) for t in (T1, T2, T3, T4)]; It = torch.tensor(I, device=dev)
U2 = torch.tensor(np.array(sorted(k2, key=k2.get)), device=dev)                                  # [n2,2] 코드
u3 = np.zeros((n3, 3), np.int64)
for v in range(N): u3[p3[v]] = I[v, :3]
U3 = torch.tensor(u3, device=dev); P2 = torch.tensor(p2, device=dev); P3 = torch.tensor(p3, device=dev); P1 = torch.tensor(p1, device=dev)


class Extra(nn.Module):
    def __init__(s, d):
        super().__init__(); s.d = d; s.wq = nn.Linear(d, d, bias=False)
        s.pa = nn.ModuleList([nn.Linear(t * d, 4 * d) for t in (1, 2, 3, 4)]); s.pb = nn.ModuleList([nn.Linear(4 * d, d) for _ in range(4)])
    def f(s, t, e): return s.pb[t](F.relu(s.pa[t](e)))            # e: [..., (t+1)·d]
    def lev(s, W): return W[OFF:OFF + 4 * CB].view(4, CB, s.d)
    def tables(s, W):                                              # 고유 접두사별 f_t: [CB,d],[n2,d],[n3,d],[N,d]
        Ev = s.lev(W); F1 = s.f(0, Ev[0]); F2 = s.f(1, torch.cat([Ev[0][U2[:, 0]], Ev[1][U2[:, 1]]], -1))
        F3 = s.f(2, torch.cat([Ev[0][U3[:, 0]], Ev[1][U3[:, 1]], Ev[2][U3[:, 2]]], -1)); F4 = s.f(3, torch.cat([Ev[l][It[:, l]] for l in range(4)], -1)); return F1, F2, F3, F4
    def items(s, W): F1, F2, F3, F4 = s.tables(W); return F1[P1] + F2[P2] + F3[P3] + F4
    def step_scores(s, W, zq, pref, t):                            # zq [n,d], pref [n,t] 코드(레벨 t 이전) → [n,CB] = ẑ·f_t(pref, c)
        Ev = s.lev(W)
        if t == 0: return zq @ s.f(0, Ev[0]).T
        n = zq.shape[0]; pe = torch.cat([Ev[l][pref[:, l]] for l in range(t)], -1)[:, None, :].expand(n, CB, t * s.d)
        return (s.f(t, torch.cat([pe, Ev[t][None].expand(n, CB, s.d)], -1)) * zq[:, None, :]).sum(-1)


def hidden(m, enc, attn, dec, W): return m.base.decoder(inputs_embeds=F.embedding(dec, W), encoder_hidden_states=enc, encoder_attention_mask=attn).last_hidden_state
def gen_logits(m, h, W): return F.linear(h * (m.d ** -0.5), W)


@torch.no_grad()
def evaluate(m, ex, split, lam, x_=None, bs=96):
    """유효 SID 제약 빔 20, 결합 로짓. 반환: 이력 제외(hx2) 순위(-1 = 빔 밖), 첫 코드 생존."""
    m.eval(); W = m.emb_matrix(); n = len(ex); RK = -np.ones(n, np.int32); C1 = np.zeros(n, bool)
    if x_ is not None: x_.eval()
    for i in range(0, n, bs):
        b = ex[i:i + bs]; Bn = len(b); x, lens = C.T.pad_inputs(b, dev); attn = (torch.arange(x.shape[1], device=dev)[None, :] < lens[:, None]).long(); enc = m.encode(x, attn, W)
        encr = enc.repeat_interleave(BEAM, 0); attn_r = attn.repeat_interleave(BEAM, 0); nr = Bn * BEAM
        scores = torch.full((Bn, BEAM), float("-inf"), device=dev); scores[:, 0] = 0.0; seq = torch.full((nr, 1), C.PAD, dtype=torch.long, device=dev); par = torch.zeros(nr, dtype=torch.long, device=dev); zq = None
        for t in range(4):
            h = hidden(m, encr, attn_r, seq, W)[:, -1]; lg = gen_logits(m, h, W).float()
            if x_ is not None and lam != 0:
                if t == 0: zq = x_.wq(h)
                pref = seq[:, 1:] - (OFF + CB * torch.arange(t, device=dev))[None, :]
                lg[:, OFF + CB * t:OFF + CB * (t + 1)] += lam * x_.step_scores(W, zq, pref, t)
            logp = torch.log_softmax(lg, -1)[:, OFF + CB * t:OFF + CB * (t + 1)]
            child = TT[t][par]; st = torch.where(child >= 0, logp, torch.full_like(logp, float("-inf")))
            top, ix = (scores.view(nr, 1) + st).view(Bn, BEAM * CB).topk(BEAM, 1); bm, ck = ix // CB, ix % CB; src = ((torch.arange(Bn, device=dev) * BEAM)[:, None] + bm).view(-1)
            seq = torch.cat([seq[src], ck.view(-1, 1) + OFF + CB * t], 1); scores = top; par = child[src, ck.view(-1)].clamp(min=0); newpar = child[src, ck.view(-1)]
            if zq is not None: zq = zq[src]
            if t == 0: C1[i:i + Bn] = (ck == torch.tensor([int(I[e[2], 0]) for e in b], device=dev)[:, None]).any(1).cpu().numpy()
        items = newpar.view(Bn, BEAM).cpu().numpy(); sc = scores.cpu().numpy()
        for r, e in enumerate(b):
            s = inter[e[0]]; H = set(s[:-2] if split != "test" else s[:-1]); rx = [int(z) for z, s_ in zip(items[r], sc[r]) if z >= 0 and np.isfinite(s_) and z not in H]; RK[i + r] = rx.index(e[2]) if e[2] in rx else -1
    return RK, C1
def nd(rk): h = (rk >= 0) & (rk < 10); return float(np.where(h, 1 / np.log2(rk.clip(min=0) + 2), 0).mean()), float(h.mean())


def final(m, x_, lam):
    arr = {}; res = {}
    for nm, ex in (("vsel", vsel), ("vj", vj)) + ((("test", te),) if TEST else ()):
        rk, c1 = evaluate(m, ex, nm, lam, x_); arr[f"{nm}_rank"] = rk; arr[f"{nm}_c1"] = c1; a, b = nd(rk); res[nm] = {"ndcg10": round(a, 4), "hit10": round(b, 4), "c1": round(float(c1.mean()), 4)}
    np.savez_compressed(f"{OUT}/eval.npz", **arr); return res


if MODE == "base":
    m = C.load_model(f"{C.RUNS}/{E('TRUN', 'base')}_g{SEED}", dev); res = final(m, None, 0.0); json.dump({"mode": "base", "res": res}, open(f"{OUT}/done.json", "w"), indent=1); print(json.dumps(res)); sys.exit()

torch.manual_seed(SEED); np.random.seed(SEED)
x, lens, y = C.tensorize(tr, codes, dev); gold = torch.tensor([e[2] for e in tr], device=dev); ycode = y - (OFF + CB * torch.arange(4, device=dev))[None, :]
m = C.make_model(SEED, dev); torch.manual_seed(SEED + 1000); X = Extra(m.d).to(dev)
opt = C.T.make_adafactor([{"params": list(m.parameters()) + list(X.parameters())}], lr=C.T.rsqrt_lr(0, C.HP["lr"], C.HP["warmup_steps"]), nosync=True)
total, bs = int(C.HP["steps"]), int(C.HP["batch_size"]); patience = int((C.SCFG.get("early_stop") or {}).get("patience", 4)); stream = C.Stream(x.shape[0], SEED)
step, best, bad, stopped, ck = 0, {"ndcg@10": -1.0, "step": None}, 0, None, f"{OUT}/ckpt.pt"; torch.manual_seed(SEED)
if os.path.exists(f"{OUT}/done.json"): print("done already"); sys.exit()
if os.path.exists(ck):
    st = torch.load(ck, map_location="cpu", weights_only=False); m.load_state_dict(st["m"]); X.load_state_dict(st["x"]); opt.load_state_dict(st["opt"]); stream.load(st["stream"]); torch.set_rng_state(st["rc"]); torch.cuda.set_rng_state(st["rg"]); step, best, bad = st["step"], st["best"], st["bad"]; print("resumed", step, flush=True)
print(json.dumps({"ds": C.DS, "sfx": C.RUNS_SFX, "name": NAME, "seed": SEED, "lam": LAM, "beta": BETA, "lr": C.HP["lr"], "N": N, "train": int(x.shape[0])}), flush=True)
logf = open(f"{OUT}/log.jsonl", "a"); m.train(); X.train(); acc = np.zeros(2); nacc = 0; t0 = time.time()
while step < total and not stopped:
    idx = stream.next(bs).to(dev); lb = lens[idx]; L = int(lb.max()); attn = (torch.arange(L, device=dev)[None, :] < lb[:, None]).long()
    lr = C.T.rsqrt_lr(step, C.HP["lr"], C.HP["warmup_steps"])
    for g in opt.param_groups: g["lr"] = lr
    W = m.emb_matrix(); yb = y[idx]; yc = ycode[idx]; enc = m.encode(x[idx, :L], attn, W); dec = torch.cat([torch.zeros_like(yb[:, :1]), yb[:, :-1]], 1)
    h = hidden(m, enc, attn, dec, W); lg = gen_logits(m, h, W); zq = X.wq(h[:, 0])
    if LAM != 0:
        add = torch.zeros_like(lg)
        for t in range(4): add[:, t, OFF + CB * t:OFF + CB * (t + 1)] = LAM * X.step_scores(W, zq, yc[:, :t], t)
        lg = lg + add
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1)); li = F.cross_entropy(zq @ X.items(W).T, gold[idx]) if BETA != 0 else torch.zeros((), device=dev)
    loss = ce + BETA * li; opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); acc += [float(ce), float(li)]; nacc += 1; step += 1
    if step % 1000 == 0:
        rec = {"step": step, "lr": lr, "ce": acc[0] / nacc, "item": acc[1] / nacc, "s_per_step": (time.time() - t0) / nacc}; acc[:] = 0; nacc = 0
        if C.is_val_step(step, int(C.SCFG.get("val_every", 10000)), C.SCFG.get("val_schedule")) or step == total:
            rk, c1 = evaluate(m, vsel, "vsel", LAM, X); a, b = nd(rk); rec.update({"vsel_ndcg@10": a, "vsel_hit@10": b, "vsel_c1": float(c1.mean())})
            if a > best["ndcg@10"]: best = {"ndcg@10": a, "step": step}; torch.save({"m": m.state_dict(), "x": X.state_dict()}, f"{OUT}/best.pt.tmp"); os.replace(f"{OUT}/best.pt.tmp", f"{OUT}/best.pt"); bad = 0
            else: bad += 1
            if patience and bad >= patience: stopped = step
            m.train(); X.train()
        print(json.dumps(rec), flush=True); logf.write(json.dumps(rec) + "\n"); logf.flush(); t0 = time.time()
    if stopped or step % 5000 == 0:
        torch.save({"m": m.state_dict(), "x": X.state_dict(), "opt": opt.state_dict(), "stream": stream.state(), "rc": torch.get_rng_state(), "rg": torch.cuda.get_rng_state(), "step": step, "best": best, "bad": bad}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
st = torch.load(f"{OUT}/best.pt", map_location=dev); m.load_state_dict(st["m"]); X.load_state_dict(st["x"]); res = final(m, X, LAM)
json.dump({"mode": "train", "lam": LAM, "beta": BETA, "best": best, "stopped": stopped, "res": res}, open(f"{OUT}/done.json", "w"), indent=1); print("DONE", json.dumps(res), flush=True)
