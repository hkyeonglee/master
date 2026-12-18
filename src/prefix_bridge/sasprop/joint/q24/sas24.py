"""SASRec 원 설정 참조선 (Kang & McAuley 2018 손실: BCE + 위치마다 표집 음성 1개). 환경변수 DS.
fw/sasrec.py와 같은 데이터·분할·학습 창·조기 종료(V-sel NDCG@10). 차이: 손실만 BCE(전체 softmax CE 아님), 기본 하이퍼파라미터는
S3-Rec/TIGER 논문이 쓴 SASRec 기준선 규모(64차원, 2층 2헤드, 드롭아웃 0.5, bs 128, lr 1e-3)로 고정하고 튜닝하지 않는다.
평가: V-judge/test 전체 아이템 순위, 이력 아이템 제외(TIGER 평가 규약과 동일). 출력 obsgap/out/<DS>/sasrec_bce_g<seed>.npz/.json
사용법: DS=BeautyRaw2014 python obsgap/sasrec_bce.py --seed 42 [--hid 64 --drop 0.5 --layers 2 --heads 2 --bs 128 --tag ""]"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = "/data2/home/hklee/ETC/prefix_bridge"; sys.path.insert(0, f"{R}/fw")
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--hid", type=int, default=64); ap.add_argument("--drop", type=float, default=0.5)
ap.add_argument("--layers", type=int, default=2); ap.add_argument("--heads", type=int, default=2)
ap.add_argument("--maxlen", type=int, default=20); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--bs", type=int, default=128); ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--patience", type=int, default=10); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tag", default="")
ap.add_argument("--s3rec", action="store_true", help="S3-Rec 저자 구현 세부: 임베딩 sqrt(d) 배율 없음, FFN GELU, 정규분포(0.02) 초기화, LayerNorm eps 1e-12, Adam betas (0.9, 0.999)")
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed)
dev = torch.device("cuda:0"); L = a.maxlen
OUT = f"{R}/obsgap/out/{C.DS}{os.environ.get('RUNS_SFX','')}"; os.makedirs(OUT, exist_ok=True)
HX = int(os.environ.get("HX", "1"))  # 조기 종료·대표 지표의 이력 제외 방식. 0: 이력 포함 / 1: 최근 20개 제외(우리 규약) / 2: 학습 상호작용 전체 제외(S3-Rec full_sort_predict 규약)


class PFF(nn.Module):
    def __init__(s, h, p, gelu=False):
        super().__init__(); s.c1 = nn.Linear(h, h); s.c2 = nn.Linear(h, h); s.d1 = nn.Dropout(p); s.d2 = nn.Dropout(p); s.act = F.gelu if gelu else F.relu
    def forward(s, x): return s.d2(s.c2(s.act(s.d1(s.c1(x))))) + x


class SASRec(nn.Module):
    def __init__(s, N, h, nl, nh, p, L, s3=False):
        super().__init__(); s.s3 = s3; eps = 1e-12 if s3 else 1e-8
        s.item_emb = nn.Embedding(N + 1, h, padding_idx=0); s.pos_emb = nn.Embedding(L, h); s.drop = nn.Dropout(p)
        s.aln = nn.ModuleList([nn.LayerNorm(h, eps=eps) for _ in range(nl)])
        s.att = nn.ModuleList([nn.MultiheadAttention(h, nh, dropout=p, batch_first=True) for _ in range(nl)])
        s.fln = nn.ModuleList([nn.LayerNorm(h, eps=eps) for _ in range(nl)])
        s.ff = nn.ModuleList([PFF(h, p, gelu=s3) for _ in range(nl)])
        s.last = nn.LayerNorm(h, eps=eps)
        s.register_buffer("cm", ~torch.tril(torch.ones(L, L, dtype=torch.bool)))
        for n_, w in s.named_parameters():
            if w.dim() > 1:
                try: (nn.init.normal_(w, std=0.02) if s3 else nn.init.xavier_normal_(w))
                except Exception: pass

    def feats(s, x):
        B, T = x.shape
        h = s.item_emb(x) * (1.0 if s.s3 else s.item_emb.embedding_dim ** 0.5) + s.pos_emb(torch.arange(T, device=x.device))[None]
        h = s.drop(h); keep = (x != 0).unsqueeze(-1); h = h * keep
        for i in range(len(s.att)):
            q = s.aln[i](h); o, _ = s.att[i](q, h, h, attn_mask=s.cm[:T, :T], need_weights=False)
            h = q + o; h = s.ff[i](s.fln[i](h)) * keep
        return s.last(h)

    def logits(s, f): return f @ s.item_emb.weight[1:].T


inter, codes, _ = C.load(); N = len(codes); tr, vsel, vj, te = C.splits(inter, codes)
X, Y, U = [], [], []
for u, s in inter.items():
    p = [i + 1 for i in s[:-2]]; n = len(p); b = n
    while b > 1:
        a0 = 1 if b - L <= 1 else b - L // 2
        inp = p[max(0, b - 1 - L):b - 1]; tgt = p[a0:b]
        tg = [0] * (len(inp) - len(tgt)) + tgt
        X.append([0] * (L - len(inp)) + inp); Y.append([0] * (L - len(tg)) + tg); U.append(u); b = a0
X = torch.tensor(X); Y = torch.tensor(Y)
assert int((Y > 0).sum()) == len(tr), (int((Y > 0).sum()), len(tr))
useritems = {u: set(i + 1 for i in s[:-2]) for u, s in inter.items()}


def sample_neg():  # 원 구현 random_neq: 사용자 학습 아이템을 제외한 균등 표집, 목표 위치마다 1개
    Z = torch.zeros_like(Y); pos = (Y > 0).numpy()
    for w in range(len(X)):
        ex = useritems[U[w]]; k = int(pos[w].sum())
        out = []
        while len(out) < k:
            c = int(rng.integers(1, N + 1))
            if c not in ex: out.append(c)
        Z[w, torch.from_numpy(pos[w])] = torch.tensor(out)
    return Z


def enc(ex, split):  # 입력 = 사용자 이력 최근 L개(valid: s[:-2], test: s[:-1]; L=20이면 예시의 e[3][-20:]과 동일), 제외 대상 = 최근 20개(hist_of)
    seqs = [(inter[e[0]][:-2] if split == "valid" else inter[e[0]][:-1]) for e in ex]
    H = [[i + 1 for i in sq[-L:]] for sq in seqs]
    full = [C.hist_of(inter, e, split) for e in ex]
    return torch.tensor([[0] * (L - len(h)) + h for h in H]), np.array([e[2] for e in ex]), (full, seqs)


@torch.no_grad()
def evaluate(m, ex, split, hx=None):
    hx = HX if hx is None else hx
    m.eval(); x, y, (full, seqs) = enc(ex, split); hs, ns = [], []
    for i in range(0, len(ex), 1024):
        lg = m.logits(m.feats(x[i:i + 1024].to(dev))[:, -1])
        if hx == 1:
            for j, h in enumerate(full[i:i + 1024]): lg[j, torch.tensor(h, device=dev)] = -1e9  # 최근 20개 제외
        elif hx == 2:
            for j, h in enumerate(seqs[i:i + 1024]): lg[j, torch.tensor(h, device=dev)] = -1e9  # 학습 상호작용 전체 제외
        top = lg.topk(10, dim=1).indices.cpu().numpy()
        yy = y[i:i + 1024]; hit = top == yy[:, None]; r = hit.argmax(1); hh = hit.any(1)
        hs.append(hh.astype(np.float64)); ns.append(np.where(hh, 1.0 / np.log2(r + 2), 0.0))
    m.train(); return np.concatenate(hs), np.concatenate(ns)


m = SASRec(N, a.hid, a.layers, a.heads, a.drop, L, s3=a.s3rec).to(dev)
opt = torch.optim.Adam(m.parameters(), lr=a.lr, betas=(0.9, 0.999) if a.s3rec else (0.9, 0.98))
g = torch.Generator().manual_seed(a.seed)
best, best_ep, best_state, bad, t0 = -1, -1, None, 0, time.time()
for ep in range(a.epochs):
    Z = sample_neg(); perm = torch.randperm(len(X), generator=g); tot = 0.0
    for i in range(0, len(X), a.bs):
        idx = perm[i:i + a.bs]; x = X[idx].to(dev); y = Y[idx].to(dev); z = Z[idx].to(dev); msk = y > 0
        f = m.feats(x)[msk]
        sp = (f * m.item_emb(y[msk])).sum(-1); sn = (f * m.item_emb(z[msk])).sum(-1)
        loss = F.binary_cross_entropy_with_logits(sp, torch.ones_like(sp)) + F.binary_cross_entropy_with_logits(sn, torch.zeros_like(sn))
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    _, nv = evaluate(m, vsel, "valid"); sc = nv.mean()
    if sc > best: best, best_ep, bad = sc, ep, 0; best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
    else: bad += 1
    print(f"ep{ep} loss {tot / (len(X) / a.bs):.4f} vsel_ndcg10 {sc:.4f} best {best:.4f}@{best_ep} {time.time() - t0:.0f}s", flush=True)
    if bad >= a.patience: break
m.load_state_dict(best_state)
hp = {"loss": "bce_1neg", "s3rec_impl": a.s3rec, "hist_excluded": HX, "hid": a.hid, "drop": a.drop, "layers": a.layers, "heads": a.heads, "maxlen": L, "lr": a.lr, "bs": a.bs, "patience": a.patience}
hvs, nvs = evaluate(m, vsel, "valid")
arr, res = {}, {"ds": C.DS, "seed": a.seed, "hparams": hp, "best_ep": best_ep, "epochs_run": ep + 1, "sec": round(time.time() - t0),
                "vsel": {"hit10": round(hvs.mean(), 4), "ndcg10": round(nvs.mean(), 4)}}
for split, ex in (("vjudge", vj), ("test", te)):
    for hx in (0, 1, 2):  # 세 평가 규약을 모두 저장. 접미사 없는 키 = HX 환경변수 규약
        h, n = evaluate(m, ex, "valid" if split == "vjudge" else "test", hx); arr[f"sasrec_bce_{split}_hit_hx{hx}"], arr[f"sasrec_bce_{split}_ndcg_hx{hx}"] = h, n
        res[f"{split}_hx{hx}"] = {"hit10": round(h.mean(), 4), "ndcg10": round(n.mean(), 4), "n": len(ex)}
        if hx == HX: arr[f"sasrec_bce_{split}_hit"], arr[f"sasrec_bce_{split}_ndcg"] = h, n; res[split] = res[f"{split}_hx{hx}"]
np.savez(f"{OUT}/sasrec_bce_g{a.seed}{a.tag}.npz", **arr)
json.dump(res, open(f"{OUT}/sasrec_bce_g{a.seed}{a.tag}.json", "w"), indent=1); print(json.dumps(res))

# ---- q24 추가(sas24.py): 위는 obsgap/sasrec_bce.py 원문 그대로. 최고 epoch 가중치 저장 + 사례별 top-20 원자료(E20과 같은 이력 제외: 이전 상품 전체) ----
import hashlib
from collections import Counter
Q24 = "/data2/home/hklee/ETC/prefix_bridge/sasprop/joint/q24"; SD = f"{Q24}/sasrec/{C.DS}"; os.makedirs(SD, exist_ok=True)
ckp = f"{SD}/sasrec_g{a.seed}{a.tag}.pt"; torch.save({"m": best_state, "args": vars(a), "best_ep": best_ep}, ckp); ckh = hashlib.sha256(open(ckp, "rb").read()).hexdigest()
cnt24 = Counter((p[k], p[k + 1]) for s in inter.values() for p in [s[:-2]] for k in range(len(p) - 1))
TS24 = json.load(open(f"{C.GR}/data/{C.DS}/{C.DS}.inter_ts.json")); m.eval()
for split, ex in (("vjudge", vj), ("test", te)):
    cut = 2 if split == "vjudge" else 1; x, y, (full, seqs) = enc(ex, "valid" if split == "vjudge" else "test"); n = len(ex)
    REC = -np.ones((n, 20), np.int32); SCO = np.full((n, 20), np.nan, np.float32); RK = np.zeros(n, np.int32); FR = np.zeros(n, np.int32)
    el = np.array([e[2] not in set(sq) for e, sq in zip(ex, seqs)])
    with torch.no_grad():
        for i in range(0, n, 1024):
            lg = m.logits(m.feats(x[i:i + 1024].to(dev))[:, -1]).float()
            rows = torch.tensor([j for j, sq in enumerate(seqs[i:i + 1024]) for _ in sq], device=dev, dtype=torch.long); cols = torch.tensor([t for sq in seqs[i:i + 1024] for t in sq], device=dev, dtype=torch.long)
            lg[rows, cols] = float("-inf"); tv, ti = lg.topk(20, 1); REC[i:i + 1024] = ti.cpu().numpy(); SCO[i:i + 1024] = tv.cpu().numpy()
            yy = torch.tensor(y[i:i + 1024], device=dev, dtype=torch.long); gv = lg.gather(1, yy[:, None]); fr = (lg > gv).sum(1) + 1; fr[torch.isinf(gv[:, 0])] = 0; FR[i:i + 1024] = fr.cpu().numpy()
    RK = np.where((FR >= 1) & (FR <= 20), FR, 0); N10 = np.where((RK >= 1) & (RK <= 10), 1 / np.log2(RK.clip(min=1) + 1), 0).astype(np.float32)
    users = np.array([str(e[0]) for e in ex]); eid = np.array([f"{split}:{u}" for u in users])
    tst = np.array([TS24[e[0]][len(inter[e[0]]) - cut] for e in ex], np.int64); tsl = np.array([TS24[e[0]][len(inter[e[0]]) - cut - 1] for e in ex], np.int64)
    out = dict(dataset=C.DS, split=split, protocol_id="E20_fullcatalog_hx_all_prior", run_id=f"sasrec_g{a.seed}{a.tag}", model="SASRec", seed=a.seed, checkpoint_hash=ckh, beam=-1,
               user_id=users, example_id=eid, target_item_id=np.array([e[2] for e in ex], np.int32), last_history_item_id=np.array([e[3][-1] for e in ex], np.int32),
               history_length_items=np.array([len(e[3]) for e in ex], np.int32), history_length_items_full=np.array([len(sq) for sq in seqs], np.int32),
               train_pair_count=np.array([cnt24[(e[3][-1], e[2])] for e in ex], np.int32), target_eligible=el, exclusion_reason=np.where(el, "", "target_in_history"),
               recommended_item_ids=REC, recommended_scores=SCO, target_rank_within_saved_list=RK, full_rank=FR, R10=((RK >= 1) & (RK <= 10)).astype(np.float32), N10=N10,
               R20=((RK >= 1) & (RK <= 20)).astype(np.float32), last_history_timestamp=tsl, target_timestamp=tst, same_day_flag=(tsl // 86400) == (tst // 86400))
    od = f"{Q24}/cases/{C.DS}/{split}"; os.makedirs(od, exist_ok=True); base = f"{od}/SASRec__sasrec_g{a.seed}{a.tag}__full"
    np.savez_compressed(base + ".npz", **out)
    meta = {"dataset": C.DS, "split": split, "model": "SASRec", "seed": a.seed, "checkpoint": ckp, "checkpoint_hash": ckh, "n_eval": n, "n_target_in_history": int((~el).sum()),
            "example_ids_sha256": hashlib.sha256("\n".join(eid).encode()).hexdigest(), "best_ep": best_ep, "hparams": hp, "params": sum(p.numel() for p in m.parameters()),
            "score_def": "logit = feats·item_emb (전체 카탈로그, 이력 상품 -inf)", "R10": float(out["R10"].mean()), "N10": float(N10.mean()), "R20": float(out["R20"].mean())}
    json.dump(meta, open(base + ".json", "w"), indent=1, ensure_ascii=False); print("q24", split, "R10/N10", round(meta["R10"], 4), round(meta["N10"], 4), "정답-이력", meta["n_target_in_history"], flush=True)
print("Q24DONE", flush=True)
