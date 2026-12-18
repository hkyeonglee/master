"""Step 3 backend `tiger_orig`: RQ-VAE tokenizer of TIGER (arXiv 2305.05065 Sec. 3.1 and 4) + collision 4th token.

Paper settings (PREREG.md sec. 2 and 6):
  encoder 768 -> 512 -> 256 -> 128 -> 32 with ReLU between layers (no activation on the latent), decoder mirrored;
  3 residual levels x 256 codes of dim 32; beta = 0.25; k-means initialisation of every codebook on the FIRST
  training batch (level l on the residuals of level l-1); Adagrad lr 0.4; batch 1024; 20k epochs; final epoch used;
  no dead-code reset, no Sinkhorn, no diversity / CF losses; input = Sentence-T5 output as is (already L2-normalised,
  no further standardisation).
  Loss (paper Sec. 3.1): L = ||x - x_hat||^2 + sum_d ||sg[r_d] - e_d||^2 + beta ||r_d - sg[e_d]||^2, squared L2 norms
  per item (sum over dims), averaged over the batch. r_{d+1} = r_d - sg[e_d] (codebooks receive gradient only from
  their own codebook term; the encoder from the commitment terms and, via the straight-through estimator
  z + sg[z_hat - z], from the reconstruction) -- interpretation recorded in DEVIATIONS.md.
  Adagrad accumulator init 0.1, eps 1e-7 (TF/Keras/optax defaults; torch's 0 / 1e-10 would make the first update
  +-0.4 per weight) -- DEVIATIONS.md.
4th token (paper Sec. 4): items sharing (c1, c2, c3) get 0, 1, 2, ... in ascending item id; 0 when unique.
  Stops (raises, after writing the report) if a group has > 256 items. Code usage gate (PREREG sec. 6 item 6):
  every level must use >= 80% of its 256 codes, otherwise the step fails after writing the report.
Reused code: MLPLayers from third_party/LETTER/RQ-VAE/models/layers.py (xavier-normal init, imported unmodified).

Cold start (cfg.cold_start = {seed, frac}; genrec/coldstart.py select_unseen): the RQ-VAE is trained on the other items only; codes are
then computed for every item; 4th tokens are assigned among the trained (seen) items first and the excluded items
get the following numbers of their (c1,c2,c3) group (ascending item id).

Execution modes (identical computation; tests/tiger_rqvae_equiv.py checks bitwise equality):
  reference  torch DataLoader(shuffle=True, generator) over CPU tensors, per-step .item() logging
  fast       whole data set on the GPU, the same torch.randperm(generator) order, losses accumulated on the GPU
Resumable: <out>/ckpt_latest.pt every ckpt_every epochs (model, optimizer, generator state, epoch, logs).
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from genrec.common import LETTER_DIR, dump_json, log, parse_spec  # noqa: E402

RQ_DIR = os.path.join(LETTER_DIR, "RQ-VAE")


def mlp_layers():
    if RQ_DIR not in sys.path:
        sys.path.insert(0, RQ_DIR)
    from models.layers import MLPLayers  # LETTER RQ-VAE, unmodified
    return MLPLayers


class TigerRQVAE(nn.Module):
    def __init__(self, in_dim=768, layers=(512, 256, 128), e_dim=32, levels=3, n_codes=256, beta=0.25,
                 codebook_sizes=None,
                 reduction="sum", residual="sg", mlp_init="xavier_normal", kmeans="sklearn"):
        super().__init__()
        self.kmeans = kmeans         # "sklearn" (KMeans n_init 10) | "lloyd" (GenRec modules/kmeans.py: random
        #                              init from the batch, Lloyd iterations until the centroid shift < 1e-10)
        self.residual = residual     # r_{d+1} = r_d - sg[e_d] ("sg"), r_d - e_d ("literal"), or LETTER/SoundStream
        #                              straight-through r_d - (r_d + sg[e_d - r_d]) ("st")
        self.reduction = reduction   # "sum": squared L2 norms (paper formula); "mean": per-element mean (F.mse_loss)
        MLPLayers = mlp_layers()
        enc = [in_dim, *layers, e_dim]
        if mlp_init == "xavier_normal":      # LETTER MLPLayers (default of this backend)
            self.encoder = MLPLayers(layers=enc, dropout=0.0, bn=False)
            self.decoder = MLPLayers(layers=enc[::-1], dropout=0.0, bn=False)
        elif mlp_init == "torch_default":    # plain nn.Linear default init with bias, ReLU between (GenRec T1)
            self.encoder, self.decoder = plain_mlp(enc), plain_mlp(enc[::-1])
        else:
            raise ValueError(mlp_init)
        sizes = list(codebook_sizes) if codebook_sizes else [n_codes] * levels   # e.g. [256, 256, K3] (DIAG_PLAN A)
        self.codebooks = nn.ModuleList([nn.Embedding(k, e_dim) for k in sizes])
        for cb in self.codebooks:
            cb.weight.data.zero_()          # filled by the first-batch k-means
        self.register_buffer("initted", torch.tensor(False))
        self.beta = beta

    @staticmethod
    def nearest(r, w):
        d = (r ** 2).sum(1, keepdim=True) + (w ** 2).sum(1)[None, :] - 2 * r @ w.t()
        return d.argmin(1)

    @torch.no_grad()
    def kmeans_init(self, x, seed):
        r = self.encoder(x)
        for cb in self.codebooks:
            if self.kmeans == "lloyd":
                cb.weight.data.copy_(lloyd_kmeans(r, cb.num_embeddings))
            else:
                from sklearn.cluster import KMeans
                km = KMeans(n_clusters=cb.num_embeddings, n_init=10, random_state=seed).fit(r.double().cpu().numpy())
                cb.weight.data.copy_(torch.from_numpy(km.cluster_centers_).to(cb.weight))
            r = r - cb.weight[self.nearest(r, cb.weight)]
        self.initted.fill_(True)

    def forward(self, x):
        z = self.encoder(x)
        r = z
        zq = torch.zeros_like(z)
        quant = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        codes = []
        for cb in self.codebooks:
            idx = self.nearest(r, cb.weight)
            e = cb(idx)
            quant = quant + self._red((r.detach() - e) ** 2) + self.beta * self._red((r - e.detach()) ** 2)
            if self.residual == "st":
                e_st = r + (e - r).detach()
                zq = zq + e_st
                r = r - e_st
            else:
                zq = zq + e
                r = r - (e.detach() if self.residual == "sg" else e)
            codes.append(idx)
        x_hat = self.decoder(zq if self.residual == "st" else z + (zq - z).detach())
        recon = self._red((x - x_hat) ** 2)
        return recon, quant, torch.stack(codes, 1)

    def _red(self, sq):
        return sq.sum(1) if self.reduction == "sum" else sq.mean(1)

    @torch.no_grad()
    def encode(self, x, bs=4096):
        out = []
        for i in range(0, x.shape[0], bs):
            r = self.encoder(x[i:i + bs])
            cs = []
            for cb in self.codebooks:
                idx = self.nearest(r, cb.weight)
                r = r - cb.weight[idx]
                cs.append(idx)
            out.append(torch.stack(cs, 1))
        return torch.cat(out)


def code_stats(codes, n_codes=256):
    """n_codes: int or per-level list of codebook sizes"""
    codes = np.asarray(codes)
    active = [int(len(np.unique(codes[:, l]))) for l in range(codes.shape[1])]
    groups = {}
    for i, c in enumerate(map(tuple, codes)):
        groups.setdefault(c, []).append(i)
    sizes = np.array([len(v) for v in groups.values()])
    return {"items": int(len(codes)), "active_codes_per_level": active,
            "usage_per_level": [a / (n_codes[l] if isinstance(n_codes, (list, tuple)) else n_codes)
                                for l, a in enumerate(active)],
            "unique_3tuples": int(len(groups)), "unique_3tuple_rate": len(groups) / len(codes),
            "items_in_colliding_3tuples": int(sizes[sizes > 1].sum()),
            "max_group_size": int(sizes.max()),
            "group_size_hist": {str(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))}}


def plain_mlp(dims):
    mods = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        mods.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            mods.append(nn.ReLU())
    return nn.Sequential(*mods)


@torch.no_grad()
def lloyd_kmeans(x, k, stop=1e-10):
    """GenRec genrec/modules/kmeans.py Kmeans.run: k random rows (np.random.choice, no replacement) as centroids,
    Lloyd updates, an empty cluster takes a random row, stop when every centroid moves < stop."""
    c = x[torch.from_numpy(np.random.choice(x.shape[0], k, replace=False)).to(x.device)].clone()
    while True:
        old = c.clone()
        a = ((x[:, None, :] - c[None, :, :]) ** 2).sum(2).argmin(1)
        for j in range(k):
            m = a == j
            c[j] = x[m].mean(0) if m.any() else x[torch.randint(0, x.shape[0], (1,)).item()]
        if (c - old).norm(dim=1).max() < stop:
            return c


def health_key(st, min_usage=0.8):
    """GenRec rqvae_trainer.health_selection_key: usage-qualified checkpoints first, then lower raw 3-tuple
    collision rate, then higher minimum usage."""
    usage, coll = min(st["usage_per_level"]), 1.0 - st["unique_3tuple_rate"]
    return (1, -coll, usage) if usage >= min_usage else (0, usage, -coll)


def sizes_of(hp):
    return list(hp.get("codebook_sizes") or [hp["n_codes"]] * hp["levels"])


def unseen_sharing(codes3, seen):
    """fraction of unseen (excluded) items whose 1/2/3-token prefix is carried by at least one seen item"""
    if seen.all():
        return None
    out = {}
    for l in (1, 2, 3):
        pre = {tuple(c[:l]) for c in codes3[seen]}
        un = [tuple(c[:l]) in pre for c in codes3[~seen]]
        out[f"L1..L{l}"] = float(np.mean(un))
    return out


def normalize_input(emb, ids, how):
    """none | center | standardize (per-dimension statistics of the training items only)."""
    emb = emb.astype(np.float64)
    if how == "none":
        return emb
    mu = emb[ids].mean(0)
    if how == "center":
        return emb - mu
    if how == "standardize":
        return (emb - mu) / emb[ids].std(0)
    raise ValueError(how)


def assign_fourth(codes, seen_mask):
    """codes [N, 3]. 4th token: rank within the (c1,c2,c3) group, seen items first, each in ascending item id."""
    fourth = np.zeros(len(codes), dtype=np.int64)
    groups = {}
    for i in range(len(codes)):
        if seen_mask[i]:
            groups.setdefault(tuple(codes[i]), []).append(i)
    for i in range(len(codes)):
        if not seen_mask[i]:
            groups.setdefault(tuple(codes[i]), []).append(i)
    for g in groups.values():
        for r, i in enumerate(g):
            fourth[i] = r
    return fourth, max(len(g) for g in groups.values())


def train(cfg, emb, out, mode="fast", max_epochs=None, log_fn=log, train_ids=None):
    hp = cfg["hparams"]
    seed = int(hp.get("seed", 42))
    epochs = int(hp["epochs"]) if max_epochs is None else int(max_epochs)
    dev = torch.device("cuda:0")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ids = np.arange(len(emb)) if train_ids is None else np.asarray(train_ids)
    emb = normalize_input(emb, ids, hp.get("input_norm", "none"))
    X_all = torch.from_numpy(emb.astype(np.float32))
    X = X_all[ids]
    model = TigerRQVAE(in_dim=X.shape[1], layers=tuple(hp["layers"]), e_dim=hp["e_dim"], levels=hp["levels"],
                       n_codes=hp["n_codes"], beta=hp["beta"], codebook_sizes=sizes_of(hp), reduction=hp.get("reduction", "sum"),
                       residual=hp.get("residual", "sg"), mlp_init=hp.get("mlp_init", "xavier_normal"),
                       kmeans=hp.get("kmeans", "sklearn")).to(dev)
    if hp.get("optimizer", "adagrad") == "adagrad":
        opt = torch.optim.Adagrad(model.parameters(), lr=hp["lr"], initial_accumulator_value=hp["adagrad_init_acc"],
                                  eps=hp["adagrad_eps"], weight_decay=0.0)
    elif hp["optimizer"] == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp.get("weight_decay", 0.0))
    else:
        raise ValueError(hp["optimizer"])
    gen = torch.Generator()
    gen.manual_seed(seed)
    ckpt_path = os.path.join(out, "ckpt_latest.pt")
    start, logs, best_health = 0, [], None
    if cfg.get("resume", True) and os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        gen.set_state(st["gen"])
        start, logs = st["epoch"] + 1, st["logs"]
        best_health = st.get("best_health")
        log_fn(f"resumed at epoch {start} from {ckpt_path}")
    bs = int(hp["batch_size"])
    n = X.shape[0]
    Xg = X.to(dev)
    log_every, eval_every, ckpt_every = int(cfg.get("log_every", 100)), int(cfg.get("eval_every", 1000)), \
        int(cfg.get("ckpt_every", 1000))
    loader = None
    if mode == "reference":
        from torch.utils.data import DataLoader, Sampler, TensorDataset

        class PermSampler(Sampler):   # one torch.randperm(n, generator) per epoch (torch's RandomSampler draws an
            def __iter__(self):       # extra empty-remainder permutation and DataLoader(generator=) a base seed)
                return iter(torch.randperm(n, generator=gen).tolist())

            def __len__(self):
                return n
        loader = DataLoader(TensorDataset(X, torch.arange(n)), batch_size=bs, sampler=PermSampler())
    per_step = []
    t0 = time.time()
    for ep in range(start, epochs):
        model.train()
        acc = torch.zeros(3, device=dev, dtype=torch.float64)
        if mode == "reference":
            batches = ((xb.to(dev), None) for xb, _ in loader)
        else:
            perm = torch.randperm(n, generator=gen).to(dev)
            batches = ((Xg[perm[i:i + bs]], None) for i in range(0, n, bs))
        for xb, _ in batches:
            if not bool(model.initted):
                model.kmeans_init(xb, seed)
                log_fn(f"k-means initialisation on the first training batch ({xb.shape[0]} items)")
            recon, quant, _ = model(xb)
            loss = (recon + quant).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if hp.get("grad_clip"):        # GenRec T1: torch.nn.utils.clip_grad_norm_(params, 1.0); not in the paper
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(hp["grad_clip"]))
            opt.step()
            if mode == "reference":
                per_step.append((loss.item(), recon.mean().item(), quant.mean().item()))
            acc += torch.stack([loss.detach(), recon.mean().detach(), quant.mean().detach()]).double()
        health_ep = hp.get("select") == "best_health" and (ep + 1) % int(hp.get("health_every", 50)) == 0
        if (ep + 1) % log_every == 0 or ep == epochs - 1 or mode == "reference" or health_ep:
            nb = (n + bs - 1) // bs
            a = (acc / nb).tolist()
            rec = {"epoch": ep, "loss": a[0], "recon": a[1], "quant": a[2], "elapsed_s": round(time.time() - t0, 1)}
            if (ep + 1) % eval_every == 0 or ep == epochs - 1:
                model.eval()
                st = code_stats(model.encode(Xg).cpu().numpy(), sizes_of(hp))
                rec.update({k: st[k] for k in ("active_codes_per_level", "unique_3tuple_rate", "max_group_size")})
            if hp.get("select") == "best_health" and ((ep + 1) % int(hp.get("health_every", 50)) == 0):
                model.eval()
                hs = code_stats(model.encode(Xg).cpu().numpy(), sizes_of(hp))
                key = health_key(hs, float(hp.get("min_usage", 0.8)))
                rec["health"] = {"usage": hs["usage_per_level"], "raw_collision": 1 - hs["unique_3tuple_rate"]}
                if best_health is None or tuple(key) > tuple(best_health["key"]):
                    best_health = {"key": list(key), "epoch": ep, "stats": rec["health"]}
                    torch.save(model.state_dict(), os.path.join(out, "best_health.pt"))
                model.train()
            logs.append(rec)
            if mode != "reference" or (ep + 1) % log_every == 0:
                log_fn(json.dumps(rec))
        if mode == "fast" and ((ep + 1) % ckpt_every == 0 or ep == epochs - 1):
            tmp = ckpt_path + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "epoch": ep,
                        "logs": logs, "best_health": best_health}, tmp)
            os.replace(tmp, ckpt_path)
    if best_health is not None:
        dump_json(best_health, os.path.join(out, "best_health.json"))
    return model, logs, per_step


def main():
    spec = parse_spec()
    cfg, out = spec["cfg"], spec["out_dir"]
    hp = cfg["hparams"]
    emb = np.load(spec["inputs"]["emb"])
    N = len(emb)
    excl = set()
    if cfg.get("cold_start"):
        from genrec.coldstart import select_unseen
        with open(spec["inputs"]["inter"]) as f:
            inter = json.load(f)
        cs = cfg["cold_start"]
        excl = set(select_unseen(inter, int(cs["seed"]), float(cs.get("frac", 0.05))))
    seen = np.array([i not in excl for i in range(N)])
    train_ids = np.nonzero(seen)[0]
    norms = np.linalg.norm(emb, axis=1)
    log(f"tiger_orig RQ-VAE: items {N} (train {len(train_ids)}, excluded {len(excl)}), emb dim {emb.shape[1]}, "
        f"L2 norm range [{norms.min():.4f}, {norms.max():.4f}], hparams {hp}")
    t0 = time.time()
    model, logs, _ = train(cfg, emb, out, mode=cfg.get("mode", "fast"), train_ids=train_ids)
    selected = {"rule": "final epoch"}
    if hp.get("select") == "best_health":   # GenRec T1: checkpoint chosen by tokenizer health (not the paper's)
        model.load_state_dict(torch.load(os.path.join(out, "best_health.pt"), map_location="cuda:0"))
        selected = {"rule": "best_health (usage >= min_usage, then lowest raw collision)",
                    **json.load(open(os.path.join(out, "best_health.json")))}
    model.eval()
    dev = torch.device("cuda:0")
    embn = normalize_input(emb, train_ids, hp.get("input_norm", "none"))
    codes3 = model.encode(torch.from_numpy(embn.astype(np.float32)).to(dev)).cpu().numpy()
    torch.save(model.state_dict(), os.path.join(out, "model_final.pt"))
    np.save(os.path.join(out, "codes3.npy"), codes3)
    stats_seen = code_stats(codes3[seen], sizes_of(hp))
    fourth, max_group = assign_fourth(codes3, seen)
    index = {str(i): [f"<a_{codes3[i, 0]}>", f"<b_{codes3[i, 1]}>", f"<c_{codes3[i, 2]}>", f"<d_{fourth[i]}>"]
             for i in range(N)}
    gate = float(cfg.get("usage_gate", 0.8))
    report = {"trained_items": int(seen.sum()), "excluded_items": sorted(excl),
              "codes_on_trained_items": stats_seen, "codes_on_all_items": code_stats(codes3, sizes_of(hp)),
              "codebook_sizes": sizes_of(hp), "unseen_prefix_sharing": unseen_sharing(codes3, seen),
              "max_group_size_all": int(max_group), "fourth_token_rule": "rank in (c1,c2,c3) group, seen first, "
              "ascending item id; 0 when unique", "usage_gate": gate,
              "usage_gate_passed": all(u >= gate for u in stats_seen["usage_per_level"]),
              "group_le_256": bool(max_group <= 256), "train_log_last": logs[-1] if logs else None,
              "wallclock_s": round(time.time() - t0, 1), "selected_checkpoint": selected,
              "n_params": int(sum(p.numel() for p in model.parameters()))}
    with open(os.path.join(out, "train_log.jsonl"), "w") as f:
        for r in logs:
            f.write(json.dumps(r) + "\n")
    dump_json(report, os.path.join(out, "index_report.json"))
    log(f"codes (trained items): active {stats_seen['active_codes_per_level']} unique 3-tuple rate "
        f"{stats_seen['unique_3tuple_rate']:.4f} max group {stats_seen['max_group_size']}; max group (all) {max_group}")
    if max_group > 256:   # the 4th token has 256 values (vocabulary 4 x 256)
        raise SystemExit(f"STOP: a (c1,c2,c3) group has {max_group} > 256 items (paper 4th token "
                         "cannot be assigned); see index_report.json")
    if not report["usage_gate_passed"]:
        raise SystemExit(f"STOP: code usage {stats_seen['usage_per_level']} below the {gate:.0%} gate "
                         "(PREREG sec. 6 item 6); see index_report.json")
    dump_json(index, os.path.join(out, "index.json"))


if __name__ == "__main__":
    main()
