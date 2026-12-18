"""Step 5 backend `tiger_orig`: TIGER seq2seq recommender (arXiv 2305.05065 Sec. 4; PREREG.md sec. 6).

Architecture: T5 from third_party/LETTER/LETTER-TIGER/ckpt/TIGER/config.json (4+4 layers, 6 heads x 64, d_model
128, d_ff 1024, ReLU, dropout 0.1, tied embeddings, no pre-trained weights) with the compact vocabulary of
tiger_orig_lib (PAD, EOS, 1024 code tokens, 2000 user tokens).
Training: batch 256, 200k steps, Adafactor (T5X defaults, tiger_orig_lib.make_adafactor), lr 0.01 for the first 10k
steps then 0.01*sqrt(10k/step); token-level cross entropy averaged over the 4 target tokens of the batch; no early
stopping. The sample stream is a sequence of per-epoch permutations (torch.Generator(seed)) cut into consecutive
batches of 256 (a batch may span two epochs).
Model selection (pre-registered, PREREG sec. 6 item 2): primary = final step (<out>/model); secondary = best
validation NDCG@10 under the primary inference (unconstrained beam 20) among the periodic validations
(<out>/model_best_val). Validation = items[-2] with history items[:-2] (last 20).
Early stopping (opt-in, cfg.early_stop = {patience: P}; DIAG_PLAN): stop after P consecutive validations without
a new best validation NDCG@10 (unconstrained); <out>/model = weights at the stop, model_best_val = best snapshot
(written atomically, with best_val.json = its step). hparams.user_tokens: false drops the user token (B3).
Resume: <out>/ckpt_latest.pt every ckpt_every steps (model, optimiser, sample-stream state, torch CPU/CUDA RNG).
Cold start: the excluded (unseen) items come from the tokenizer's index_report.json; they are removed from the
training part of every sequence (tiger_orig_lib.build_split), the constrained validation trie holds seen items only.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from genrec.common import LETTER_DIR, dump_json, log, parse_spec  # noqa: E402
from genrec.backends import tiger_orig_lib as T  # noqa: E402

CONFIG_JSON = os.path.join(LETTER_DIR, "LETTER-TIGER", "ckpt", "TIGER", "config.json")


def load_inputs(inp, user_tokens=True):
    with open(inp["inter"]) as f:
        inter = json.load(f)
    with open(inp["index"]) as f:
        codes_of = T.parse_index(json.load(f))
    with open(inp["meta"]) as f:
        umap = json.load(f)["user_id_map"]
    utok_of = {u: (T.user_hash_token(umap[u]) if user_tokens else None) for u in inter}
    unseen = set()
    if inp.get("tokenizer_report") and os.path.exists(inp["tokenizer_report"]):
        with open(inp["tokenizer_report"]) as f:
            unseen = set(json.load(f).get("excluded_items", []))
    return inter, codes_of, utok_of, unseen


def tensorize(examples, codes_of, device):
    x, lens = T.pad_inputs(examples, device)
    y = torch.tensor([T.item_tokens(codes_of[e[2]]) for e in examples], dtype=torch.long, device=device)
    return x, lens, y


@torch.no_grad()
def evaluate_split(model, x, lens, y_items, codes_of, trie_all, bs=256, K=20):
    """Recall/NDCG@5/10 for unconstrained and constrained beam search + teacher-forced loss."""
    model.eval()
    sid_of = {i: T.sid_str(c) for i, c in codes_of.items()}
    res = {}
    for name, trie in (("unconstrained", None), ("constrained", trie_all)):
        agg = {}
        for i in range(0, x.shape[0], bs):
            toks, _ = T.beam_search(model, x[i:i + bs], lens[i:i + bs], K=K, trie=trie)
            for r, row in enumerate(toks.tolist()):
                ranked = [T.tokens_to_sid_str(t) for t in row]
                for m, v in T.ndcg_hit(ranked, sid_of[y_items[i + r]], ks=(5, 10)).items():
                    agg[m] = agg.get(m, 0.0) + v
        res[name] = {m: v / x.shape[0] for m, v in agg.items()}
    return res


@torch.no_grad()
def eval_loss(model, x, lens, y, bs=1024):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, x.shape[0], bs):
        xb, lb, yb = x[i:i + bs], lens[i:i + bs], y[i:i + bs]
        L = int(lb.max())
        xb = xb[:, :L]
        attn = (torch.arange(L, device=xb.device)[None, :] < lb[:, None]).long()
        out = model(input_ids=xb, attention_mask=attn, labels=yb)
        tot += out.loss.item() * yb.numel()
        n += yb.numel()
    return tot / n


def is_val_step(step, val_every, schedule=None):
    """schedule: [[until_step, every], ..., [null, every]] e.g. [[40000, 2000], [null, 5000]] (DIAG_PLAN sec. 4)"""
    if not schedule:
        return step % val_every == 0
    for until, every in schedule:
        if until is None or step <= until:
            return step % every == 0
    return False


def save_atomic(model, path, meta):
    """write the HF model dir to <path>.tmp, then swap it in, so a reader never sees a half-written snapshot;
    <path>/best_val.json records the validation step the weights come from"""
    import shutil
    tmp = path + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    dump_json(meta, os.path.join(tmp, "best_val.json"))
    old = path + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.isdir(path):
        os.replace(path, old)
    os.replace(tmp, path)
    shutil.rmtree(old, ignore_errors=True)


def contiguous_samples(inter, codes_of, utok_of, max_his, drop, dev):
    """DIAG B8, GRID (snap-research/GRID src/data/loading/components/collate_functions.py
    collate_with_sid_causal_duplicate): every contiguous sub-sequence items[s:t+1] of the training part (>= 2 items)
    is a sample; target = items[t], history = items[s:t] (then the last max_his items, as in the paper). Duplicate
    inputs after truncation are kept (GRID keeps them too). GRID draws 512 sub-sequences at random from the pooled
    expansions of 32 users per batch; here the full expanded set is shuffled globally (batch 256)."""
    import numpy as np
    rows_x, rows_l, rows_y = [], [], []
    width = (1 if next(iter(utok_of.values())) is not None else 0) + 4 * max_his
    for u, seq in inter.items():
        tp = [i for i in seq[:-2] if i not in drop]
        n = len(tp)
        if n < 2:
            continue
        toks = np.array([T.item_tokens(codes_of[i]) for i in tp], dtype=np.int64)       # [n, 4]
        head = [] if utok_of[u] is None else [T.user_token(utok_of[u])]
        for t in range(1, n):
            for s0 in range(0, t):
                s1 = max(s0, t - max_his)
                body = toks[s1:t].reshape(-1)
                row = np.zeros(width, dtype=np.int64)
                row[:len(head)] = head
                row[len(head):len(head) + len(body)] = body
                rows_x.append(row)
                rows_l.append(len(head) + len(body))
                rows_y.append(toks[t])
    x = torch.from_numpy(np.stack(rows_x)).to(dev)
    lens = torch.tensor(rows_l, dtype=torch.long, device=dev)
    y = torch.from_numpy(np.stack(rows_y)).to(dev)
    log(f"contiguous sub-sequence samples: {x.shape[0]}")
    return x, lens, y


class Stream:
    def __init__(self, n, seed):
        self.n, self.gen = n, torch.Generator()
        self.gen.manual_seed(seed)
        self.perm, self.pos, self.epoch = torch.randperm(n, generator=self.gen), 0, 0

    def next(self, bs):
        parts, need = [], bs
        while need > 0:
            take = self.perm[self.pos:self.pos + need]
            parts.append(take)
            self.pos += len(take)
            need -= len(take)
            if self.pos >= self.n:
                self.perm, self.pos, self.epoch = torch.randperm(self.n, generator=self.gen), 0, self.epoch + 1
        return torch.cat(parts)

    def state(self):
        return {"gen": self.gen.get_state(), "perm": self.perm, "pos": self.pos, "epoch": self.epoch}

    def load(self, st):
        self.gen.set_state(st["gen"])
        self.perm, self.pos, self.epoch = st["perm"], st["pos"], st["epoch"]


def main():
    run(parse_spec())


def run(spec, stop_after=None):
    """stop_after (tests only): checkpoint and return once this many steps are done."""
    cfg, out = spec["cfg"], spec["out_dir"]
    hp = cfg["hparams"]
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = int(cfg["seed"])
    user_tokens = bool(hp.get("user_tokens", True))
    inter, codes_of, utok_of, unseen = load_inputs(spec["inputs"], user_tokens)
    dump_json({"user_tokens": user_tokens, "max_his_len": int(hp.get("max_his_len", 20))},
              os.path.join(out, "tiger_orig_meta.json"))   # read by eval_tiger_orig
    max_his = int(hp.get("max_his_len", 20))
    sample_mode = hp.get("train_samples", "prefix")
    train_ex = T.build_split(inter, codes_of, utok_of, "train", max_his, drop=unseen) \
        if sample_mode == "prefix" else None
    valid_ex = T.build_split(inter, codes_of, utok_of, "valid", max_his, drop=unseen)
    if cfg.get("valid_subsample"):
        valid_ex = valid_ex[:int(cfg["valid_subsample"])]
    if sample_mode == "prefix":
        x, lens, y = tensorize(train_ex, codes_of, dev)
    elif sample_mode == "contiguous":
        x, lens, y = contiguous_samples(inter, codes_of, utok_of, max_his, unseen, dev)
    else:
        raise ValueError(sample_mode)
    vx, vlens, vy = tensorize(valid_ex, codes_of, dev)
    v_items = [e[2] for e in valid_ex]
    trie = T.Trie([c for i, c in codes_of.items() if i not in unseen], dev)
    model = T.make_model(CONFIG_JSON, seed=seed, overrides=hp.get("model_overrides")).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = T.make_adafactor(model.parameters(), lr=T.rsqrt_lr(0, hp["lr"], hp["warmup_steps"]),
                           nosync=bool((cfg.get("speed") or {}).get("adafactor_nosync", False)))
    total, bs = int(hp["steps"]), int(hp["batch_size"])
    stream = Stream(x.shape[0], seed)
    ck = os.path.join(out, "ckpt_latest.pt")
    step, logs, best = 0, [], {"ndcg@10": -1.0, "step": None}
    es = cfg.get("early_stop") or {}          # opt-in: {patience: 4} -> stop after 4 non-improving validations
    patience, bad, stopped = int(es.get("patience", 0)), 0, None
    torch.manual_seed(seed)
    if cfg.get("resume", True) and os.path.exists(ck):
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        stream.load(st["stream"])
        torch.set_rng_state(st["rng_cpu"])
        torch.cuda.set_rng_state(st["rng_cuda"])
        step, logs, best = st["step"], st["logs"], st["best"]
        bad = st.get("bad", 0)
        log(f"resumed at step {step} from {ck}")
    log(f"tiger_orig recommender: seed {seed}, params {n_params}, train samples {x.shape[0]}, valid {vx.shape[0]}, "
        f"unseen {len(unseen)}, max input len {x.shape[1]}, hparams {hp}")
    log_every, val_every, ck_every = int(cfg.get("log_every", 1000)), int(cfg.get("val_every", 10000)), \
        int(cfg.get("ckpt_every", 5000))
    acc = torch.zeros((), device=dev, dtype=torch.float64)
    nacc, t0, t_last = 0, time.time(), time.time()
    model.train()
    while step < total:
        idx = stream.next(bs).to(dev)
        lb = lens[idx]
        L = int(lb.max())
        xb = x[idx, :L]
        attn = (torch.arange(L, device=dev)[None, :] < lb[:, None]).long()
        lr = T.rsqrt_lr(step, hp["lr"], hp["warmup_steps"])
        for g in opt.param_groups:
            g["lr"] = lr
        loss = model(input_ids=xb, attention_mask=attn, labels=y[idx]).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        acc += loss.detach().double()
        nacc += 1
        step += 1
        if step % log_every == 0 or step == total:
            now = time.time()
            rec = {"step": step, "lr": lr, "train_loss": (acc / nacc).item(), "epoch": stream.epoch,
                   "s_per_step": (now - t_last) / nacc}
            acc.zero_()
            nacc, t_last = 0, now
            if is_val_step(step, val_every, cfg.get("val_schedule")) or step == total:
                tv = time.time()
                rec["valid_loss"] = eval_loss(model, vx, vlens, vy)
                rec["valid"] = evaluate_split(model, vx, vlens, v_items, codes_of, trie)
                rec["valid_eval_s"] = round(time.time() - tv, 1)
                nd = rec["valid"]["unconstrained"]["ndcg@10"]
                if nd > best["ndcg@10"]:
                    best = {"ndcg@10": nd, "step": step}
                    save_atomic(model, os.path.join(out, "model_best_val"), {"step": step, "valid": rec["valid"],
                                                                             "valid_loss": rec["valid_loss"]})
                    bad = 0
                else:
                    bad += 1
                rec["non_improving_validations"] = bad
                if patience and bad >= patience:
                    stopped = step
                model.train()
                t_last = time.time()
            logs.append(rec)
            log(json.dumps(rec))
        if stopped:
            log(f"early stop at step {step}: {bad} validations without improvement (best step {best['step']})")
            break
        if (step % ck_every == 0 and step < total) or step == stop_after:
            tmp = ck + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "stream": stream.state(),
                        "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(), "step": step,
                        "logs": logs, "best": best, "bad": bad}, tmp)
            os.replace(tmp, ck)
            if step == stop_after:
                return
    model.save_pretrained(os.path.join(out, "model"))
    with open(os.path.join(out, "train_log.jsonl"), "w") as f:
        for r in logs:
            f.write(json.dumps(r) + "\n")
    dump_json({"n_params": n_params, "train_samples": int(x.shape[0]), "valid_samples": int(vx.shape[0]),
               "unseen_items": len(unseen), "steps": total, "steps_done": step,
               "early_stop": {"patience": patience, "stopped_at": stopped}, "user_tokens": user_tokens, "epochs_seen": stream.epoch, "best_val": best,
               "selection_primary": "final", "selection_secondary": "best validation NDCG@10 (unconstrained)",
               "wallclock_s_this_attempt": round(time.time() - t0, 1)}, os.path.join(out, "train_summary.json"))
    log("tiger_orig recommender done")


if __name__ == "__main__":
    main()
