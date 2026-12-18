"""Step 3: train the official LETTER RQ-VAE tokenizer (third_party/LETTER/RQ-VAE/main.py, unmodified).

Outputs <out>/ckpt/<official timestamp dir>/*.pth and <out>/tokenizer.json {"run_dir", "checkpoint", "alpha", "beta"}.

Resume (optional, cfg.resume): main.py has no resume. When a previous attempt died, we restart from the newest
official checkpoint (saved every eval_step epochs after epoch 2500, incl. optimizer state) by replacing
Trainer.fit with a copy of the official loop that starts at epoch+1. RNG streams then differ from an uninterrupted
run; every resume is recorded in tokenizer.json["resumed_from"].

Fast TIGER mode (preset tiger_fast, or cfg.skip_diversity: true; only allowed when beta == 0):
the official Trainer runs a size-constrained k-means (KMeansConstrained, n_jobs=10) on every codebook at the start
of every epoch (_train_epoch) and of every evaluation (_valid_epoch), only to produce cluster labels for LETTER's
diversity loss, and VectorQuantizer.forward then builds that loss (python `random` sampling + a 256-way softmax).
With beta == 0 the loss is multiplied by 0, so neither the value nor the gradient of the training loss depends on
it. We replace Trainer.constrained_km with a no-op and VectorQuantizer.diversity_loss_main_entry with a zero
scalar. Everything else (kmeans_init codebook initialisation via VectorQuantizer.constrained_km, Sinkhorn on the
last level, data order, optimiser, checkpoints) is the official code path. The skipped code consumes only the
numpy (k-means) and python `random` (diversity sampling) generators, never torch's, so training is expected to be
identical; tests/rqvae_fast_equiv.py checks this.
"""
import glob
import os
import re
import shutil
import sys
from time import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from genrec.common import LETTER_DIR, dump_json, load_json, log, parse_spec  # noqa: E402
from genrec import official_patches as P  # noqa: E402

RQ_DIR = os.path.join(LETTER_DIR, "RQ-VAE")
EPOCH_RE = re.compile(r"epoch_(\d+)_collision_([0-9.]+)_model\.pth$")


def latest_epoch_ckpt(ckpt_root):
    best = None
    for p in glob.glob(os.path.join(ckpt_root, "*", "epoch_*_collision_*_model.pth")):
        m = EPOCH_RE.search(os.path.basename(p))
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), p)
    return best


def install_resume(ckpt_path):
    import torch
    sys.path.insert(0, RQ_DIR)
    import trainer as T  # the module main.py imports via `from trainer import Trainer`
    run_dir = os.path.dirname(ckpt_path)
    _init = T.Trainer.__init__

    def __init__(self, args, model):
        _init(self, args, model)
        fresh = self.ckpt_dir
        self.ckpt_dir = run_dir
        if fresh != run_dir and os.path.isdir(fresh) and not os.listdir(fresh):
            os.rmdir(fresh)

    def fit(self, data):  # copy of the official Trainer.fit loop, starting after the restored epoch
        state = torch.load(ckpt_path, map_location="cpu")
        self.model.load_state_dict(state["state_dict"])
        for vq in self.model.rq.vq_layers:
            vq.initted = True  # codebooks come from the checkpoint; skip the k-means (re)initialisation
        self.optimizer.load_state_dict(state["optimizer"])
        self.best_loss = state["best_loss"]
        self.best_collision_rate = state["best_collision_rate"]
        start = state["epoch"] + 1
        log(f"resuming official RQ-VAE loop at epoch {start} from {ckpt_path}")
        cur_eval_step = 0
        for epoch_idx in range(start, self.epochs):
            training_start_time = time()
            train_loss, train_recon_loss, cf_loss, quant_loss = self._train_epoch(data, epoch_idx)
            training_end_time = time()
            self.logger.info(self._generate_train_loss_output(epoch_idx, training_start_time, training_end_time,
                                                              train_loss, train_recon_loss, cf_loss))
            if train_loss < self.best_loss:
                self.best_loss = train_loss
            if (epoch_idx + 1) % self.eval_step == 0:
                collision_rate = self._valid_epoch(data)
                if collision_rate < self.best_collision_rate:
                    self.best_collision_rate = collision_rate
                    cur_eval_step = 0
                    self._save_checkpoint(epoch_idx, collision_rate=collision_rate, ckpt_file=self.best_collision_ckpt)
                else:
                    cur_eval_step += 1
                self.logger.info(f"epoch {epoch_idx} evaluating collision_rate: {collision_rate:f}")
                if epoch_idx > 2500:
                    self._save_checkpoint(epoch_idx, collision_rate=collision_rate)
        return self.best_loss, self.best_collision_rate

    T.Trainer.__init__ = __init__
    T.Trainer.fit = fit


def install_tiger_fast():
    """Skip the beta-weighted diversity machinery (see module docstring). Caller must ensure beta == 0."""
    import torch
    if RQ_DIR not in sys.path:
        sys.path.insert(0, RQ_DIR)
    import trainer as T  # same module objects that main.py imports (`from trainer import Trainer`,
    import models.vq as V  # `from models.rqvae import RQVAE` -> models.vq)
    if getattr(T.Trainer.constrained_km, "_genrec_fast", False):
        return

    def constrained_km(self, data, n_clusters=10):  # per-epoch labels for the diversity loss only
        return None, None

    def diversity_loss_main_entry(self, x, x_q, indices, labels):
        return torch.zeros((), dtype=x_q.dtype, device=x_q.device)

    constrained_km._genrec_fast = True
    T.Trainer.constrained_km = constrained_km
    V.VectorQuantizer.diversity_loss_main_entry = diversity_loss_main_entry


def fast_mode(cfg, args):
    fast = cfg.get("preset") == "tiger_fast" or bool(cfg.get("skip_diversity", False))
    if fast and float(args.get("beta", 0.1)) != 0.0:  # main.py default beta is 0.1
        raise ValueError("tiger_fast / skip_diversity requires beta == 0")
    return fast


def to_argv(args):
    argv = []
    for k, v in args.items():
        if isinstance(v, (list, tuple)):
            argv += [f"--{k}", *[str(x) for x in v]]
        else:
            argv += [f"--{k}", str(v)]
    return argv


def select_checkpoint(run_dir, how, epochs):
    if how == "final":
        c = glob.glob(os.path.join(run_dir, f"epoch_{epochs - 1}_collision_*_model.pth"))
        if len(c) != 1:
            raise RuntimeError(f"final checkpoint epoch_{epochs - 1} not found in {run_dir} "
                               "(main.py saves epoch checkpoints only after epoch 2500; use best_collision)")
        return c[0]
    if how == "best_collision":
        return os.path.join(run_dir, "best_collision_model.pth")
    return os.path.join(run_dir, how)


def main():
    spec = parse_spec()
    cfg, out = spec["cfg"], spec["out_dir"]
    P.joblib_no_memmap()
    P.torch_load_full()
    P.limit_cuda_memory()
    ckpt_root = os.path.join(out, "ckpt")
    os.makedirs(ckpt_root, exist_ok=True)
    args = dict(cfg["args"])
    args.update({"data_path": spec["inputs"]["emb"], "cf_emb": spec["inputs"]["cf"], "ckpt_dir": ckpt_root,
                 "device": "cuda:0"})
    epochs = int(args.get("epochs", 20000))
    state_path = os.path.join(out, "tokenizer_state.json")
    state = load_json(state_path) if os.path.exists(state_path) else {"resumed_from": []}
    prev = latest_epoch_ckpt(ckpt_root)
    if prev and cfg.get("resume", True):
        install_resume(prev[1])
        state["resumed_from"].append(prev[1])
    else:
        # nothing resumable: archive partial attempts so exactly one run directory remains
        for d in os.listdir(ckpt_root):
            shutil.move(os.path.join(ckpt_root, d), os.path.join(out, f"failed_attempt_{d}"))
    if fast_mode(cfg, args):
        install_tiger_fast()
        state["fast_mode"] = "skip per-epoch constrained k-means labels and diversity loss (beta == 0)"
        log("tiger_fast: per-epoch constrained k-means and diversity loss skipped (beta == 0)")
    dump_json(state, state_path)
    argv = to_argv(args)
    log("official RQ-VAE/main.py " + " ".join(argv))
    t_start = time()
    cwd = os.getcwd()
    try:
        P.run_official_script(os.path.join(RQ_DIR, "main.py"), argv, cwd=out)
    finally:
        os.chdir(cwd)
    runs = [d for d in glob.glob(os.path.join(ckpt_root, "*")) if os.path.isdir(d)]
    if len(runs) != 1:
        raise RuntimeError(f"expected one run dir in {ckpt_root}: {runs}")
    ck = select_checkpoint(runs[0], cfg.get("checkpoint", "final"), epochs)
    if not os.path.isfile(ck):
        raise RuntimeError(f"missing {ck}")
    t_end = time()
    state.setdefault("wallclock_s", []).append(round(t_end - t_start, 1))
    state.update({"run_dir": runs[0], "checkpoint": os.path.basename(ck), "epochs": epochs,
                  "alpha": str(args.get("alpha")), "beta": str(args.get("beta"))})
    dump_json(state, os.path.join(out, "tokenizer.json"))
    log(f"tokenizer done: {ck}")


if __name__ == "__main__":
    main()
