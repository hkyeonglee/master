"""Step 2: collaborative item embedding -> <out>/cf.pt
Format = LETTER RQ-VAE/ckpt/Instruments-32d-sasrec.pt: a float32 torch tensor [N, dim] whose row i is item id i
(SASRec row i+1; row 0 is SASRec's padding embedding and is skipped, cf. CF_ckpt_process.ipynb and issue #24).

backend:
  provided       copy a given file byte-identically after checking its shape
  sasrec_pmixer  train pmixer/SASRec.pytorch (pinned, unmodified main.py; BCE, 1 negative) on the train portion
                 items[:-2] of every user, then export item_emb rows 1..N
  zeros          [N, dim] zeros (only meaningful with alpha = 0, e.g. the TIGER preset, where the CF term is
                 multiplied by 0 inside RQ-VAE; main.py still requires a file with N rows)
"""
import json
import os
import random
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from genrec.common import SASREC_DIR, dump_json, log, parse_spec  # noqa: E402


def save_like_authors(matrix, path):
    import torch
    t = matrix.detach().clone().float().requires_grad_(True)  # authors' file: leaf tensor, requires_grad=True
    torch.save(t, path)


def write_pmixer_file(inter, path):
    """pmixer's data_partition keeps items[:-2] as train when len >= 4 (valid/test only feed its logging evaluator),
    and keeps everything as train when len < 4; so for short users we write items[:-2] ourselves. Users with an empty
    train portion are dropped; users are renumbered 1..U contiguously (pmixer samples uniformly in 1..U)."""
    users = []
    with open(path, "w") as f:
        try:
            ordered_users = sorted(inter, key=int)
        except ValueError:  # timestamped imports can retain original Amazon reviewer IDs
            ordered_users = sorted(inter)
        for u in ordered_users:
            seq = inter[u]
            rows = seq if len(seq) >= 4 else seq[:-2]
            if not rows:
                continue
            users.append(u)
            for i in rows:
                f.write(f"{len(users)} {i + 1}\n")
    return users


def main():
    spec = parse_spec()
    cfg, out, name = spec["cfg"], spec["out_dir"], spec["dataset"]
    os.makedirs(out, exist_ok=True)
    import torch
    from genrec.official_patches import limit_cuda_memory
    limit_cuda_memory()
    contract = None
    if cfg.get("behavior_contract"):
        from genrec.role_sid.behavior import load_contract
        contract, inter, _ = load_contract(cfg["behavior_contract"], spec["inputs"]["item"])
    else:
        with open(spec["inputs"]["inter"]) as f:
            inter = json.load(f)
    with open(spec["inputs"]["item"]) as f:
        n_items = len(json.load(f))
    dim = int(cfg.get("dim", 32))
    final = os.path.join(out, "cf.pt")
    be = cfg["backend"]
    if be == "provided":
        t = torch.load(cfg["path"])
        t = t.squeeze()
        if tuple(t.shape) != (n_items, dim):
            raise ValueError(f"{cfg['path']}: shape {tuple(t.shape)} != ({n_items}, {dim})")
        shutil.copyfile(cfg["path"], final)
    elif be == "zeros":
        save_like_authors(torch.zeros(n_items, dim), final)
    elif be == "sasrec_pmixer":
        sc = dict(cfg.get("sasrec", {}))
        seed = int(sc.pop("seed", 0))
        work = os.path.join(out, "sasrec")
        os.makedirs(os.path.join(work, "data"), exist_ok=True)
        if contract:
            from genrec.role_sid.cf_scope import write_train_file
            users = write_train_file(inter, os.path.join(work, "data", f"{name}.txt"))
            sc["maxlen"] = max(map(len, inter.values()))  # No old Train prefix is silently truncated away.
        else:
            users = write_pmixer_file(inter, os.path.join(work, "data", f"{name}.txt"))
            max_item = max(i for s in inter.values() for i in (s if len(s) >= 4 else s[:-2]))
            if max_item + 1 != n_items:
                raise ValueError("the largest item id never occurs in the SASRec file; pmixer would allocate too few rows")
        dump_json({"users_kept": len(users), "users_total": len(inter)}, os.path.join(work, "users.json"))
        argv = ["--dataset", name, "--train_dir", "genrec", "--hidden_units", str(dim), "--device", "cuda"]
        for k, v in sc.items():
            argv += [f"--{k}", str(v)]
        # seed every RNG the unmodified script uses (torch init, numpy for sampler seeds, python random in evaluate)
        import numpy as np
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        log(f"pmixer SASRec main.py {' '.join(argv)} (seed {seed})")
        from genrec.official_patches import run_official_script
        cwd = os.getcwd()
        try:
            if contract:
                from genrec.role_sid.cf_scope import train_only_pmixer
                log("strict behavior contract: all Train events; validation/test evaluation disabled")
                with train_only_pmixer(inter, users, n_items):
                    run_official_script(os.path.join(SASREC_DIR, "main.py"), argv, cwd=work)
            else:
                run_official_script(os.path.join(SASREC_DIR, "main.py"), argv, cwd=work)
        finally:
            os.chdir(cwd)
        ck_dir = os.path.join(work, f"{name}_genrec")
        cks = sorted(p for p in os.listdir(ck_dir) if p.endswith(".pth"))
        if len(cks) != 1:
            raise RuntimeError(f"expected one final state_dict in {ck_dir}, found {cks}")
        sd = torch.load(os.path.join(ck_dir, cks[0]), map_location="cpu")
        W = sd["item_emb.weight"]
        if W.shape[0] < n_items + 1:
            raise RuntimeError(f"item_emb has {W.shape[0]} rows < N+1={n_items + 1}")
        save_like_authors(W[1:n_items + 1], final)
        dump_json({"state_dict": cks[0], "rows_exported": [1, n_items], "argv": argv, "seed": seed,
                   "behavior_event_fingerprint": contract["event_fingerprint"] if contract else None,
                   "train_event_count": contract["unique_event_count"] if contract else None,
                   "heldout_evaluation": "disabled" if contract else "official logging only"},
                  os.path.join(out, "cf_export.json"))
    else:
        raise ValueError(f"unknown cf backend {be}")
    t = torch.load(final)
    assert tuple(t.squeeze().shape) == (n_items, dim) and torch.isfinite(t).all()
    log(f"wrote {final} shape={tuple(t.shape)}")


if __name__ == "__main__":
    main()
