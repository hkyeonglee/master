"""Step 3 backend `tiger_orig_merge` (DIAG_PLAN sec. 4 stage A, ADVISOR_2 sec. 3): post-hoc merge of the level-3
codebook of a FIXED tiger_orig tokenizer. The 256 level-3 code vectors are clustered by k-means into K3 groups
(sklearn KMeans, n_init 10, random_state = cfg.seed; K3 = 1 puts every code in one group) and each item's c3 is
replaced by its group id; levels 1-2 are unchanged by construction. The 4th token is re-assigned with the paper rule
(tiger_rqvae.assign_fourth: rank within the new (c1,c2,c3) group, seen items first, ascending item id).
A group larger than 256 cannot be given a 4th token from the 256-token vocabulary: the step stops after writing
index_report.json. Cold-start excluded items are copied from the source report.
cfg: source_tokenizer (artifact dir of a tiger_orig tokenizer), k3, seed."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from genrec.common import dump_json, log, parse_spec, ROOT  # noqa: E402
from genrec.backends.tiger_rqvae import assign_fourth, code_stats, unseen_sharing  # noqa: E402


def main():
    spec = parse_spec()
    cfg, out = spec["cfg"], spec["out_dir"]
    src = cfg["source_tokenizer"] if os.path.isabs(cfg["source_tokenizer"]) else os.path.join(ROOT, cfg["source_tokenizer"])
    k3, seed = int(cfg["k3"]), int(cfg.get("seed", 42))
    rep_src = json.load(open(os.path.join(src, "index_report.json")))
    codes = np.load(os.path.join(src, "codes3.npy"))
    sd = torch.load(os.path.join(src, "model_final.pt"), map_location="cpu")
    W = sd["codebooks.2.weight"].numpy().astype(np.float64)
    if k3 == 1:
        group = np.zeros(len(W), dtype=np.int64)
    else:
        from sklearn.cluster import KMeans
        group = KMeans(n_clusters=k3, n_init=10, random_state=seed).fit(W).labels_.astype(np.int64)
    new = codes.copy()
    new[:, 2] = group[codes[:, 2]]
    excl = set(rep_src.get("excluded_items", []))
    seen = np.array([i not in excl for i in range(len(codes))])
    fourth, max_group = assign_fourth(new, seen)
    st = code_stats(new[seen], [256, 256, k3])
    sizes = np.bincount(np.unique(new[seen], axis=0, return_inverse=True)[1].ravel())
    report = {"source_tokenizer": src, "k3": k3, "seed": seed, "level3_group_of_code": group.tolist(),
              "excluded_items": sorted(excl), "trained_items": int(seen.sum()),
              "codes_on_trained_items": st, "codes_on_all_items": code_stats(new, [256, 256, k3]),
              "unseen_prefix_sharing": unseen_sharing(new, seen),
              "items_per_3prefix_seen": {"mean": float(sizes.mean()), "q90": float(np.quantile(sizes, .9)),
                                         "max": int(sizes.max()),
                                         "item_weighted_mean": float((sizes ** 2).sum() / sizes.sum())},
              "max_group_size_all": int(max_group), "group_le_256": bool(max_group <= 256)}
    dump_json(report, os.path.join(out, "index_report.json"))
    log(f"K3={k3}: active {st['active_codes_per_level']} unique 3-tuple rate {st['unique_3tuple_rate']:.4f} "
        f"max group {max_group} unseen sharing {report['unseen_prefix_sharing']}")
    if max_group > 256:
        raise SystemExit(f"STOP: (c1,c2,c3) group of {max_group} > 256 items; 4th token not representable")
    index = {str(i): [f"<a_{new[i, 0]}>", f"<b_{new[i, 1]}>", f"<c_{new[i, 2]}>", f"<d_{fourth[i]}>"]
             for i in range(len(new))}
    dump_json(index, os.path.join(out, "index.json"))


if __name__ == "__main__":
    main()
