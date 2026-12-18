"""Example of a swapped step-3 module: residual k-means SIDs (no training loop) + a de-duplication level.

Contract (genrec/steps.py): called as build(spec); reads spec["inputs"]["emb"] (and optionally "cf", "inter");
writes <spec["out_dir"]>/index.json in LETTER format {"<iid>": ["<a_x>", "<b_y>", ...]}.
Config (tokenizer section):  backend: genrec.examples.rq_kmeans_tokenizer:build, codebook: 64, levels: 3, seed: 0
"""
import json
import os
from collections import defaultdict

import numpy as np

PREFIX = "abcdefghij"


def build(spec):
    from sklearn.cluster import KMeans
    cfg = spec["cfg"]
    x = np.load(spec["inputs"]["emb"]).astype(np.float64)
    x = (x - x.mean(0)) / (x.std(0) + 1e-8)
    k, levels, seed = int(cfg.get("codebook", 64)), int(cfg.get("levels", 3)), int(cfg.get("seed", 0))
    codes = np.zeros((len(x), levels), dtype=int)
    res = x.copy()
    for l in range(levels):
        km = KMeans(n_clusters=min(k, len(x)), n_init=4, random_state=seed + l).fit(res)
        codes[:, l] = km.labels_
        res = res - km.cluster_centers_[km.labels_]
    seen = defaultdict(int)
    index = {}
    for i, c in enumerate(codes):
        key = tuple(c)
        dup = seen[key]
        seen[key] += 1
        index[str(i)] = [f"<{PREFIX[l]}_{int(v)}>" for l, v in enumerate(c)] + [f"<{PREFIX[levels]}_{dup}>"]
    with open(os.path.join(spec["out_dir"], "index.json"), "w") as f:
        json.dump(index, f)
