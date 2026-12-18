"""Step 0 backends: raw/released data -> standard format in data/<name>/.

Each backend has the signature  backend(cfg: dict, out_dir: str, name: str) -> dict(provenance)
and must write <name>.inter.json, <name>.item.json, <name>.inter_ts.json, <name>.meta.json into out_dir.
Register new backends in BACKENDS or pass "package.module:function" as prepare.backend.
"""
import json
import os
import random
import shutil

from genrec.common import LETTER_DIR, ROOT, git_blob_sha1, git_head, git_ls_tree_blob, sha256_file


def _write(obj, path, indent=None):
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)


def released_letter(cfg, out_dir, name):
    """Import the authors' released files byte-identically (inter/item and, when present, index), verify each copy
    against the blob id stored in the pinned GitHub clone, and add inter_ts (all null: the released files carry no
    timestamps) and meta.json."""
    src_name = cfg.get("source_name", name)
    rel_dir = cfg.get("source_dir", f"data/{src_name}")          # relative to third_party/LETTER
    src = os.path.join(LETTER_DIR, rel_dir)
    copied = {}
    for suffix in (".inter.json", ".item.json", ".index.json"):
        s = os.path.join(src, src_name + suffix)
        if not os.path.isfile(s):
            if suffix == ".index.json":
                continue
            raise FileNotFoundError(s)
        d = os.path.join(out_dir, name + suffix)
        shutil.copyfile(s, d)
        blob = git_ls_tree_blob(LETTER_DIR, os.path.join(rel_dir, src_name + suffix))
        got = git_blob_sha1(d)
        if blob is None or got != blob:
            raise RuntimeError(f"{d}: git blob {got} != GitHub HEAD blob {blob}")
        copied[name + suffix] = {"source": os.path.relpath(s, ROOT), "git_blob_sha1": got, "sha256": sha256_file(d)}
    with open(os.path.join(out_dir, name + ".inter.json")) as f:
        inter = json.load(f)
    with open(os.path.join(out_dir, name + ".item.json")) as f:
        item = json.load(f)
    _write({u: [None] * len(s) for u, s in inter.items()}, os.path.join(out_dir, name + ".inter_ts.json"))
    meta = {
        "name": name,
        "source": "released LETTER files",
        "letter_repo": git_head(LETTER_DIR),
        "files": copied,
        "preprocessing": {
            "note": "Released by the LETTER authors; timestamps and original ids are not shipped, so inter_ts is null "
                    "and id maps are unknown. Instruments = Amazon 2018 Musical_Instruments via LC-Rec processing "
                    "(LETTER issues #16/#30); Beauty = Amazon 2014 (issue #30, P5 code); Yelp: undocumented.",
        },
        "user_id_map": None,
        "item_id_map": None,
        "n_users": len(inter),
        "n_items": len(item),
    }
    _write(meta, os.path.join(out_dir, name + ".meta.json"), indent=2)
    return {"backend": "released_letter", "files": copied}


def standard(cfg, out_dir, name):
    """Data already in the standard format (e.g. converted by an external script): copy from cfg['source_dir']."""
    src = cfg["source_dir"]
    src = src if os.path.isabs(src) else os.path.join(ROOT, src)
    for suffix in (".inter.json", ".item.json", ".inter_ts.json", ".meta.json", ".index.json"):
        s = os.path.join(src, name + suffix)
        if os.path.isfile(s):
            shutil.copyfile(s, os.path.join(out_dir, name + suffix))
    return {"backend": "standard", "source_dir": src}


def synthetic(cfg, out_dir, name):
    """Tiny dataset with learnable structure for smoke tests: items belong to topics; each user mostly walks inside
    one topic in id order (so next-item prediction is learnable)."""
    rng = random.Random(cfg.get("seed", 0))
    n_items, n_users = cfg.get("n_items", 600), cfg.get("n_users", 200)
    n_topics = cfg.get("n_topics", 12)
    words = ["guitar", "drum", "piano", "cable", "string", "pedal", "amp", "mic", "stand", "case", "pick", "strap",
             "bow", "reed", "tuner", "capo"]
    item = {}
    topic_items = {t: [] for t in range(n_topics)}
    for i in range(n_items):
        t = i % n_topics
        topic_items[t].append(i)
        w = words[t % len(words)]
        item[str(i)] = {"title": f"{w} model {i}", "description": f"A {w} accessory number {i} in topic {t}."}
    inter, ts = {}, {}
    for u in range(n_users):
        t = rng.randrange(n_topics)
        L = rng.randint(cfg.get("min_len", 5), cfg.get("max_len", 12))
        pool = topic_items[t]
        start = rng.randrange(len(pool))
        seq = []
        for k in range(L):
            if rng.random() < 0.8:
                seq.append(pool[(start + k) % len(pool)])
            else:
                seq.append(rng.randrange(n_items))
        # no repeats inside a user (like the LC-Rec processing)
        dedup = list(dict.fromkeys(seq))
        while len(dedup) < 5:
            dedup.append(rng.randrange(n_items))
            dedup = list(dict.fromkeys(dedup))
        inter[str(u)] = dedup
        t0 = 1_500_000_000 + rng.randrange(10 ** 6)
        ts[str(u)] = [t0 + 86400 * k for k in range(len(dedup))]
    _write(inter, os.path.join(out_dir, name + ".inter.json"))
    _write(item, os.path.join(out_dir, name + ".item.json"))
    _write(ts, os.path.join(out_dir, name + ".inter_ts.json"))
    _write({"name": name, "source": "synthetic", "preprocessing": cfg, "user_id_map": None, "item_id_map": None},
           os.path.join(out_dir, name + ".meta.json"), indent=2)
    return {"backend": "synthetic"}


def amazon(cfg, out_dir, name):
    """Raw Amazon review/meta -> standard format (genrec/data/amazon.py). Config keys:
        version: 2014 | 2018;  category: e.g. Musical_Instruments;  raw_dir: data/raw/amazon<version>/
        recipe: lcrec (2018 ratings csv + meta; produced the released Instruments) | p5 | s3rec (2014 5-core)
        user_k, item_k: 5, 5;  order (lcrec): file | set;  meta_dir (lcrec): metaFiles2 | metaFiles
    Raw files are downloaded into raw_dir only when absent."""
    from genrec.data import amazon as amz
    return amz.convert(cfg, out_dir, name)


BACKENDS = {"released_letter": released_letter, "standard": standard, "synthetic": synthetic, "amazon": amazon}
