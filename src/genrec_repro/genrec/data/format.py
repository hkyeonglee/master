"""Standard dataset format (data/<name>/) and the LETTER/P5 leave-one-out split rule.

Files:
  <name>.inter.json    {"<uid>": [iid, ...]}   chronological, ids are ints 0..N-1 (keys are str(uid))   [LETTER format]
  <name>.item.json     {"<iid>": {"title": str, "description": str, ...}}                               [LETTER format]
  <name>.inter_ts.json {"<uid>": [ts|null, ...]} aligned with inter.json (null when unknown)
  <name>.meta.json     provenance: source, preprocessing settings, id maps (new id -> original id, null if unknown)
Optional:
  <name>.index.json    released SIDs {"<iid>": ["<a_x>", "<b_y>", ...]} (never overwritten by our tokenizers)
"""
import json
import os

REQUIRED = ("inter", "item", "inter_ts", "meta")


def paths(data_root, name):
    d = os.path.join(data_root, name)
    return {
        "dir": d,
        "inter": os.path.join(d, f"{name}.inter.json"),
        "item": os.path.join(d, f"{name}.item.json"),
        "inter_ts": os.path.join(d, f"{name}.inter_ts.json"),
        "meta": os.path.join(d, f"{name}.meta.json"),
        "index": os.path.join(d, f"{name}.index.json"),
        "marker": os.path.join(d, "_PREPARED.json"),
    }


def load(data_root, name):
    p = paths(data_root, name)
    with open(p["inter"]) as f:
        inter = json.load(f)
    with open(p["item"]) as f:
        item = json.load(f)
    return inter, item


def validate(data_root, name, min_len=3):
    """Raise ValueError on any violation; return summary stats."""
    p = paths(data_root, name)
    for k in REQUIRED:
        if not os.path.isfile(p[k]):
            raise ValueError(f"missing {p[k]}")
    inter, item = load(data_root, name)
    with open(p["inter_ts"]) as f:
        ts = json.load(f)
    n_items = len(item)
    if sorted(int(k) for k in item) != list(range(n_items)):
        raise ValueError("item ids must be exactly 0..N-1")
    for k, v in item.items():
        if not isinstance(v, dict) or "title" not in v:
            raise ValueError(f"item {k} lacks a title field")
    if set(ts) != set(inter):
        raise ValueError("inter_ts users differ from inter users")
    n_inter, lens, seen = 0, [], set()
    for u, seq in inter.items():
        if len(seq) < min_len:
            raise ValueError(f"user {u} has {len(seq)} < {min_len} interactions (leave-one-out needs >= 3)")
        if len(ts[u]) != len(seq):
            raise ValueError(f"user {u}: inter_ts length mismatch")
        for i in seq:
            if not isinstance(i, int) or not (0 <= i < n_items):
                raise ValueError(f"user {u}: bad item id {i}")
            seen.add(i)
        t = [x for x in ts[u] if x is not None]
        if len(t) == len(seq) and any(a > b for a, b in zip(t, t[1:])):
            raise ValueError(f"user {u}: timestamps not non-decreasing")
        n_inter += len(seq)
        lens.append(len(seq))
    return {"users": len(inter), "items": n_items, "items_in_inter": len(seen), "interactions": n_inter,
            "min_len": min(lens), "max_len": max(lens), "avg_len": n_inter / len(lens)}


def split_user(seq, max_his_len=20):
    """LETTER-TIGER data.py rule. Returns (train_samples, valid_sample, test_sample); history truncated to max_his_len.
    train: for i in 1..len(items[:-2])-1, (items[:-2][:i][-L:], items[:-2][i]); valid: (items[:-2][-L:], items[-2]);
    test: (items[:-1][-L:], items[-1])."""
    def cut(h):
        return h[-max_his_len:] if max_his_len > 0 else h
    tr = seq[:-2]
    train = [(cut(tr[:i]), tr[i]) for i in range(1, len(tr))]
    return train, (cut(seq[:-2]), seq[-2]), (cut(seq[:-1]), seq[-1])


def train_portion(inter):
    """Interactions a CF model may see without touching valid/test targets: items[:-2] per user."""
    return {u: s[:-2] for u, s in inter.items()}
