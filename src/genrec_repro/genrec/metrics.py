"""Metrics for the extra evaluation report (pure python, unit-tested in tests/test_metrics.py).

official  : LETTER evaluate.py semantics -- a hit when the predicted SID string equals the target item's SID string
            (so every item sharing the target's SID counts as correct), ndcg with a single relevant item.
item-level: each predicted SID is expanded to the set of items carrying it; the order inside a colliding group is
            unknown, so metrics are the exact expectation under a uniformly random order within the group.
history-excluded: predicted SIDs (resp. items) that the user already interacted with (full history items[:-1])
            are removed before cutting at K.
"""
import math
from collections import defaultdict

KS = (1, 5, 10, 20)


def sort_official(preds, scores):
    pairs = sorted(zip(preds, scores), key=lambda x: x[1], reverse=True)  # same stable sort as evaluate.py
    return [p for p, _ in pairs]


def sid_metrics(ranked, target, ks=KS):
    out = {}
    for k in ks:
        r = ranked[:k]
        out[f"hit@{k}"] = 1.0 if target in r else 0.0
        out[f"ndcg@{k}"] = sum(1.0 / math.log2(i + 2) for i, p in enumerate(r) if p == target)
    return out


def expected_item_metrics(groups, target_item, ks=KS):
    """groups: ranked list of item lists. Exact expectation over random order inside each group."""
    pos = 0
    out = {f"{m}@{k}": 0.0 for k in ks for m in ("hit", "ndcg")}
    for g in groups:
        m = len(g)
        if m == 0:
            continue
        if target_item in g:
            for k in ks:
                slots = [p for p in range(pos, pos + m) if p < k]
                out[f"hit@{k}"] = len(slots) / m
                out[f"ndcg@{k}"] = sum(1.0 / math.log2(p + 2) for p in slots) / m
            return out
        pos += m
    return out


def sid_to_items(index):
    inv = defaultdict(list)
    for iid, codes in index.items():
        inv["".join(codes)].append(int(iid))
    return inv


def evaluate_records(records, index, inter, ks=KS):
    """records: dicts with uid, preds (list of SID strings), scores (list of floats). Returns aggregate report."""
    inv = sid_to_items(index)
    sid_of = {int(i): "".join(c) for i, c in index.items()}
    agg = defaultdict(lambda: defaultdict(float))
    n = 0
    target_in_history = 0
    target_collides = 0
    for r in records:
        seq = inter[str(r["uid"])]
        target, hist = seq[-1], seq[:-1]
        hist_set = set(hist)
        hist_sids = {sid_of[i] for i in hist}
        tsid = sid_of[target]
        ranked = sort_official(r["preds"], r["scores"])
        n += 1
        target_in_history += target in hist_set
        target_collides += len(inv[tsid]) > 1
        variants = {
            "official_sid": sid_metrics(ranked, tsid, ks),
            "sid_history_excluded": sid_metrics([p for p in ranked if p not in hist_sids], tsid, ks),
            "item_level": expected_item_metrics([inv.get(p, []) for p in ranked], target, ks),
            "item_level_history_excluded": expected_item_metrics(
                [[i for i in inv.get(p, []) if i not in hist_set] for p in ranked], target, ks),
        }
        for v, d in variants.items():
            for m, x in d.items():
                agg[v][m] += x
    report = {v: {m: x / n for m, x in sorted(d.items())} for v, d in agg.items()}
    report["counts"] = {"test_users": n, "target_in_history": target_in_history,
                        "target_sid_shared_by_other_items": target_collides}
    return report


def index_stats(index, reference=None):
    """Active codes per level, collisions; optional comparison with a reference index (e.g. the released one)."""
    levels = max(len(c) for c in index.values())
    active = [len({c[l] for c in index.values() if len(c) > l}) for l in range(levels)]
    full = defaultdict(int)
    for c in index.values():
        full["".join(c)] += 1
    prefixes = {}
    for l in range(1, levels + 1):
        prefixes[f"L1..L{l}"] = len({"".join(c[:l]) for c in index.values()})
    st = {"items": len(index), "levels": levels, "active_codes_per_level": active,
          "distinct_prefixes": prefixes, "unique_sids": len(full),
          "items_in_colliding_sids": sum(v for v in full.values() if v > 1),
          "collision_rate": (len(index) - len(full)) / len(index),
          "max_items_per_sid": max(full.values())}
    if reference is not None:
        common = set(index) & set(reference)
        st["vs_reference"] = {
            "items_compared": len(common),
            "identical_sid_items": sum(index[i] == reference[i] for i in common),
            "same_L1_items": sum(index[i][0] == reference[i][0] for i in common),
            "reference": index_stats(reference),
        }
    return st
