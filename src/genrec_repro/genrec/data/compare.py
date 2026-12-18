"""Compare a converted dataset with a reference in the standard format (V4: raw Amazon 2018 vs released Instruments).

    python -m genrec.data.compare --data_root data --ours InstrumentsRaw2018 --ref Instruments --out report.json

Item ids of the two datasets are unrelated, so items are matched by their cleaned text (title + description, then
+ brand/categories when available).  Reported: counts, item-match coverage, multiset equality of user sequences
(in mapped ids), order-only differences (same item multiset, different order) and whether such differences are
confined to equal-timestamp ties (needs our timestamps), first-appearance id property, and user-order agreement.
"""
import argparse
import collections
import json
import os


def load(root, name):
    d = os.path.join(root, name)
    inter = json.load(open(os.path.join(d, f"{name}.inter.json")))
    item = json.load(open(os.path.join(d, f"{name}.item.json")))
    tsp = os.path.join(d, f"{name}.inter_ts.json")
    ts = json.load(open(tsp)) if os.path.exists(tsp) else None
    return inter, item, ts


def text_key(v, full):
    k = (v.get("title", ""), v.get("description", ""))
    return k + (v.get("brand", ""), v.get("categories", "")) if full else k


def match_items(ours, ref):
    """ours iid -> ref iid by unique text keys (full key first, then title+description)."""
    mapping = {}
    for full in (True, False):
        r = collections.defaultdict(list)
        for i, v in ref.items():
            r[text_key(v, full)].append(i)
        o = collections.defaultdict(list)
        for i, v in ours.items():
            if i not in mapping:
                o[text_key(v, full)].append(i)
        used = set(mapping.values())
        for k, ois in o.items():
            ris = [x for x in r.get(k, []) if x not in used]
            if len(ois) == 1 and len(ris) == 1:
                mapping[ois[0]] = ris[0]
    return mapping


def first_appearance(inter):
    seen, order = set(), []
    for u in inter:
        for i in inter[u]:
            if i not in seen:
                seen.add(i)
                order.append(i)
    return order == list(range(len(order)))


def compare(root, ours_name, ref_name):
    oi, oit, ots = load(root, ours_name)
    ri, rit, _ = load(root, ref_name)
    rep = {"ours": {"users": len(oi), "items": len(oit), "interactions": sum(map(len, oi.values()))},
           "ref": {"users": len(ri), "items": len(rit), "interactions": sum(map(len, ri.values()))}}
    m = match_items(oit, rit)
    rep["item_match"] = {"matched": len(m), "ours_unmatched": len(oit) - len(m), "ref_unmatched": len(rit) - len(m)}
    mapped = {u: tuple(m.get(str(i), f"?{i}") for i in s) for u, s in oi.items()}
    ref_seqs = collections.Counter(tuple(str(i) for i in s) for s in ri.values())
    ours_seqs = collections.Counter(mapped.values())
    exact = sum((ours_seqs & ref_seqs).values())
    rep["sequences"] = {"identical_sequences": exact, "ours_only": sum((ours_seqs - ref_seqs).values()),
                        "ref_only": sum((ref_seqs - ours_seqs).values())}
    # order-only differences: same item multiset
    ref_by_set = collections.defaultdict(list)
    for s in (ref_seqs - ours_seqs).elements():
        ref_by_set[tuple(sorted(s))].append(s)
    order_only, tie_only = 0, 0
    for u, s in mapped.items():
        if ours_seqs[s] and ref_seqs[s]:
            continue
        cands = ref_by_set.get(tuple(sorted(s)))
        if not cands:
            continue
        r = cands.pop()
        order_only += 1
        if ots is not None and all(x is not None for x in ots[u]):
            t = ots[u]
            # every position where the two orders differ must lie inside a block of equal timestamps
            pos_ok = True
            for k, (a, b) in enumerate(zip(s, r)):
                if a != b:
                    j = s.index(b)
                    if t[j] != t[k]:
                        pos_ok = False
                        break
            tie_only += pos_ok
    rep["sequences"].update({"order_only_differences": order_only, "of_which_within_equal_timestamps": tie_only})
    rep["ids"] = {"ours_first_appearance": first_appearance(oi), "ref_first_appearance": first_appearance(ri),
                  "item_id_identical_after_match": sum(int(k) == int(v) for k, v in m.items())}
    # user order: does user k of ours map to user k of ref (same sequence)?
    ref_list = [tuple(str(i) for i in ri[u]) for u in ri]
    ours_list = [mapped[u] for u in oi]
    rep["users_same_position_same_sequence"] = sum(a == b for a, b in zip(ours_list, ref_list))
    if ots is not None:
        ties = sum(1 for u, t in ots.items() if len(set(t)) < len(t))
        rep["ours_users_with_equal_timestamps"] = ties
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = compare(a.data_root, a.ours, a.ref)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
