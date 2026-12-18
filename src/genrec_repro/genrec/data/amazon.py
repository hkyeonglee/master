"""Raw Amazon review data (2014 / 2018) -> standard format (step 0 backend `amazon`; V4 in VALIDATION.md).

Recipes (each re-implements the named script's semantics; differences are listed per function):
  lcrec  LC-Rec data_process/amazon18_data_process.py (+ utils.clean_text): the processing behind the released
         LETTER Instruments (LETTER issues #16/#30). Input: Ratings/<Cat>.csv (item,user,rating,time) and
         Metadata/meta_<Cat>.json.gz (2018 json lines).
         1 load ratings into a set  2 per-user time sort, drop repeated (user,item) keeping the earliest
         3 keep items with meta  4 iterative user/item k-core  5 per-user time sort + dedup again
         6 ids by first appearance while iterating users  7 item text: title, description (clean_text), brand,
         categories (joined until a '</span>' entry).
  p5     P5 preprocess/data_preprocess_amazon.ipynb (2014 reviews_<Cat>_5.json.gz, `eval` lines): rating > 0,
         per-user stable time sort (duplicates kept), filter_Kcore (incl. its remove-while-iterating behaviour),
         users shuffled with random.seed(2022), ids by first appearance (P5 is 1-based; we shift to 0-based).
  s3rec  S3-Rec data_process.py: as p5 but users in first-appearance order (no shuffle).
  p5/s3rec option extra_fields (e.g. [price]): copy these raw meta fields (str, "" when absent) into item.json.
         Not part of the original scripts; used by TIGER-orig (configs/v7) whose item text includes the price.

Ordering caveat (lcrec): the original keeps interactions in a Python set, so the user order, hence the user and item
ids and the order of equal-timestamp interactions, depend on PYTHONHASHSEED. `order: file` (default) replaces the set
by first-occurrence file order (deterministic); `order: set` reproduces the original set iteration for the current
PYTHONHASHSEED (recorded in meta.json).
"""
import collections
import gzip
import html
import json
import os
import random
import re
import urllib.request

from genrec.common import ROOT, sha256_file

URLS = {
    2018: {
        "ratings": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/{cat}.csv",
        "meta": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/{meta_dir}/meta_{cat}.json.gz",
    },
    2014: {
        "reviews5": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_{cat}_5.json.gz",
        "meta": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_{cat}.json.gz",
    },
}


# ------------------------------------------------------------------ text cleaning (LC-Rec / LETTER utils.clean_text)
def clean_text(raw_text):
    if isinstance(raw_text, list):
        new_raw_text = []
        for raw in raw_text:
            raw = html.unescape(raw)
            raw = re.sub(r'</?\w+[^>]*>', '', raw)
            raw = re.sub(r'["\n\r]*', '', raw)
            new_raw_text.append(raw.strip())
        cleaned_text = ' '.join(new_raw_text)
    else:
        if isinstance(raw_text, dict):
            cleaned_text = str(raw_text)[1:-1].strip()
        else:
            cleaned_text = raw_text.strip()
        cleaned_text = html.unescape(cleaned_text)
        cleaned_text = re.sub(r'</?\w+[^>]*>', '', cleaned_text)
        cleaned_text = re.sub(r'["\n\r]*', '', cleaned_text)
    index = -1
    while -index < len(cleaned_text) and cleaned_text[index] == '.':
        index -= 1
    index += 1
    if index == 0:
        cleaned_text = cleaned_text + '.'
    else:
        cleaned_text = cleaned_text[:index] + '.'
    if len(cleaned_text) >= 2000:
        cleaned_text = ''
    return cleaned_text


# ------------------------------------------------------------------ download (only when absent)
def fetch(url, path, log):
    if os.path.exists(path):
        log.append({"file": path, "downloaded": False, "sha256": sha256_file(path)})
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    log.append({"file": path, "url": url, "downloaded": True, "sha256": sha256_file(path)})
    return path


# ------------------------------------------------------------------ LC-Rec recipe (2018)
def _lcrec_meta(path, missing):
    items = {}
    with gzip.open(path, "r") as fp:
        for line in fp:
            data = json.loads(line)
            for k in ("title", "description", "brand", "category"):
                if k not in data:
                    missing[k] += 1   # the original indexes these keys directly (KeyError); we count and default
            categories = []
            for c in data.get("category", []):
                if "</span>" in c:
                    break
                categories.append(c.strip())
            items[data["asin"]] = {"title": clean_text(data.get("title", "")),
                                   "description": clean_text(data.get("description", "")),
                                   "brand": data.get("brand", "").replace("by\n", "").strip(),
                                   "categories": ",".join(categories).strip()}
    return items


def _in_order(inters):
    user2inters, out = collections.defaultdict(list), []
    for inter in inters:
        user2inters[inter[0]].append(inter)
    for user in user2inters:
        ui = user2inters[user]
        ui.sort(key=lambda d: d[3])
        seen = set()
        for inter in ui:
            if inter[1] in seen:
                continue
            seen.add(inter[1])
            out.append(inter)
    return out


def _kcore(inters, can_items, user_k, item_k):
    inters = [u for u in inters if u[1] in can_items]
    if not (user_k or item_k):
        return inters
    uc, ic = collections.Counter(u[0] for u in inters), collections.Counter(u[1] for u in inters)
    while True:
        users = {u for u, c in uc.items() if c >= user_k}
        items = {i for i, c in ic.items() if c >= item_k}
        if len(users) == len(uc) and len(items) == len(ic):
            return inters
        inters = [u for u in inters if u[0] in users and u[1] in items]
        uc, ic = collections.Counter(u[0] for u in inters), collections.Counter(u[1] for u in inters)


def lcrec(cfg, raw_dir, log):
    cat = cfg["category"]
    ratings = fetch(URLS[2018]["ratings"].format(cat=cat), os.path.join(raw_dir, "Ratings", f"{cat}.csv"), log)
    meta_dir = cfg.get("meta_dir", "metaFiles2")
    meta = fetch(URLS[2018]["meta"].format(cat=cat, meta_dir=meta_dir),
                 os.path.join(raw_dir, "Metadata", meta_dir, f"meta_{cat}.json.gz"), log)
    order = cfg.get("order", "file")
    rows = set() if order == "set" else {}
    bad = 0
    with open(ratings) as fp:
        for line in fp:
            try:
                item, user, rating, t = line.strip().split(",")
                key = (user, item, float(rating), int(t))
            except ValueError:
                bad += 1
                continue
            if order == "set":
                rows.add(key)
            else:
                rows.setdefault(key, None)
    missing = collections.Counter()
    meta_items = _lcrec_meta(meta, missing)
    inters = _in_order(list(rows))
    inters = _kcore(inters, meta_items, cfg.get("user_k", 5), cfg.get("item_k", 5))
    inters = _in_order(inters)
    user2index, item2index, seqs, ts = {}, {}, collections.defaultdict(list), collections.defaultdict(list)
    for user, item, _, t in inters:
        u = user2index.setdefault(user, len(user2index))
        i = item2index.setdefault(item, len(item2index))
        seqs[u].append(i)
        ts[u].append(t)
    item_json = {str(i): meta_items[a] for a, i in item2index.items()}
    stats = {"bad_rating_lines": bad, "meta_missing_keys": dict(missing), "raw_unique_rows": len(rows),
             "order": order, "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")}
    return seqs, ts, item_json, user2index, item2index, stats


# ------------------------------------------------------------------ P5 / S3-Rec recipes (2014 5-core)
def _eval_lines(path):
    with gzip.open(path, "r") as g:
        for l in g:
            yield eval(l)  # noqa: S307  (the original scripts parse the 2014 files with eval; trusted public data)


def _filter_kcore_p5(user_items, user_core, item_core):
    def check():
        uc, ic = collections.defaultdict(int), collections.defaultdict(int)
        for u, its in user_items.items():
            for i in its:
                uc[u] += 1
                ic[i] += 1
        ok = all(n >= user_core for n in uc.values()) and all(n >= item_core for n in ic.values())
        return uc, ic, ok
    uc, ic, ok = check()
    while not ok:
        for user, num in uc.items():
            if uc[user] < user_core:
                user_items.pop(user)
            else:
                for item in user_items[user]:      # remove-while-iterating, as in the original
                    if ic[item] < item_core:
                        user_items[user].remove(item)
        uc, ic, ok = check()
    return user_items


def p5_like(cfg, raw_dir, log, shuffle):
    cat = cfg["category"]
    rev = fetch(URLS[2014]["reviews5"].format(cat=cat), os.path.join(raw_dir, f"reviews_{cat}_5.json.gz"), log)
    meta = fetch(URLS[2014]["meta"].format(cat=cat), os.path.join(raw_dir, f"meta_{cat}.json.gz"), log)
    datas = [(r["reviewerID"], r["asin"], int(r["unixReviewTime"])) for r in _eval_lines(rev)
             if float(r["overall"]) > cfg.get("rating_score", 0.0)]
    user_seq = {}
    for user, item, t in datas:
        user_seq.setdefault(user, []).append((item, t))
    for user in user_seq:
        user_seq[user].sort(key=lambda x: x[1])
    times = {u: list(v) for u, v in user_seq.items()}
    user_items = {u: [i for i, _ in v] for u, v in user_seq.items()}
    user_items = _filter_kcore_p5(user_items, cfg.get("user_k", 5), cfg.get("item_k", 5))
    users = list(user_items.keys())
    if shuffle:
        rng = random.Random(cfg.get("shuffle_seed", 2022))
        rng.shuffle(users)
    user2index, item2index, seqs, ts = {}, {}, collections.defaultdict(list), collections.defaultdict(list)
    for user in users:
        u = user2index.setdefault(user, len(user2index))
        pool = list(times[user])
        for item in user_items[user]:
            i = item2index.setdefault(item, len(item2index))
            seqs[u].append(i)
            k = next(j for j, (it, _) in enumerate(pool) if it == item)   # timestamp of this occurrence
            ts[u].append(pool.pop(k)[1])
    meta_items = {}
    extra = list(cfg.get("extra_fields", []))   # default [] keeps the recipe output unchanged
    for info in _eval_lines(meta):
        if info["asin"] in item2index:
            cats = info.get("categories", [[]])
            meta_items[info["asin"]] = {"title": clean_text(info.get("title", "")),
                                        "description": clean_text(info.get("description", "")),
                                        "brand": info.get("brand", ""),
                                        "categories": ",".join(cats[0]) if cats else ""}
            for f in extra:   # optional raw fields (e.g. price for TIGER, arXiv 2305.05065 Sec. 4); "" when absent
                v = info.get(f, "")
                meta_items[info["asin"]][f] = "" if v is None else str(v)
    empty = {"title": "", "description": "", "brand": "", "categories": "", **{f: "" for f in extra}}
    item_json = {str(i): meta_items.get(a, empty) for a, i in item2index.items()}
    stats = {"reviews_kept": len(datas), "items_without_meta": sum(a not in meta_items for a in item2index),
             "user_shuffle_seed": cfg.get("shuffle_seed", 2022) if shuffle else None}
    return seqs, ts, item_json, user2index, item2index, stats


def convert(cfg, out_dir, name):
    recipe = cfg.get("recipe", "lcrec")
    raw_dir = cfg.get("raw_dir", f"data/raw/amazon{cfg.get('version', 2018)}")
    raw_dir = raw_dir if os.path.isabs(raw_dir) else os.path.join(ROOT, raw_dir)
    log = []
    if recipe == "lcrec":
        seqs, ts, item_json, u2i, i2i, stats = lcrec(cfg, raw_dir, log)
    elif recipe in ("p5", "s3rec"):
        seqs, ts, item_json, u2i, i2i, stats = p5_like(cfg, raw_dir, log, shuffle=recipe == "p5")
    else:
        raise ValueError(f"unknown recipe {recipe}")
    inter = {str(u): seqs[u] for u in range(len(u2i))}
    inter_ts = {str(u): ts[u] for u in range(len(u2i))}
    for fn, obj, ind in ((f"{name}.inter.json", inter, None), (f"{name}.item.json", item_json, None),
                         (f"{name}.inter_ts.json", inter_ts, None)):
        with open(os.path.join(out_dir, fn), "w") as f:
            json.dump(obj, f, indent=ind)
    meta = {"name": name, "source": f"Amazon {cfg.get('version')} {cfg['category']}", "recipe": recipe,
            "preprocessing": cfg, "raw_files": log, "stats": stats,
            "user_id_map": {str(v): k for k, v in u2i.items()}, "item_id_map": {str(v): k for k, v in i2i.items()},
            "n_users": len(u2i), "n_items": len(i2i)}
    with open(os.path.join(out_dir, f"{name}.meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return {"backend": "amazon", "recipe": recipe, "raw_files": log, "stats": stats}
