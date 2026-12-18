"""Step 6 backend `tiger_orig` (configs/v7; PREREG.md sec. 6, 7).

Main reproduction (no unseen items):
  conditions = {final, best_val} x {unconstrained, constrained}; beam 20, 20 returned, history = last 20 items.
  PRIMARY = final / unconstrained: invalid IDs (no item carries the SID) stay in the ranking and count as misses
  (paper Sec. 4.5). Official-style numbers use LETTER-TIGER evaluate.py get_topk_results / get_metrics_results
  (imported unmodified, all_items=None so invalid IDs are NOT filtered) -> results_official.json.
  extra_report.json per condition: metrics @1/5/10/20 (genrec.metrics.evaluate_records: official_sid,
  sid_history_excluded), invalid-ID rate among the top-K for K = 1..20 (paper Fig. 6), the subset of test pairs
  whose target is not on the same day as the last history item, and a recomputation check.
  predictions.jsonl = primary condition (v5 format + uid); predictions_<ckpt>_<inference>.jsonl for the others.

Cold start (tokenizer index_report.json has excluded_items; PREREG sec. 4, 6, 7):
  test inputs: unseen items removed from the history (primary) / original history (secondary);
  inference: unconstrained beam 20 (primary) / trie of seen SIDs + (c1,c2,c3,0) of unseen items (secondary).
  Retrieval rule (paper Sec. 4.3; C2): walk the beams in score order; a beam whose 4 tokens equal a seen item's SID
  adds that item; then the unseen items whose (c1,c2,c3) equal the beam's first 3 tokens are added in ascending
  item id while the number of unseen items in the list is < cap(eps, K) (floor and ceil variants); stop at K items.
  eps in {0, .1, ..., .5}, K in {1, 5, 10, 20}; queries = test users whose target is unseen (primary), all test
  users and seen-target users (secondary). Semantic_KNN: cosine in the Sentence-T5 space, query = last history
  item (primary) or history mean, candidates = all items (primary) or unseen items only, history items excluded.
  cold_queries_<inputs>_<inference>.jsonl keeps, per query, the raw beam SIDs/scores and the retrieved top-10 and
  top-20 item ids for every eps (floor and ceil), so the sec. 7 prefix-sharing analysis needs no rerun.
"""
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from genrec.common import LETTER_DIR, dump_json, log, parse_spec  # noqa: E402
from genrec import metrics as M  # noqa: E402
from genrec.backends import tiger_orig_lib as T  # noqa: E402
from genrec.backends.rec_tiger_orig import load_inputs  # noqa: E402

EPS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
KS = (1, 5, 10, 20)


def letter_evaluate():
    p = os.path.join(LETTER_DIR, "LETTER-TIGER", "evaluate.py")
    spec = importlib.util.spec_from_file_location("letter_tiger_evaluate", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model(path, dev):
    from transformers import T5ForConditionalGeneration
    m = T5ForConditionalGeneration.from_pretrained(path).to(dev)
    m.eval()
    return m


def run_beams(model, examples, trie, dev, bs=256, K=20):
    x, lens = T.pad_inputs(examples, dev)
    toks, scs = [], []
    for i in range(0, x.shape[0], bs):
        t, s = T.beam_search(model, x[i:i + bs], lens[i:i + bs], K=K, trie=trie)
        toks += t.tolist()
        scs += s.tolist()
    return toks, scs


def hist_str(hist, codes_of):
    return "".join(T.sid_str(codes_of[i]) for i in hist)


# ------------------------------------------------------------------------------------------------ main mode
def main_mode(spec, cfg, out, dev, inter, codes_of, utok_of):
    E = letter_evaluate()
    max_his = int(cfg.get("max_his_len", 20))
    test = T.build_split(inter, codes_of, utok_of, "test", max_his)
    valid_sids = {T.sid_str(c) for c in codes_of.values()}
    trie = T.Trie(list(codes_of.values()), dev)
    with open(spec["inputs"]["inter_ts"]) as f:
        ts = json.load(f)
    same_day = {u: (ts[u][-1] is not None and ts[u][-1] == ts[u][-2]) for u in inter}
    rec_dir = spec["inputs"]["rec_dir"]
    ckpts = {"final": os.path.join(rec_dir, "model"), "best_val": os.path.join(rec_dir, "model_best_val")}
    ckpts = {k: v for k, v in ckpts.items() if k in cfg.get("checkpoints", ["final", "best_val"])}
    metrics = "hit@1,hit@5,hit@10,ndcg@5,ndcg@10".split(",")
    report, official_primary = {"conditions": {}}, None
    for cname, cpath in ckpts.items():
        if not os.path.isdir(cpath):
            log(f"skip {cname}: {cpath} missing")
            continue
        model = load_model(cpath, dev)
        for inf in ("unconstrained", "constrained"):
            t0 = time.time()
            toks, scs = run_beams(model, test, trie if inf == "constrained" else None, dev,
                                  bs=int(cfg.get("test_batch_size", 256)), K=int(cfg.get("num_beams", 20)))
            K = len(toks[0])
            preds_flat, scores_flat, targets, records = [], [], [], []
            for e, tk, sc in zip(test, toks, scs):
                preds = [T.tokens_to_sid_str(t) for t in tk]
                preds_flat += preds
                scores_flat += sc
                targets.append(T.sid_str(codes_of[e[2]]))
                records.append({"history": hist_str(e[3], codes_of), "target": targets[-1], "preds": preds,
                                "scores": sc, "uid": e[0], "user_token": utok_of[e[0]]})
            rows = E.get_topk_results(preds_flat, list(scores_flat), targets, K, all_items=None)
            off = E.get_metrics_results(rows, metrics)
            off = {m: v / len(test) for m, v in off.items()}
            for r, row in zip(records, rows):
                r["official_row"] = row
            ext = M.evaluate_records(records, {str(i): [f"<{T.LEVEL_CH[l]}_{c}>" for l, c in enumerate(cs)]
                                               for i, cs in codes_of.items()}, inter)
            check = {m: abs(ext["official_sid"][m] - v) < 1e-9 for m, v in off.items()}
            inv = [float(np.mean([sum(p not in valid_sids for p in r["preds"][:k]) / k for r in records]))
                   for k in range(1, K + 1)]
            sub = [r for r in records if not same_day[r["uid"]]]
            ext_sub = M.evaluate_records(sub, {str(i): [f"<{T.LEVEL_CH[l]}_{c}>" for l, c in enumerate(cs)]
                                               for i, cs in codes_of.items()}, inter) if sub else None
            key = f"{cname}_{inf}"
            report["conditions"][key] = {
                "official": off, "official_sid": ext["official_sid"], "sid_history_excluded":
                ext["sid_history_excluded"], "counts": ext["counts"], "official_check_passed": all(check.values()),
                "invalid_rate_topk": {str(k + 1): v for k, v in enumerate(inv)},
                "users_with_invalid_in_top10": float(np.mean([any(p not in valid_sids for p in r["preds"][:10])
                                                              for r in records])),
                "non_same_day_subset": {"users": len(sub), "official_sid": ext_sub and ext_sub["official_sid"],
                                        "sid_history_excluded": ext_sub and ext_sub["sid_history_excluded"]},
                "seconds": round(time.time() - t0, 1)}
            fn = "predictions.jsonl" if key == "final_unconstrained" else f"predictions_{key}.jsonl"
            with open(os.path.join(out, fn), "w") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            log(f"[{key}] {off} invalid@10 {inv[9]:.4f} check {all(check.values())} ({time.time() - t0:.0f}s)")
            if key == "final_unconstrained":
                official_primary = off
        del model
    report["primary"] = "final_unconstrained"
    report["best_val_snapshot"] = read_best_meta(rec_dir)
    report["same_day_test_pairs"] = int(sum(same_day.values()))
    report["index_stats"] = M.index_stats({str(i): [f"<{T.LEVEL_CH[l]}_{c}>" for l, c in enumerate(cs)]
                                           for i, cs in codes_of.items()})
    report["official_check_passed"] = all(c["official_check_passed"] for c in report["conditions"].values())
    dump_json(report, os.path.join(out, "extra_report.json"))
    dump_json({"condition": "final checkpoint, unconstrained beam 20 (invalid IDs = misses)",
               "mean_results": official_primary if official_primary is not None else
               report["conditions"].get("best_val_unconstrained", {}).get("official")}, os.path.join(out, "results_official.json"))
    if not report["official_check_passed"]:
        raise RuntimeError("recomputed metrics differ from LETTER evaluate.py output")


# ------------------------------------------------------------------------------------------------ cold start
def cap(eps, k, how):
    v = eps * k
    return int(math.floor(v + 1e-9)) if how == "floor" else int(math.ceil(v - 1e-9))


def retrieve(beam_codes, sid2seen, prefix2unseen, eps, k, how):
    """beam_codes: list of 4-tuples (None entries for invalid tokens), score order. Returns item ids (<= k)."""
    out, n_un, c = [], 0, cap(eps, k, how)
    used = set()
    for bc in beam_codes:
        if len(out) >= k:
            break
        if None in bc[:3]:
            continue
        s = sid2seen.get(tuple(bc))
        if s is not None and s not in used:
            out.append(s)
            used.add(s)
        for u in prefix2unseen.get(tuple(bc[:3]), ()):
            if len(out) >= k or n_un >= c:
                break
            if u not in used:
                out.append(u)
                used.add(u)
                n_un += 1
    return out[:k]


def tok_codes(tk):
    cs = []
    for l, t in enumerate(tk):
        c = int(t) - T.OFF - T.CB * l
        cs.append(c if 0 <= c < T.CB else None)
    return tuple(cs)


@torch.no_grad()
def semantic_knn(test, is_un, embn, unseen_arr, dev, bs=1024, ks=KS):
    KS = ks  # noqa: N806
    topn = max(KS)
    """cosine top-20 in the Sentence-T5 space; history items excluded; ties broken by item id (stable sort)."""
    E = torch.from_numpy(embn).to(dev)
    U = torch.from_numpy(unseen_arr).to(dev)
    knn = {}
    for qname in ("last", "mean"):
        for cand in ("all", "unseen"):
            hits = {k: [] for k in KS}
            for i in range(0, len(test), bs):
                chunk = test[i:i + bs]
                if qname == "last":
                    q = E[torch.tensor([e[3][-1] for e in chunk], device=dev)]
                else:
                    q = torch.stack([E[torch.tensor(e[3], device=dev)].mean(0) for e in chunk])
                s = q @ E.t()
                for r, e in enumerate(chunk):
                    s[r, torch.tensor(sorted(set(e[3])), device=dev)] = float("-inf")
                if cand == "unseen":
                    s = s[:, U]
                top = torch.sort(s, dim=1, descending=True, stable=True).indices[:, :topn]
                if cand == "unseen":
                    top = U[top]
                top = top.tolist()
                for r, e in enumerate(chunk):
                    for k in KS:
                        hits[k].append(float(e[2] in top[r][:k]))
            knn[f"query_{qname}_cand_{cand}"] = {
                "unseen_queries": {f"recall@{k}": float(np.mean([h for h, u in zip(hits[k], is_un) if u]))
                                   for k in KS},
                "all_queries": {f"recall@{k}": float(np.mean(hits[k])) for k in KS}}
    return knn


def read_best_meta(rec_dir):
    p = os.path.join(rec_dir, "model_best_val", "best_val.json")
    if os.path.exists(p):
        return json.load(open(p))
    p = os.path.join(rec_dir, "train_summary.json")   # runs before best_val.json existed
    return json.load(open(p)).get("best_val") if os.path.exists(p) else None


def cold_mode(spec, cfg, out, dev, inter, codes_of, utok_of, unseen):
    EPS_ = tuple(float(e) for e in cfg.get("cold_eps", EPS))
    KS_ = tuple(int(k) for k in cfg.get("cold_ks", KS))
    ck_name = cfg.get("cold_checkpoint", "model")       # "model" (final / stop) or "model_best_val"
    max_his = int(cfg.get("max_his_len", 20))
    seen_items = [i for i in codes_of if i not in unseen]
    sid2seen = {codes_of[i]: i for i in seen_items}
    prefix2unseen = {}
    for i in sorted(unseen):
        prefix2unseen.setdefault(codes_of[i][:3], []).append(i)
    share = {}
    for i in unseen:
        c = codes_of[i]
        share[i] = [sum(codes_of[s][:l] == c[:l] for s in seen_items) for l in (1, 2, 3)]
    emb = np.load(spec["inputs"]["emb"]).astype(np.float32)
    embn = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    unseen_arr = np.array(sorted(unseen))
    trie_cold = T.Trie([codes_of[i] for i in seen_items] + [codes_of[i][:3] + (0,) for i in unseen], dev)
    model = load_model(os.path.join(spec["inputs"]["rec_dir"], ck_name), dev)
    report = {"unseen_items": len(unseen), "unseen_prefix_sharing": {
        f"L1..L{l + 1}": {"share_any_seen": float(np.mean([share[i][l] > 0 for i in unseen])),
                          "mean_seen_sharing": float(np.mean([share[i][l] for i in unseen]))} for l in range(3)},
        "conditions": {}, "checkpoint": ck_name, "eps": EPS_, "ks": KS_,
        "num_beams": int(cfg.get("num_beams", 20)),
        "best_val_snapshot": read_best_meta(spec["inputs"]["rec_dir"]) if ck_name == "model_best_val" else None}
    for inputs in ("removed", "original"):
        test = T.build_split(inter, codes_of, utok_of, "test", max_his, drop=unseen,
                             drop_inputs=(inputs == "removed"))
        is_un = [e[2] in unseen for e in test]
        # Semantic_KNN (the same queries), batched on the GPU
        knn = semantic_knn(test, is_un, embn, unseen_arr, dev, ks=KS_)
        for inf in ("unconstrained", "constrained"):
            t0 = time.time()
            toks, scs = run_beams(model, test, trie_cold if inf == "constrained" else None, dev,
                                  bs=int(cfg.get("test_batch_size", 256)), K=int(cfg.get("num_beams", 20)))
            res = {how: {str(eps): {} for eps in EPS_} for how in ("floor", "ceil")}
            acc = {(how, eps, k, grp): [] for how in ("floor", "ceil") for eps in EPS_ for k in KS_
                   for grp in ("unseen", "seen", "all")}
            path = os.path.join(out, f"cold_queries_{inputs}_{inf}.jsonl")
            with open(path, "w") as f:
                for e, un, tk, sc in zip(test, is_un, toks, scs):
                    bcs = [tok_codes(t) for t in tk]
                    retrieved = {}
                    for how in ("floor", "ceil"):
                        for eps in EPS_:
                            for k in KS_:
                                lst = retrieve(bcs, sid2seen, prefix2unseen, eps, k, how)
                                hit = float(e[2] in lst)
                                acc[(how, eps, k, "all")].append(hit)
                                acc[(how, eps, k, "unseen" if un else "seen")].append(hit)
                                if k in (10, 20, 50):
                                    retrieved[f"{how}_eps{eps}_K{k}"] = lst
                    rec = {"uid": e[0], "target": e[2], "target_unseen": un, "history_items": e[3],
                           "beam_sids": [T.tokens_to_sid_str(t) for t in tk], "beam_scores": sc,
                           "retrieved": retrieved}
                    if un:
                        rec["target_codes"] = list(codes_of[e[2]])
                        rec["seen_sharing_L1_L2_L3"] = share[e[2]]
                    f.write(json.dumps(rec) + "\n")
            for (how, eps, k, grp), v in acc.items():
                res[how][str(eps)].setdefault(grp, {})[f"recall@{k}"] = float(np.mean(v)) if v else None
            eps0 = res["floor"]["0.0"]["unseen"]
            report["conditions"][f"inputs_{inputs}_{inf}"] = {
                "queries": {"all": len(test), "unseen_target": int(sum(is_un))},
                "tiger": res, "semantic_knn": knn,
                "check_eps0_unseen_recall_is_0": all((eps0[f"recall@{k}"] or 0.0) == 0.0 for k in KS_),
                "seconds": round(time.time() - t0, 1)}
            log(f"[cold {inputs}/{inf}] unseen R@10 eps.1 floor {res['floor']['0.1']['unseen']['recall@10']:.4f} "
                f"KNN {knn['query_last_cand_all']['unseen_queries']['recall@10']:.4f} ({time.time() - t0:.0f}s)")
    report["primary"] = "inputs_removed_unconstrained, eps 0.1, K 10, unseen-target queries"
    dump_json(report, os.path.join(out, "extra_report.json"))
    pr = report["conditions"]["inputs_removed_unconstrained"]
    dump_json({"condition": report["primary"], "mean_results": {
        **{f"tiger_recall@{k}_eps0.1_floor": pr["tiger"]["floor"]["0.1"]["unseen"][f"recall@{k}"] for k in KS_},
        **{f"knn_recall@{k}": pr["semantic_knn"]["query_last_cand_all"]["unseen_queries"][f"recall@{k}"]
           for k in KS_}}}, os.path.join(out, "results_official.json"))


def main():
    spec = parse_spec()
    cfg, out = spec["cfg"], spec["out_dir"]
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    meta_p = os.path.join(spec["inputs"]["rec_dir"], "tiger_orig_meta.json")
    user_tokens = json.load(open(meta_p)).get("user_tokens", True) if os.path.exists(meta_p) else True
    inter, codes_of, utok_of, unseen = load_inputs(spec["inputs"], user_tokens)
    if unseen:
        cold_mode(spec, cfg, out, dev, inter, codes_of, utok_of, unseen)
    else:
        main_mode(spec, cfg, out, dev, inter, codes_of, utok_of)


if __name__ == "__main__":
    main()
