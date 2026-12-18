"""Step 6: official LETTER-TIGER test.py (as run_test.sh; beam 20) + our extra report.

Official numbers: <out>/results_official.json written by test.py itself (unchanged semantics).
Extra (does not touch the official computation; see genrec/backends/_recorder.py and genrec/metrics.py):
  predictions.jsonl   per test user: history, target, 20 beams, scores (as seen by the official evaluator)
  extra_report.json   official metrics recomputed from the records (must equal results_official.json),
                      SID-level history-excluded metrics, item-level metrics under SID collisions (+ history-excluded),
                      SID collision statistics of the index used.
"""
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from genrec.common import LETTER_DIR, dump_json, log, parse_spec  # noqa: E402
from genrec import metrics as M  # noqa: E402
from genrec import official_patches as P  # noqa: E402
from genrec.backends._recorder import Recorder  # noqa: E402

TIGER_DIR = os.path.join(LETTER_DIR, "LETTER-TIGER")


def attach_users(records, inter, index, max_his_len):
    """Map (history string, target SID) back to user ids (test.py shuffles; it does not expose user ids)."""
    sid = {int(i): "".join(c) for i, c in index.items()}
    key2users = defaultdict(list)
    for u, seq in inter.items():
        h = seq[:-1][-max_his_len:] if max_his_len > 0 else seq[:-1]
        key2users[("".join(sid[i] for i in h), sid[seq[-1]])].append(u)
    ambiguous = sum(len(v) > 1 for v in key2users.values())
    for r in records:
        r["uid"] = key2users[(r["history"], r["target"])].pop()
    return ambiguous


def main():
    spec = parse_spec()
    cfg, out, name = spec["cfg"], spec["out_dir"], spec["dataset"]
    inp = spec["inputs"]
    os.makedirs(out, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # test.py loads "t5-small" (tokenizer/config) from the HF cache
    P.keep_cuda_visible()
    args = {"gpu_id": 0, "ckpt_path": inp["model_dir"], "dataset": name, "data_path": inp["data_path"],
            "results_file": os.path.join(out, "results_official.json"), "index_file": inp["index_file"],
            "seed": cfg.get("seed", 42)}
    args.update(cfg.get("args", {}))
    argv = []
    for k, v in args.items():
        argv += [f"--{k}", str(v)]
    pred_path = os.path.join(out, "predictions.jsonl")
    rec = None
    if cfg.get("extra_report", True):
        sys.path.insert(0, TIGER_DIR)
        import collator as C  # LETTER-TIGER/collator.py
        import evaluate as E  # LETTER-TIGER/evaluate.py
        assert os.path.dirname(os.path.abspath(E.__file__)) == TIGER_DIR, E.__file__
        rec = Recorder(pred_path)
        rec.install(C, E)
    log("official LETTER-TIGER/test.py " + " ".join(argv))
    sys.path.remove(ROOT)
    cwd = os.getcwd()
    try:
        P.run_official_script(os.path.join(TIGER_DIR, "test.py"), argv, cwd=TIGER_DIR)
    finally:
        os.chdir(cwd)
        sys.path.insert(0, ROOT)
    if rec is None:
        return
    rec.close()
    with open(inp["inter"]) as f:
        inter = json.load(f)
    with open(inp["index"]) as f:
        index = json.load(f)
    records = [json.loads(l) for l in open(pred_path)]
    ambiguous = attach_users(records, inter, index, int(args.get("max_his_len", 20)))
    with open(pred_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    rep = M.evaluate_records(records, index, inter)
    official = json.load(open(args["results_file"]))["mean_results"]
    check = {}
    for m, v in official.items():
        mine = rep["official_sid"].get(m)
        check[m] = {"official": v, "recomputed": mine, "abs_diff": None if mine is None else abs(mine - v)}
    rep["official_check"] = check
    rep["official_check_passed"] = all(c["abs_diff"] is not None and c["abs_diff"] < 1e-9 for c in check.values())
    rep["counts"]["ambiguous_history_target_keys"] = ambiguous
    rep["index_stats"] = M.index_stats(index)
    dump_json(rep, os.path.join(out, "extra_report.json"))
    log(f"official {official}; recomputation check passed={rep['official_check_passed']}")
    if not rep["official_check_passed"]:
        raise RuntimeError("recomputed official metrics differ from test.py output")


if __name__ == "__main__":
    main()
