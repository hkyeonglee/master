"""Single CLI:  python -m genrec.run --config configs/X.yaml --steps 0-6 [--set key=value ...] [--wait]

Steps: 0 prepare, 1 text_emb, 2 cf_emb, 3 tokenizer, 4 index, 5 recommender, 6 evaluate.
Completed steps are skipped (content-addressed artifacts with _DONE.json markers), so re-running the same command
resumes.  Exit codes: 0 ok, 1 failure, 75 busy (run or artifact locked by another process), 76 upstream step not done.
"""
import argparse
import fcntl
import os
import subprocess
import sys
import traceback

import yaml

from genrec import config as C
from genrec import steps as S
from genrec.common import LETTER_DIR, ROOT, SASREC_DIR, dump_json, git_head, load_json, now, sha256_file, sha256_tree

ENV_PROBE = ("import sys, json; v = {'python': sys.version.split()[0]}\n"
             "for m in ('torch', 'transformers', 'numpy', 'joblib', 'k_means_constrained', 'sentence_transformers'):\n"
             "    try:\n        v[m] = __import__(m).__version__\n    except Exception as e:\n        v[m] = None\n"
             "print(json.dumps(v))")


def parse_steps(s):
    out = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def probe_envs(cfg):
    res = {}
    for name, py in cfg.get("envs", {}).items():
        py = C.resolve_path(py)
        try:
            out = subprocess.run([py, "-c", ENV_PROBE], capture_output=True, text=True, timeout=300)
            res[name] = {"python": py, **yaml.safe_load(out.stdout.strip().splitlines()[-1])}
        except Exception as e:
            res[name] = {"python": py, "error": str(e)}
    return res


def code_fingerprint():
    files = []
    for dp, _, fn in os.walk(os.path.join(ROOT, "genrec")):
        files += [os.path.join(dp, f) for f in fn if f.endswith(".py")]
    return {os.path.relpath(f, ROOT): sha256_file(f) for f in sorted(files)}


def check_ready(cfg, want):
    """Cheap readiness probe for the supervisor (no locks, no manifest writes)."""
    import tempfile
    ctx = S.Ctx(cfg, tempfile.mkdtemp(prefix="genrec_check_"))
    if 0 not in want:
        try:
            ctx.keys["data"], _ = S.data_fingerprint(ctx)
        except RuntimeError:
            return 76
    else:
        return 0
    for name in S.STEP_NAMES[1:]:
        ctx.keys[name] = S.STEPS[name].key(ctx)
        ctx.artifacts[name] = S.STEPS[name].art_dir(ctx)
    for n in want:
        st = S.STEPS[S.STEP_NAMES[n]]
        for d in st.deps:
            if S.STEP_NAMES.index(d) in want:
                continue
            dst = S.STEPS[d]
            if dst.backend(ctx) != "none" and not dst.done(ctx, ctx.artifacts[d]):
                return 76
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", default="0-6")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. recommender.seed=1")
    ap.add_argument("--wait", action="store_true", help="wait for artifact locks held by other runs")
    ap.add_argument("--force-prepare", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the plan (keys, artifact dirs, status)")
    ap.add_argument("--check-ready", action="store_true",
                    help="exit 0 if the upstream steps of the requested steps are done (or requested), else 76")
    a = ap.parse_args(argv)

    cfg = C.load(a.config, a.set)
    if a.check_ready:
        return check_ready(cfg, parse_steps(a.steps))
    run_dir = os.path.join(C.resolve_path(cfg.get("runs_root", "runs")), cfg["run_name"])
    os.makedirs(run_dir, exist_ok=True)
    lockf = open(os.path.join(run_dir, "_run.lock"), "a+")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"run {cfg['run_name']} is already active", file=sys.stderr)
        return 75
    ctx = S.Ctx(cfg, run_dir, wait=a.wait)
    want = parse_steps(a.steps)
    m = ctx.manifest
    m.update({"run_name": cfg["run_name"], "dataset": ctx.name, "config_path": os.path.abspath(a.config),
              "config_resolved": {k: v for k, v in cfg.items() if not k.startswith("_")}, "updated": now()})
    m.setdefault("created", now())
    m["third_party"] = {"LETTER": git_head(LETTER_DIR), "SASRec.pytorch": git_head(SASREC_DIR),
                        "pins": load_json(os.path.join(ROOT, "third_party", "PINS.json"))}
    m["genrec_code_sha256"] = code_fingerprint()
    if "envs_probe" not in m or not a.dry_run:
        m["envs_probe"] = probe_envs(cfg) if not a.dry_run else {}
    with open(os.path.join(run_dir, "config_resolved.yaml"), "w") as f:
        yaml.safe_dump(m["config_resolved"], f, sort_keys=False)
    ctx.log(f"===== genrec.run {cfg['run_name']} steps {want} (pid {os.getpid()})")
    status_path = os.path.join(run_dir, "STATUS")

    def set_status(s):
        with open(status_path, "w") as f:
            f.write(f"{now()} {s}\n")

    cur = None
    try:
        # step 0
        if 0 in want and not a.dry_run:
            cur = "prepare"
            set_status("running prepare")
            mk = S.STEPS["prepare"].run(ctx, force=a.force_prepare)
            m["steps"]["prepare"] = {"status": "done", "data_dir": S.F.paths(ctx.data_root, ctx.name)["dir"],
                                     "config_hash": mk["config_hash"], "outputs_sha256": mk["sha256"],
                                     "stats": mk.get("stats"), "finished": mk.get("finished")}
            ctx.save_manifest()
        ctx.keys["data"], _ = S.data_fingerprint(ctx)
        # plan keys/artifacts for all steps (downstream keys depend on upstream keys)
        for name in S.STEP_NAMES[1:]:
            st = S.STEPS[name]
            ctx.keys[name] = st.key(ctx)
            ctx.artifacts[name] = st.art_dir(ctx)
        for n in want:
            if n == 0:
                continue
            name = S.STEP_NAMES[n]
            st = S.STEPS[name]
            art = ctx.artifacts[name]
            be = st.backend(ctx)
            if a.dry_run:
                state = "skip(none)" if be == "none" else ("done" if st.done(ctx, art) else "todo")
                print(f"{n} {name:12s} {be:20s} {state:10s} {art}")
                continue
            if be == "none":
                m["steps"][name] = {"status": "skipped (backend none)"}
                ctx.save_manifest()
                continue
            for d in st.deps:
                dst = S.STEPS[d]
                if dst.backend(ctx) != "none" and not dst.done(ctx, ctx.artifacts[d]):
                    raise S.DepsNotReady(f"step {name} needs step {d} ({ctx.artifacts[d]}); run it first")
            os.makedirs(art, exist_ok=True)
            cur = name
            set_status(f"acquiring {name} (artifact lock)")
            with S.Lock(os.path.join(art, "_lock"), a.wait, ctx):
                rec = m["steps"].get(name, {})
                if st.done(ctx, art):
                    ctx.log(f"[{name}] done already ({art})")
                    d = load_json(os.path.join(art, "_DONE.json"))
                    rec.update({"status": "done", "key": ctx.keys[name], "artifact": art,
                                "outputs": d["outputs"], "finished": d["finished"]})
                    rec.setdefault("inputs", S.input_hashes(st.inputs(ctx)))
                else:
                    set_status(f"running {name}")
                    t0 = now()
                    rec = {"status": "running", "key": ctx.keys[name], "artifact": art, "backend": be,
                           "started": t0, "inputs": S.input_hashes(st.inputs(ctx))}
                    m["steps"][name] = rec
                    ctx.save_manifest()
                    dump_json({"cfg": ctx.section(name), "key": ctx.keys[name],
                               "deps": {x: ctx.keys.get(x) for x in st.deps}, "data": ctx.keys["data"]},
                              os.path.join(art, "step_config.json"))
                    info = st.execute(ctx, art) or {}
                    outs = st.mark_done(ctx, art, info)
                    rec.update({"status": "done", "finished": now(), "outputs": outs, "exec": info})
                    ctx.log(f"[{name}] done -> {art}")
                if name == "recommender":  # execution mode (ddp = official run_train.sh, single_gpu), see HPARAMS.md
                    rec["mode"] = ctx.section(name).get("mode", "ddp")
                    rec["gpus"] = ctx.gpus_for(name)
                m["steps"][name] = rec
                ctx.save_manifest()
        if a.dry_run:
            return 0
        if 6 in want and S.STEPS["evaluate"].backend(ctx) != "none":
            ev = ctx.artifacts["evaluate"]
            if S.STEPS["evaluate"].backend(ctx) == "role_prefix":
                summ = {"role_prefix": load_json(os.path.join(ev, "prefix_report.json"))}
            else:
                summ = {"official": load_json(os.path.join(ev, "results_official.json"))["mean_results"]}
            if os.path.exists(os.path.join(ev, "extra_report.json")):
                summ["extra"] = load_json(os.path.join(ev, "extra_report.json"))
            dump_json(summ, os.path.join(run_dir, "results.json"))
        set_status(f"done steps {a.steps}")
        with open(os.path.join(run_dir, f"DONE_steps_{a.steps}"), "w") as f:
            f.write(now() + "\n")
        ctx.log(f"===== finished steps {want}")
        return 0
    except S.DepsNotReady as e:
        ctx.log(f"deps not ready: {e}")
        set_status(f"waiting for upstream: {e}")
        return 76
    except S.Busy as e:
        ctx.log(f"busy: {e}")
        set_status(f"busy {cur}")
        return 75
    except Exception as e:
        tb = traceback.format_exc()
        ctx.log(f"FAILED in {cur}: {e}\n{tb}")
        if cur:
            m["steps"].setdefault(cur, {}).update({"status": "failed", "error": str(e), "failed_at": now()})
            ctx.save_manifest()
        set_status(f"failed {cur}: {e}")
        with open(os.path.join(run_dir, "FAILED"), "a") as f:
            f.write(f"{now()} {cur}: {e}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
