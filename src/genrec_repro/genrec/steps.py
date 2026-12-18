"""Pipeline steps.  Each step = (config section, backend registry, inputs from upstream steps, outputs, done marker).

Artifacts are content-addressed: work/<dataset>/<NN_step>/<backend>-<key>/ where key = hash(step semantic config,
upstream keys, data fingerprint).  Runs that share a step configuration (e.g. V2-tiger and V2-letter share text
embedding) therefore share the artifact; a lock file prevents concurrent computation.

Step contract (what a replacement backend must produce):
  0 prepare     data/<name>/{<name>.inter.json, .item.json, .inter_ts.json, .meta.json}  (+ released .index.json)
  1 text_emb    <art>/emb.npy           float32 [N, d], row = item id
  2 cf_emb      <art>/cf.pt             torch float32 [N, dim], row = item id
  3 tokenizer   <art>/tokenizer.json    {"run_dir", "checkpoint", "alpha", "beta", "epochs"}   (RQ-VAE)
                or <art>/index.json     LETTER index format                                    (custom tokenizer)
  4 index       <art>/<name>.index.<tag>.json   {"<iid>": ["<a_..>", "<b_..>", ...]}
  5 recommender <art>/model/            HF model dir (official finetune.py output_dir)
  6 evaluate    <art>/results_official.json (+ extra_report.json, predictions.jsonl)
"""
import fcntl
import importlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time

from genrec import config as C
from genrec.common import LETTER_DIR, ROOT, dump_json, load_json, log, now, sha256_file, sha256_tree, stable_hash
from genrec.data import format as F
from genrec.data import prepare as PREP

STEP_NAMES = ["prepare", "text_emb", "cf_emb", "tokenizer", "index", "recommender", "evaluate"]
DEFAULT_ENV = {"text_emb": "letter", "cf_emb": "letter", "tokenizer": "letter", "index": "letter",
               "recommender": "letter_rec", "evaluate": "letter_rec"}


class Busy(Exception):
    """Another process holds the artifact lock."""


class DepsNotReady(Exception):
    """An upstream step has not been completed yet (exit code 76; the supervisor simply retries later)."""


class Ctx:
    def __init__(self, cfg, run_dir, wait=False):
        self.cfg = cfg
        self.name = cfg["dataset"]
        self.data_root = C.resolve_path(cfg.get("data_root", "data"))
        self.work_root = C.resolve_path(cfg.get("work_root", "work"))
        self.run_dir = run_dir
        self.wait = wait
        self.manifest_path = os.path.join(run_dir, "manifest.json")
        self.manifest = load_json(self.manifest_path) if os.path.exists(self.manifest_path) else {"steps": {}}
        self.log_path = os.path.join(run_dir, "run.log")
        self.keys = {}
        self.artifacts = {}

    def outputs_of(self, step):
        """output paths of an upstream step ({} when that step is disabled)"""
        st = STEPS[step]
        if st.backend(self) == "none":
            return {}
        return st.outputs(self, self.artifacts[step])

    def section(self, step):
        return self.cfg.get(step, {}) or {}

    def log(self, msg):
        log(msg, self.log_path)

    def save_manifest(self):
        dump_json(self.manifest, self.manifest_path)

    def python_for(self, step):
        sec = self.section(step)
        if sec.get("python"):
            return C.resolve_path(sec["python"])
        env = sec.get("env_name", DEFAULT_ENV.get(step, "letter"))
        return C.resolve_path(self.cfg["envs"][env])

    def gpus_for(self, step):
        return str(self.section(step).get("gpus", self.cfg.get("gpus", "0")))


# ----------------------------------------------------------------------------------------------- generic machinery
class Lock:
    def __init__(self, path, wait, ctx):
        self.path, self.wait, self.ctx = path, wait, ctx

    def __enter__(self):
        self.f = open(self.path, "a+")
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if not self.wait:
                    raise Busy(self.path)
                self.ctx.log(f"waiting for lock {self.path}")
                time.sleep(60)

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def free_port():
    s = socket.socket()
    s.bind(("", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def run_backend(ctx, step, module, art, spec):
    """Run `python -m genrec.backends.<module> --spec <art>/spec.json` with the step's interpreter and GPUs."""
    spec_path = os.path.join(art, "spec.json")
    dump_json(spec, spec_path)
    py = ctx.python_for(step)
    env = dict(os.environ)
    env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ctx.gpus_for(step),
                "PYTHONPATH": ROOT, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
                "WANDB_MODE": "disabled", "PYTHONDONTWRITEBYTECODE": "1"})  # keep third_party pristine
    env.update({k: str(v) for k, v in ctx.section(step).get("environ", {}).items()})
    cmd = [py, "-m", f"genrec.backends.{module}", "--spec", spec_path]
    logf = os.path.join(art, "log.txt")
    ctx.log(f"[{step}] {' '.join(cmd)}  (CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}, log {logf})")
    with open(logf, "a") as lf:
        lf.write(f"\n===== {now()} {' '.join(cmd)}\n")
        lf.flush()
        r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        raise RuntimeError(f"step {step} backend {module} failed (exit {r.returncode}); see {logf}")
    return {"cmd": cmd, "python": py, "gpus": env["CUDA_VISIBLE_DEVICES"], "log": logf}


def import_callable(path):
    mod, fn = path.split(":")
    return getattr(importlib.import_module(mod), fn)


class Step:
    name = None
    deps = ()

    def backend(self, ctx):
        return ctx.section(self.name).get("backend", "none")

    def key(self, ctx):
        payload = {"step": self.name, "cfg": C.semantic(ctx.section(self.name)),
                   "deps": {d: ctx.keys.get(d) for d in self.deps}, "data": ctx.keys.get("data")}
        return stable_hash(payload)

    def art_dir(self, ctx):
        n = STEP_NAMES.index(self.name)
        return os.path.join(ctx.work_root, ctx.name, f"{n}_{self.name}", f"{self.backend(ctx)}-{ctx.keys[self.name]}")

    # to override
    def outputs(self, ctx, art):
        return {}

    def inputs(self, ctx):
        return {}

    def execute(self, ctx, art):
        raise NotImplementedError

    # marker logic
    def done(self, ctx, art):
        m = os.path.join(art, "_DONE.json")
        if not os.path.exists(m):
            return False
        d = load_json(m)
        return d.get("key") == ctx.keys[self.name] and all(os.path.exists(p) for p in self.outputs(ctx, art).values())

    def mark_done(self, ctx, art, info):
        outs = {k: {"path": p, "sha256": sha256_tree(p)} for k, p in self.outputs(ctx, art).items()}
        dump_json({"key": ctx.keys[self.name], "finished": now(), "outputs": outs, "info": info},
                  os.path.join(art, "_DONE.json"))
        return outs


def input_hashes(paths):
    return {k: {"path": p, "sha256": sha256_tree(p) if p and os.path.exists(p) else None} for k, p in paths.items()}


# ----------------------------------------------------------------------------------------------- step 0
class Prepare(Step):
    name = "prepare"

    def data_paths(self, ctx):
        return F.paths(ctx.data_root, ctx.name)

    def run(self, ctx, force=False):
        p = self.data_paths(ctx)
        sec = ctx.section("prepare")
        want = stable_hash(C.semantic(sec))
        if os.path.exists(p["marker"]):
            mk = load_json(p["marker"])
            if mk["config_hash"] != want and not force:
                raise RuntimeError(f"{p['dir']} was prepared with a different prepare config "
                                   f"({mk['config_hash']} != {want}); refusing to overwrite (use --force-prepare)")
            if mk["config_hash"] == want:
                bad = [f for f, h in mk["sha256"].items() if sha256_file(os.path.join(p["dir"], f)) != h]
                if bad:
                    raise RuntimeError(f"data files changed since preparation: {bad}")
                ctx.log(f"[prepare] {p['dir']} already prepared ({want}); verified sha256")
                return mk
        os.makedirs(p["dir"], exist_ok=True)
        be = sec.get("backend", "released_letter")
        fn = PREP.BACKENDS.get(be) or import_callable(be)
        ctx.log(f"[prepare] backend {be} -> {p['dir']}")
        prov = fn(sec, p["dir"], ctx.name)
        stats = F.validate(ctx.data_root, ctx.name)
        files = sorted(f for f in os.listdir(p["dir"]) if f.startswith(ctx.name + ".") and f.endswith(".json"))
        mk = {"config_hash": want, "config": sec, "finished": now(), "stats": stats, "provenance": prov,
              "sha256": {f: sha256_file(os.path.join(p["dir"], f)) for f in files}}
        dump_json(mk, p["marker"])
        ctx.log(f"[prepare] done: {stats}")
        return mk


def data_fingerprint(ctx):
    p = F.paths(ctx.data_root, ctx.name)
    if not os.path.exists(p["marker"]):
        raise RuntimeError(f"dataset not prepared: {p['dir']} (run step 0)")
    mk = load_json(p["marker"])
    core = {f: h for f, h in mk["sha256"].items() if f.endswith((".inter.json", ".item.json", ".index.json"))}
    return stable_hash(core), mk


# ----------------------------------------------------------------------------------------------- steps 1-6
class TextEmb(Step):
    name = "text_emb"

    def outputs(self, ctx, art):
        return {"emb": os.path.join(art, "emb.npy")}

    def execute(self, ctx, art):
        sec = dict(ctx.section(self.name))
        be = sec["backend"]
        if be == "provided":
            shutil.copyfile(C.resolve_path(sec["path"]), os.path.join(art, "emb.npy"))
            return {"copied_from": C.resolve_path(sec["path"])}
        sec["encoder"] = be
        if sec.get("model_path"):
            sec["model_path"] = C.resolve_path(sec["model_path"])
        spec = {"dataset": ctx.name, "out_dir": art, "cfg": sec,
                "inputs": {"item": F.paths(ctx.data_root, ctx.name)["item"]}}
        return run_backend(ctx, self.name, "text_emb", art, spec)

    def inputs(self, ctx):
        return {"item": F.paths(ctx.data_root, ctx.name)["item"]}


class CFEmb(Step):
    name = "cf_emb"

    def outputs(self, ctx, art):
        return {"cf": os.path.join(art, "cf.pt")}

    def inputs(self, ctx):
        p = F.paths(ctx.data_root, ctx.name)
        d = {"inter": p["inter"], "item": p["item"]}
        if self.backend(ctx) == "provided":
            d["provided"] = C.resolve_path(ctx.section(self.name)["path"])
        return d

    def execute(self, ctx, art):
        sec = dict(ctx.section(self.name))
        if sec.get("path"):
            sec["path"] = C.resolve_path(sec["path"])
        p = F.paths(ctx.data_root, ctx.name)
        spec = {"dataset": ctx.name, "out_dir": art, "cfg": sec, "inputs": {"inter": p["inter"], "item": p["item"]}}
        return run_backend(ctx, self.name, "cf_emb", art, spec)


TOKENIZER_PRESETS = {
    # TIGER: plain RQ-VAE (no collaborative / diversity regularisation)
    "tiger": {"alpha": 0.0, "beta": 0.0},
    # TIGER + fast mode: same args; the backend skips the per-epoch constrained k-means and the diversity loss,
    # which beta = 0 multiplies by 0 (genrec/backends/rqvae.py install_tiger_fast; HPARAMS.md section 4)
    "tiger_fast": {"alpha": 0.0, "beta": 0.0},
    # LETTER, Instruments: alpha 0.02 (paper Sec. 4.4 "we recommend alpha=0.02", confirmed for Instruments by the
    # authors in issue #26), beta 1e-4 (train_tokenizer.sh; paper Fig. 8; issue #26). See HPARAMS.md.
    "letter": {"alpha": 0.02, "beta": 0.0001},
    # LETTER exactly as RQ-VAE/train_tokenizer.sh
    "letter_sh": {"alpha": 0.01, "beta": 0.0001},
}


class Tokenizer(Step):
    name = "tokenizer"
    deps = ("text_emb", "cf_emb")

    def resolved_args(self, ctx):
        sec = ctx.section(self.name)
        args = dict(TOKENIZER_PRESETS.get(sec.get("preset"), {})) if sec.get("preset") else {}
        args.update(sec.get("args", {}))
        return args

    def key(self, ctx):
        payload = {"step": self.name, "cfg": C.semantic(ctx.section(self.name)), "args": self.resolved_args(ctx),
                   "deps": {d: ctx.keys.get(d) for d in self.deps}, "data": ctx.keys.get("data")}
        if self.backend(ctx) == "role_rqvae":
            inputs = self.inputs(ctx)
            payload["role_inputs"] = input_hashes({k: v for k, v in inputs.items() if k in ("inter", "item", "inter_ts", "initial_checkpoint")})
            payload["role_code"] = {f: sha256_file(os.path.join(ROOT, "genrec", "role_sid", f))
                                    for f in sorted(os.listdir(os.path.join(ROOT, "genrec", "role_sid"))) if f.endswith(".py")}
            payload["role_adapter"] = sha256_file(os.path.join(ROOT, "genrec", "backends", "role_rqvae.py"))
            if ctx.section(self.name).get("behavior_contract"):
                payload["behavior_contract"] = sha256_file(ctx.section(self.name)["behavior_contract"])
        return stable_hash(payload)

    def outputs(self, ctx, art):
        if self.backend(ctx) in ("rqvae_official", "role_rqvae"):
            return {"tokenizer_json": os.path.join(art, "tokenizer.json")}
        return {"index": os.path.join(art, "index.json")}

    def execute(self, ctx, art):
        sec = dict(ctx.section(self.name))
        if self.backend(ctx) == "tiger_orig_merge":
            # post-hoc level-3 merge of a fixed tiger_orig tokenizer (genrec/backends/tiger_k3merge.py)
            spec = {"dataset": ctx.name, "out_dir": art, "cfg": sec, "inputs": {}}
            return run_backend(ctx, self.name, "tiger_k3merge", art, spec)
        if self.backend(ctx) == "tiger_orig":
            # TIGER-orig RQ-VAE + collision 4th token (genrec/backends/tiger_rqvae.py; configs/v7); no CF input
            ins = {"emb": ctx.outputs_of("text_emb")["emb"], "inter": F.paths(ctx.data_root, ctx.name)["inter"]}
            spec = {"dataset": ctx.name, "out_dir": art, "cfg": sec, "inputs": ins}
            return run_backend(ctx, self.name, "tiger_rqvae", art, spec)
        ins = {"emb": ctx.outputs_of("text_emb")["emb"], "cf": ctx.outputs_of("cf_emb").get("cf"),
               "inter": F.paths(ctx.data_root, ctx.name)["inter"], "item": F.paths(ctx.data_root, ctx.name)["item"]}
        if self.backend(ctx) == "rqvae_official":
            sec["args"] = self.resolved_args(ctx)
            spec = {"dataset": ctx.name, "out_dir": art, "cfg": sec, "inputs": ins}
            return run_backend(ctx, self.name, "rqvae", art, spec)
        if self.backend(ctx) == "role_rqvae":
            ins["inter_ts"] = F.paths(ctx.data_root, ctx.name)["inter_ts"]
            spec = {"dataset": ctx.name, "out_dir": art, "cfg": sec, "inputs": ins}
            return run_backend(ctx, self.name, "role_rqvae", art, spec)
        # custom tokenizer "package.module:function"; the function receives the spec and writes <out_dir>/index.json
        sec["callable"] = self.backend(ctx)
        spec = {"dataset": ctx.name, "out_dir": art, "cfg": sec, "inputs": ins}
        return run_backend(ctx, self.name, "custom", art, spec)

    def inputs(self, ctx):
        inputs = {"emb": ctx.outputs_of("text_emb").get("emb"), "cf": ctx.outputs_of("cf_emb").get("cf")}
        if self.backend(ctx) == "role_rqvae":
            p = F.paths(ctx.data_root, ctx.name)
            inputs.update({k: p[k] for k in ("inter", "item", "inter_ts")})
            from genrec.role_sid.trainer import resolve_initial
            checkpoint = resolve_initial(ctx.section(self.name))
            if checkpoint:
                inputs["initial_checkpoint"] = checkpoint
        return inputs

    def report_path(self, ctx):
        return os.path.join(ctx.artifacts[self.name], "index_report.json")


class Index(Step):
    name = "index"
    deps = ("tokenizer",)

    def key(self, ctx):
        if self.backend(ctx) != "role_index":
            return super().key(ctx)
        return stable_hash({"base": super().key(ctx), "adapter": sha256_file(os.path.join(ROOT, "genrec", "backends", "role_index.py")), "inputs": input_hashes({k: v for k, v in self.inputs(ctx).items() if k in ("inter", "item", "inter_ts")}),
                            "code": {f: sha256_file(os.path.join(ROOT, "genrec", "role_sid", f)) for f in sorted(os.listdir(os.path.join(ROOT, "genrec", "role_sid"))) if f.endswith(".py")}})

    def tag(self, ctx):
        return ctx.section(self.name).get("tag", "released" if self.backend(ctx) == "released" else "custom")

    def index_file(self, ctx):
        """the --index_file suffix LETTER-TIGER expects (<name><index_file>)"""
        return ".index.json" if self.backend(ctx) == "released" else f".index.{self.tag(ctx)}.json"

    def outputs(self, ctx, art):
        result = {"index": os.path.join(art, f"{ctx.name}{self.index_file(ctx)}")}
        if self.backend(ctx) == "role_index":
            result.update(history_index=os.path.join(art, f"{ctx.name}.history.{self.tag(ctx)}.json"),
                          raw_codes=os.path.join(art, "role_codes.npz"), role_index=os.path.join(art, "role_index.json"))
        return result

    def inputs(self, ctx):
        be = self.backend(ctx)
        if be == "released":
            return {"index": F.paths(ctx.data_root, ctx.name)["index"]}
        if be == "provided":
            return {"index": C.resolve_path(ctx.section(self.name)["path"])}
        if be == "role_index":
            p = F.paths(ctx.data_root, ctx.name)
            return {**ctx.outputs_of("tokenizer"), "emb": ctx.outputs_of("text_emb")["emb"],
                    **{k: p[k] for k in ("inter", "item", "inter_ts")}}
        return dict(ctx.outputs_of("tokenizer"))

    def execute(self, ctx, art):
        be = self.backend(ctx)
        out = self.outputs(ctx, art)["index"]
        if be == "released":
            src = F.paths(ctx.data_root, ctx.name)["index"]
            if not os.path.exists(src):
                raise RuntimeError(f"no released index for {ctx.name}")
            if os.path.lexists(out):
                os.remove(out)
            os.symlink(src, out)       # the released file itself (read-only use), never rewritten
            info = {"released": src}
        elif be == "provided":
            shutil.copyfile(C.resolve_path(ctx.section(self.name)["path"]), out)
            info = {"provided": C.resolve_path(ctx.section(self.name)["path"])}
        elif be == "from_tokenizer":
            shutil.copyfile(ctx.outputs_of("tokenizer")["index"], out)
            info = {"from": ctx.outputs_of("tokenizer")["index"]}
        elif be == "role_index":
            p = F.paths(ctx.data_root, ctx.name)
            spec = {"dataset": ctx.name, "out_dir": art, "cfg": {**ctx.section(self.name), "tag": self.tag(ctx)},
                    "inputs": {"tokenizer_json": ctx.outputs_of("tokenizer")["tokenizer_json"],
                               "emb": ctx.outputs_of("text_emb")["emb"], **{k: p[k] for k in ("inter", "item", "inter_ts")}}}
            info = run_backend(ctx, self.name, "role_index", art, spec)
        elif be == "generate_indices":
            spec = {"dataset": ctx.name, "out_dir": art, "cfg": {**ctx.section(self.name), "tag": self.tag(ctx)},
                    "inputs": {"tokenizer_json": ctx.outputs_of("tokenizer")["tokenizer_json"]}}
            info = run_backend(ctx, self.name, "index", art, spec)
        else:
            raise ValueError(f"unknown index backend {be}")
        self.check_and_report(ctx, art, out)
        return info

    def check_and_report(self, ctx, art, path):
        from genrec import metrics as M
        with open(path) as f:
            idx = json.load(f)
        with open(F.paths(ctx.data_root, ctx.name)["item"]) as f:
            n = len(json.load(f))
        if sorted(int(k) for k in idx) != list(range(n)):
            raise RuntimeError(f"{path}: index must cover item ids 0..{n - 1}")
        ref_p = F.paths(ctx.data_root, ctx.name)["index"]
        ref = None
        if os.path.exists(ref_p) and os.path.realpath(ref_p) != os.path.realpath(path):
            with open(ref_p) as f:
                ref = json.load(f)
        st = M.index_stats(idx, ref)
        dump_json(st, os.path.join(art, "index_report.json"))
        ctx.log(f"[index] active codes {st['active_codes_per_level']} unique SIDs {st['unique_sids']}/{st['items']} "
                f"collision rate {st['collision_rate']:.4f}" +
                (f"; released: active {st['vs_reference']['reference']['active_codes_per_level']} collision "
                 f"{st['vs_reference']['reference']['collision_rate']:.4f}" if ref else ""))


class Recommender(Step):
    name = "recommender"
    deps = ("index",)

    def outputs(self, ctx, art):
        return {"model": os.path.join(art, "model")}

    def inputs(self, ctx):
        return {"inter": F.paths(ctx.data_root, ctx.name)["inter"], "index": ctx.outputs_of("index")["index"]}

    def execute(self, ctx, art):
        sec = dict(ctx.section(self.name))
        if STEPS["index"].backend(ctx) == "role_index":
            raise ValueError("Role indices are tokenizer-only; a role-aware Generator backend has not been implemented")
        if sec.get("master_port", "auto") == "auto":
            sec["master_port"] = free_port()
        idx_step = STEPS["index"]
        spec = {"dataset": ctx.name, "out_dir": art, "cfg": sec,
                "inputs": {"inter": F.paths(ctx.data_root, ctx.name)["inter"],
                           "index": ctx.outputs_of("index")["index"], "index_file": idx_step.index_file(ctx)}}
        if sec.get("backend") == "tiger_orig":   # genrec/backends/rec_tiger_orig.py (configs/v7)
            spec["inputs"].update({"meta": F.paths(ctx.data_root, ctx.name)["meta"],
                                   "tokenizer_report": STEPS["tokenizer"].report_path(ctx)})
            return run_backend(ctx, self.name, "rec_tiger_orig", art, spec)
        if sec.get("backend") != "letter_tiger":
            raise ValueError(f"unknown recommender backend {sec.get('backend')}")
        return run_backend(ctx, self.name, "rec_tiger", art, spec)

    def mark_done(self, ctx, art, info):
        # hash the final model files only (HF checkpoint-* dirs are training state)
        model = os.path.join(art, "model")
        files = {f: sha256_file(os.path.join(model, f)) for f in sorted(os.listdir(model))
                 if os.path.isfile(os.path.join(model, f))}
        outs = {"model": {"path": model, "sha256_files": files}}
        dump_json({"key": ctx.keys[self.name], "finished": now(), "outputs": outs, "info": info},
                  os.path.join(art, "_DONE.json"))
        return outs


class Evaluate(Step):
    name = "evaluate"
    deps = ("recommender", "index")

    def key(self, ctx):
        if self.backend(ctx) != "role_prefix":
            return super().key(ctx)
        return stable_hash({"base": super().key(ctx),
                            "adapter": sha256_file(os.path.join(ROOT, "genrec", "backends", "role_evaluate.py")),
                            "metrics": sha256_file(os.path.join(ROOT, "genrec", "role_sid", "evaluate.py"))})

    def outputs(self, ctx, art):
        if self.backend(ctx) == "role_prefix":
            return {"results": os.path.join(art, "prefix_report.json")}
        o = {"results": os.path.join(art, "results_official.json")}
        if ctx.section(self.name).get("extra_report", True):
            o["extra"] = os.path.join(art, "extra_report.json")
        return o

    def inputs(self, ctx):
        if self.backend(ctx) == "role_prefix":
            return {"role_index": ctx.outputs_of("index")["role_index"]}
        return {"model": ctx.outputs_of("recommender")["model"], "index": ctx.outputs_of("index")["index"]}

    def execute(self, ctx, art):
        sec = dict(ctx.section(self.name))
        if sec.get("backend") == "role_prefix":
            spec = {"dataset": ctx.name, "out_dir": art, "cfg": sec, "inputs": self.inputs(ctx)}
            return run_backend(ctx, self.name, "role_evaluate", art, spec)
        rec_art = ctx.artifacts["recommender"]
        spec = {"dataset": ctx.name, "out_dir": art, "cfg": sec,
                "inputs": {"model_dir": os.path.join(rec_art, "model"), "data_path": os.path.join(rec_art, "data"),
                           "index_file": STEPS["index"].index_file(ctx),
                           "inter": F.paths(ctx.data_root, ctx.name)["inter"],
                           "index": ctx.outputs_of("index")["index"]}}
        if sec.get("backend") == "tiger_orig":   # genrec/backends/eval_tiger_orig.py (configs/v7)
            p = F.paths(ctx.data_root, ctx.name)
            spec["inputs"].update({"meta": p["meta"], "inter_ts": p["inter_ts"],
                                   "tokenizer_report": STEPS["tokenizer"].report_path(ctx),
                                   "emb": ctx.outputs_of("text_emb")["emb"], "rec_dir": rec_art})
            return run_backend(ctx, self.name, "eval_tiger_orig", art, spec)
        if sec.get("backend") != "letter_tiger":
            raise ValueError(f"unknown evaluate backend {sec.get('backend')}")
        return run_backend(ctx, self.name, "eval_tiger", art, spec)


STEPS = {s.name: s for s in [Prepare(), TextEmb(), CFEmb(), Tokenizer(), Index(), Recommender(), Evaluate()]}
