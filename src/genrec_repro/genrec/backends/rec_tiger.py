"""Step 5: official LETTER-TIGER finetune.py via torchrun (as LETTER-TIGER/run_train.sh).

    torchrun --nproc_per_node=<nproc> --master_port=<port> genrec/backends/finetune_entry.py <official args>

finetune_entry only keeps CUDA_VISIBLE_DEVICES (finetune.py hard-codes "0,1") and runs finetune.py unmodified.
Resume: if <out>/model has HF checkpoint-* dirs, the newest is passed as --resume_from_checkpoint (official flag).

Modes (cfg.mode, part of the artifact key):
  ddp         official run_train.sh: torchrun 2 processes x per_device 256 x gradient_accumulation_steps 2 = 1024
  single_gpu  one process (plain `python`, no torchrun/DDP) with gradient_accumulation_steps scaled so that the
              effective batch is unchanged: 256 x (2 x 2) = 1024. Same lr, scheduler, warmup ratio, epochs, eval /
              early stopping / best-model selection, seed. Batch composition and RNG streams differ from DDP
              (DistributedSampler shards vs one RandomSampler), so results are statistically, not bitwise, equal;
              validated in VALIDATION.md ("1-GPU 모드 검증").
Speed options (cfg.speed, NOT part of the key because they do not change what is computed):
  dataloader_num_workers  collation (slow T5Tokenizer) in worker processes; batches and RNG use are identical
  drop_cuda_launch_blocking  unset CUDA_LAUNCH_BLOCKING (run_train.sh sets it; it only serialises kernel launches)
"""
import glob
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from genrec.common import LETTER_DIR, ROOT, dump_json, log, parse_spec  # noqa: E402

TIGER_DIR = os.path.join(LETTER_DIR, "LETTER-TIGER")
OFFICIAL_ACCUM = 2  # LETTER-TIGER/utils.py parse_train_args default --gradient_accumulation_steps


def make_data_view(out, name, inter, index, index_file):
    """LETTER reads <data_path>/<name>/<name>.inter.json and <name><index_file>; build that layout with symlinks."""
    d = os.path.join(out, "data", name)
    os.makedirs(d, exist_ok=True)
    for src, dst in ((inter, f"{name}.inter.json"), (index, f"{name}{index_file}")):
        p = os.path.join(d, dst)
        if os.path.islink(p) and os.readlink(p) != src:
            os.remove(p)
        if not os.path.exists(p):
            os.symlink(src, p)
    return os.path.join(out, "data")


def latest_hf_checkpoint(model_dir):
    c = [(int(m.group(1)), p) for p in glob.glob(os.path.join(model_dir, "checkpoint-*"))
         if (m := re.search(r"checkpoint-(\d+)$", p)) and os.path.isfile(os.path.join(p, "trainer_state.json"))]
    return max(c)[1] if c else None


def official_args(cfg, data_path, name, index_file, model_dir):
    a = {"output_dir": model_dir, "dataset": name, "data_path": data_path, "index_file": index_file,
         "base_model": os.path.join(TIGER_DIR, "ckpt", "TIGER"), "seed": cfg["seed"]}
    a.update(cfg.get("args", {}))
    argv = []
    for k, v in a.items():
        if isinstance(v, bool):
            if v:
                argv.append(f"--{k}")
        else:
            argv += [f"--{k}", str(v)]
    return argv


def main():
    spec = parse_spec()
    cfg, out, name = spec["cfg"], spec["out_dir"], spec["dataset"]
    index_file = spec["inputs"]["index_file"]
    data_path = make_data_view(out, name, spec["inputs"]["inter"], spec["inputs"]["index"], index_file)
    model_dir = os.path.join(out, "model")
    os.makedirs(model_dir, exist_ok=True)
    argv = official_args(cfg, data_path, name, index_file, model_dir)
    resume = latest_hf_checkpoint(model_dir)
    if resume:
        argv += ["--resume_from_checkpoint", resume]
        log(f"resuming from {resume}")
    mode = cfg.get("mode", "ddp")
    speed = dict(cfg.get("speed") or {})
    entry = os.path.join(ROOT, "genrec", "backends", "finetune_entry.py")
    env = dict(os.environ)
    env.update({k: str(v) for k, v in cfg.get("env", {}).items()})
    if mode == "ddp":
        nproc = int(cfg.get("nproc", 2))
        vis = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
        if vis and len(vis) < nproc:
            raise RuntimeError(f"ddp mode needs {nproc} GPUs, CUDA_VISIBLE_DEVICES={vis} (use mode: single_gpu)")
        port = int(cfg.get("master_port", 2314))
        torchrun = os.path.join(os.path.dirname(sys.executable), "torchrun")
        launcher = [torchrun] if os.path.exists(torchrun) else [sys.executable, "-m", "torch.distributed.run"]
        cmd = launcher + [f"--nproc_per_node={nproc}", f"--master_port={port}", entry] + argv
    elif mode == "single_gpu":
        ref_nproc = int(cfg.get("nproc", 2))  # the official layout whose effective batch is reproduced
        ref_accum = int(cfg.get("args", {}).get("gradient_accumulation_steps", OFFICIAL_ACCUM))
        accum = ref_nproc * ref_accum
        argv = [a for a in argv]  # drop a configured accumulation value; the scaled one is appended
        if "--gradient_accumulation_steps" in argv:
            i = argv.index("--gradient_accumulation_steps")
            del argv[i:i + 2]
        argv += ["--gradient_accumulation_steps", str(accum)]
        cmd = [sys.executable, entry] + argv
        for k in ("WORLD_SIZE", "LOCAL_RANK", "RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(k, None)
        log(f"single_gpu mode: effective batch {cfg.get('args', {}).get('per_device_batch_size', 256)} x {accum} "
            f"(official {ref_nproc} GPUs x accumulation {ref_accum})")
    else:
        raise ValueError(f"unknown recommender mode {mode}")
    overrides = {}
    if int(speed.get("dataloader_num_workers", 0)) > 0:
        overrides["dataloader_num_workers"] = int(speed["dataloader_num_workers"])
    if overrides:
        env["GENREC_TRAINING_ARGS_OVERRIDES"] = json.dumps(overrides)
    if speed.get("drop_cuda_launch_blocking"):
        env.pop("CUDA_LAUNCH_BLOCKING", None)
    dump_json({"cmd": cmd, "cwd": TIGER_DIR, "mode": mode, "speed": speed, "training_args_overrides": overrides,
               "env_overrides": cfg.get("env", {}), "CUDA_LAUNCH_BLOCKING": env.get("CUDA_LAUNCH_BLOCKING"),
               "resume": resume},
              os.path.join(out, f"launch_{len(glob.glob(os.path.join(out, 'launch_*.json')))}.json"))
    log("launch " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=TIGER_DIR, env=env)
    if r.returncode != 0:
        raise SystemExit(r.returncode)
    if not (glob.glob(os.path.join(model_dir, "*.safetensors")) or glob.glob(os.path.join(model_dir, "*.bin"))):
        raise RuntimeError("finetune.py finished without a saved model")
    log("recommender training done")


if __name__ == "__main__":
    main()
