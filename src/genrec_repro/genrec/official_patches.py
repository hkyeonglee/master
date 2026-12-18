"""Runtime shims applied by our launchers before executing UNMODIFIED official scripts (third_party is never edited).

Every shim is environment compatibility only; none changes an algorithm, a default hyper-parameter or a seed.
  joblib_no_memmap      k_means_constrained (n_jobs=10) receives a read-only joblib memmap for arrays > 1MB and its
                        Cython solver fails with "ValueError: buffer source array is read-only" (joblib >= 1.3).
                        We set max_nbytes=None (no memmapping) -> same computation, private copies per worker.
  torch_load_full       torch >= 2.6 defaults torch.load(weights_only=True); the official RQ-VAE checkpoints contain
                        an argparse.Namespace (written for torch 1.13), so loading them needs weights_only=False.
  keep_cuda_visible     finetune.py / test.py overwrite CUDA_VISIBLE_DEVICES ("0,1" / "0,1,2,3") at import time.
                        We keep the value chosen by the pipeline so that GPU placement is configurable.
"""
import os


def joblib_no_memmap():
    import joblib
    if getattr(joblib.Parallel.__init__, "_genrec", False):
        return
    _init = joblib.Parallel.__init__

    def _patched(self, *a, **k):
        k["max_nbytes"] = None
        _init(self, *a, **k)
    _patched._genrec = True
    joblib.Parallel.__init__ = _patched


def torch_load_full():
    import torch
    if getattr(torch.load, "_genrec", False):
        return
    _load = torch.load

    def _load_full(*a, **k):
        k.setdefault("weights_only", False)
        return _load(*a, **k)
    _load_full._genrec = True
    torch.load = _load_full


def keep_cuda_visible():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return
    cls = type(os.environ)
    if getattr(cls.__setitem__, "_genrec", False):
        return
    _set = cls.__setitem__

    def _guard(self, key, value):
        if key == "CUDA_VISIBLE_DEVICES" and key in self:
            if value != self[key]:
                print(f"[genrec] keeping CUDA_VISIBLE_DEVICES={self[key]} (official script asked for {value})",
                      flush=True)
            return
        _set(self, key, value)
    _guard._genrec = True
    cls.__setitem__ = _guard


def run_official_script(script_path, argv, cwd=None, extra_sys_path=()):
    """Execute an official script as __main__ with the given argv (like `python script.py argv...`)."""
    import runpy
    import sys
    for p in reversed([os.path.dirname(script_path), *extra_sys_path]):
        if p not in sys.path:
            sys.path.insert(0, p)
    if cwd:
        os.chdir(cwd)
    sys.argv = [script_path] + [str(a) for a in argv]
    runpy.run_path(script_path, run_name="__main__")


def limit_cuda_memory():
    """Opt-in allocator cap for shared GPUs; unset environment preserves every existing job."""
    value = os.environ.get("GENREC_CUDA_MEMORY_MB")
    if not value:
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA memory cap requested but CUDA is unavailable")
    budget = int(value) * 1024 ** 2
    total = torch.cuda.get_device_properties(0).total_memory
    if not 0 < budget < total:
        raise ValueError("GENREC_CUDA_MEMORY_MB must be positive and below device capacity")
    torch.cuda.set_per_process_memory_fraction(budget / total, device=0)
    print(f"[genrec] CUDA allocator capped at {value} MiB on visible device 0", flush=True)
