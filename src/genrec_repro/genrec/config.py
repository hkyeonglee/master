"""YAML configs with inheritance (`base:` str or list, paths relative to the including file) and --set overrides."""
import copy
import os

import yaml

from genrec.common import ROOT

# keys that never change results: excluded from artifact keys (so e.g. moving a job to another GPU reuses outputs)
NON_SEMANTIC = {"gpus", "python", "env", "environ", "master_port", "resume", "wait", "note", "notes", "speed"}


def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(path, overrides=()):
    path = os.path.abspath(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    bases = cfg.pop("base", [])
    if isinstance(bases, str):
        bases = [bases]
    merged = {}
    for b in bases:
        merged = deep_merge(merged, load(os.path.join(os.path.dirname(path), b)))
    cfg = deep_merge(merged, cfg)
    for o in overrides:
        k, v = o.split("=", 1)
        cur = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(v)
    cfg.setdefault("_config_path", path)
    return cfg


def resolve_path(p):
    if p is None:
        return None
    p = os.path.expanduser(str(p))
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def semantic(section):
    """Config section without non-semantic keys (recursively)."""
    if isinstance(section, dict):
        return {k: semantic(v) for k, v in section.items() if k not in NON_SEMANTIC}
    return section
