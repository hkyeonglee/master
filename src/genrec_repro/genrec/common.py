"""Small shared helpers (no third-party imports beyond the stdlib so every interpreter can use them)."""
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LETTER_DIR = os.path.join(ROOT, "third_party", "LETTER")
SASREC_DIR = os.path.join(ROOT, "third_party", "SASRec.pytorch")


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_blob_sha1(path):
    """sha1 of a file in git object format (equals the blob id GitHub stores)."""
    with open(path, "rb") as f:
        data = f.read()
    h = hashlib.sha1(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


def sha256_tree(path):
    """sha256 of a file, or of a directory (sorted relative paths + file hashes)."""
    if os.path.isfile(path):
        return sha256_file(path)
    h = hashlib.sha256()
    for dp, dn, fn in sorted(os.walk(path)):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            h.update(os.path.relpath(p, path).encode())
            h.update(sha256_file(p).encode())
    return h.hexdigest()


def stable_hash(obj, n=12):
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def dump_json(obj, path, indent=2):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent, default=str)
    os.replace(tmp, path)


def git_head(path):
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return {"commit": out.stdout.strip(), "dirty_tracked_files": bool(dirty)}
    except Exception as e:  # not a git repo / git missing
        return {"commit": None, "error": str(e)}


def git_ls_tree_blob(repo, relpath):
    """Blob id of `relpath` at HEAD of `repo` (None if absent)."""
    out = subprocess.run(["git", "-C", repo, "ls-tree", "HEAD", relpath], capture_output=True, text=True)
    parts = out.stdout.split()
    return parts[2] if len(parts) >= 3 else None


def log(msg, path=None):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


def parse_spec():
    """Backends are invoked as `python -m genrec.backends.X --spec spec.json`."""
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    a = p.parse_args()
    return load_json(a.spec)


def ensure_root_on_path():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
