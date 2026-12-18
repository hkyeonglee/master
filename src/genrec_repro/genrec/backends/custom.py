"""Run a user-supplied step implementation `package.module:function` (cfg["callable"]); it receives the spec dict
(dataset, out_dir, cfg, inputs) and must write the step's contract outputs into spec["out_dir"]
(for a custom tokenizer: <out_dir>/index.json in LETTER format)."""
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from genrec.common import parse_spec  # noqa: E402

if __name__ == "__main__":
    spec = parse_spec()
    mod, fn = spec["cfg"]["callable"].split(":")
    getattr(importlib.import_module(mod), fn)(spec)
