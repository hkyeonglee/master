"""Step 4: item -> SID index  (<out>/<name>.index.<tag>.json, LETTER index.json format).

backend:
  generate_indices  official RQ-VAE/generate_indices.py (tokenize.sh) on the step-3 checkpoint. The official script
                    reads <root_path>/alpha{a}-beta{b}/<checkpoint> and writes
                    ./data/<name>/<name>.index.epoch{E}.alpha{a}-beta{b}.json relative to its cwd; we give it a
                    private cwd and rename the result.
  (released / custom backends need no subprocess and are handled in genrec.steps)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from genrec.common import LETTER_DIR, load_json, log, parse_spec  # noqa: E402
from genrec import official_patches as P  # noqa: E402


def main():
    spec = parse_spec()
    out, name, tag = spec["out_dir"], spec["dataset"], spec["cfg"]["tag"]
    P.joblib_no_memmap()
    P.torch_load_full()
    tok = load_json(spec["inputs"]["tokenizer_json"])
    a, b = tok["alpha"], tok["beta"]
    root = os.path.join(out, "root")
    os.makedirs(root, exist_ok=True)
    link = os.path.join(root, f"alpha{a}-beta{b}")
    if not os.path.islink(link):
        os.symlink(tok["run_dir"], link)
    os.makedirs(os.path.join(out, "data", name), exist_ok=True)
    epoch = tok["epochs"]
    argv = ["--dataset", name, "--root_path", root + "/", "--alpha", a, "--beta", b, "--epoch", epoch,
            "--checkpoint", tok["checkpoint"]]
    log("official RQ-VAE/generate_indices.py " + " ".join(map(str, argv)))
    cwd = os.getcwd()
    try:
        P.run_official_script(os.path.join(LETTER_DIR, "RQ-VAE", "generate_indices.py"), argv, cwd=out)
    finally:
        os.chdir(cwd)
    produced = os.path.join(out, "data", name, f"{name}.index.epoch{epoch}.alpha{a}-beta{b}.json")
    final = os.path.join(out, f"{name}.index.{tag}.json")
    os.replace(produced, final)
    with open(final) as f:
        idx = json.load(f)
    log(f"wrote {final} ({len(idx)} items)")


if __name__ == "__main__":
    main()
