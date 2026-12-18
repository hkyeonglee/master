"""Step 1: item text embedding -> <out>/emb.npy  (float32 [N, d], row i = item id i).

encoder:
  llama        official LETTER data_process/amazon_text_emb.py routines (generate_text / generate_item_embedding:
               batch 1, each field encoded separately, masked mean over last_hidden_state, mean over fields).
               Only model loading is ours (dtype configurable; fp32 LLaMA-7B does not fit a 24GB GPU).
  sentence_t5  sentence-transformers encoder (TIGER's choice of encoder family); same per-field mean.
               With cfg.sentence = "tiger_orig" one sentence per item is built by tiger_orig_sentence() (TIGER
               arXiv 2305.05065 Sec. 4: title, price, brand, category -> one sentence; template = assumption A6,
               analysis/tiger_orig/CHECKS.md) and encoded once; the sentences are saved to <out>/sentences.json.
  random       deterministic Gaussian vectors (tests only).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from genrec.common import LETTER_DIR, log, parse_spec  # noqa: E402


def official_module():
    sys.path.insert(0, os.path.join(LETTER_DIR, "data_process"))
    import amazon_text_emb as off  # official file, unmodified
    return off


def _strip_dot(t):
    t = (t or "").strip()
    return t[:-1].rstrip() if t.endswith(".") else t   # undo the trailing "." added by amazon.clean_text


def tiger_orig_sentence(item):
    """A6 (fixed before any result): fields in the order title, price, brand, category; each present field becomes
    "<Name>: <value>"; parts are joined by ". " and the sentence ends with "."; an empty/missing field is omitted.
    title = cleaned title without the trailing period; price = "$%.2f" of the raw 2014 meta price;
    category = first category path of the 2014 meta (s3rec recipe), components joined by ", "."""
    parts = []
    title = _strip_dot(item.get("title", ""))
    if title:
        parts.append(f"Title: {title}")
    price = str(item.get("price", "") or "").strip()
    if price:
        try:
            parts.append(f"Price: ${float(price):.2f}")
        except ValueError:
            parts.append(f"Price: {price}")
    brand = str(item.get("brand", "") or "").strip()
    if brand:
        parts.append(f"Brand: {brand}")
    cats = [c.strip() for c in str(item.get("categories", "") or "").split(",") if c.strip()]
    if cats:
        parts.append("Category: " + ", ".join(cats))
    return ". ".join(parts) + "."


def main():
    spec = parse_spec()
    cfg, out = spec["cfg"], spec["out_dir"]
    name = spec["dataset"]
    fields = cfg.get("fields", ["title", "description"])
    os.makedirs(out, exist_ok=True)
    item_link = os.path.join(out, f"{name}.item.json")
    if not os.path.exists(item_link):
        os.symlink(spec["inputs"]["item"], item_link)
    if cfg.get("sentence") == "tiger_orig":
        return sentence_mode(cfg, out, spec)
    off = official_module()
    item2feature = off.load_data(argparse.Namespace(root=out, dataset=name))
    # == off.preprocess_text(args) when fields == ['title', 'description'] (the official hard-coded list)
    item_text_list = off.generate_text(item2feature, fields)
    enc = cfg.get("encoder", "llama")
    final = os.path.join(out, "emb.npy")
    if enc == "llama":
        import torch
        from transformers import AutoModel, AutoTokenizer
        dtype = getattr(torch, cfg.get("dtype", "float16"))
        device = torch.device("cuda:0")
        args = argparse.Namespace(dataset=name, root=out, plm_name=cfg.get("plm_name", "llama"),
                                  max_sent_len=cfg.get("max_sent_len", 2048), word_drop_ratio=-1, device=device)
        tok = AutoTokenizer.from_pretrained(cfg["model_path"])
        if tok.pad_token_id is None:  # as in the official __main__
            tok.pad_token_id = 0
        try:
            model = AutoModel.from_pretrained(cfg["model_path"], dtype=dtype, low_cpu_mem_usage=True)
        except TypeError:
            model = AutoModel.from_pretrained(cfg["model_path"], torch_dtype=dtype, low_cpu_mem_usage=True)
        model = model.to(device).eval()
        log(f"encoder {cfg['model_path']} dtype={dtype} items={len(item_text_list)} fields={fields}")
        off.generate_item_embedding(args, item_text_list, tok, model, word_drop_ratio=-1)
        produced = os.path.join(out, f"{name}.emb-{args.plm_name}-td.npy")   # official output name
        np.save(final, np.load(produced).astype(np.float32))   # fp16 model -> fp16 array; RQ-VAE casts to float32 anyway
        os.remove(produced)
    elif enc == "sentence_t5":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(cfg["model_path"], device="cuda:0")
        items, texts = zip(*item_text_list)
        order = [None] * len(items)
        for i, t in zip(items, texts):
            order[i] = t
        assert all(t is not None for t in order)
        n_f = max(len(t) for t in order)
        per_field = []
        for f in range(n_f):
            sents = [t[f] if f < len(t) else "" for t in order]
            per_field.append(model.encode(sents, batch_size=cfg.get("batch_size", 64), convert_to_numpy=True,
                                          show_progress_bar=False))
        emb = np.mean(np.stack(per_field, 0), 0).astype(np.float32)
        np.save(final, emb)
    elif enc == "random":
        rng = np.random.default_rng(cfg.get("seed", 0))
        emb = rng.standard_normal((len(item_text_list), cfg.get("dim", 64))).astype(np.float32)
        np.save(final, emb)
    else:
        raise ValueError(f"unknown encoder {enc}")
    emb = np.load(final)
    assert emb.shape[0] == len(item_text_list), emb.shape
    assert np.isfinite(emb).all(), "non-finite embedding values"
    log(f"wrote {final} shape={emb.shape}")


def sentence_mode(cfg, out, spec):
    import json
    from sentence_transformers import SentenceTransformer
    with open(spec["inputs"]["item"]) as f:
        items = json.load(f)
    n = len(items)
    sents = [tiger_orig_sentence(items[str(i)]) for i in range(n)]
    with open(os.path.join(out, "sentences.json"), "w") as f:
        json.dump(sents, f, indent=0, ensure_ascii=False)
    model = SentenceTransformer(cfg["model_path"], device="cuda:0")
    log(f"sentence mode: {n} items, model {cfg['model_path']}, modules {[type(m).__name__ for m in model]}")
    emb = model.encode(sents, batch_size=cfg.get("batch_size", 64), convert_to_numpy=True,
                       show_progress_bar=False).astype(np.float32)   # as returned (sentence-t5 ends in Normalize)
    final = os.path.join(out, "emb.npy")
    np.save(final, emb)
    norms = np.linalg.norm(emb, axis=1)
    assert emb.shape[0] == n and np.isfinite(emb).all()
    log(f"wrote {final} shape={emb.shape} L2 norm min {norms.min():.6f} max {norms.max():.6f}")


if __name__ == "__main__":
    main()
