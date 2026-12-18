"""TIGER-orig (Rajput et al., NeurIPS 2023, arXiv 2305.05065) shared pieces for steps 5-6 (configs/v7).

Pre-registration: analysis/tiger_orig/PREREG.md (sec. 6 supersedes sec. 2-4); deviations: DEVIATIONS.md.

Vocabulary (paper Sec. 4: 1024 = 256 x 4 semantic-code tokens + 2000 user tokens):
  0 PAD (= decoder start, T5 convention), 1 EOS (reserved, never a target), 2 + 256*l + c  code c of level l,
  2 + 1024 + u  user token u.  Total 3026.
Input  = [user token] + SID tokens of the last <= 20 history items (target excluded; PREREG sec. 6 item 7). No EOS.
Target = the 4 SID tokens of the next item (paper Sec. 3.2). No EOS (fixed-length decoding).
User token = murmurhash3_x86_32(raw user id string, seed 0) as signed int32, mod 2000 (PREREG sec. 6 item 8;
  same call as third_party/tiger_ref tiger/modeling/dataloader/batch_processors.py BatchProcessor.__call__,
  `murmurhash.hash(str(x)) % 2000`, but on the raw reviewerID instead of the integer index).
Training samples (A4, LETTER-TIGER SeqRecDataset._process_train_data): every prefix of items[:-2] with >= 1 item.

Beam search: our own batched GPU implementation (HF-equivalent for fixed length 4 without EOS; checked against
HF generate in tests/tiger_orig_beam_equiv.py). `unconstrained` = top-K over the full vocabulary at every step
(paper Sec. 4.5: invalid IDs occur and count as misses), `constrained` = prefix trie of valid SIDs.
"""
import math
import struct

import torch

PAD, EOS, OFF = 0, 1, 2
CB, LEVELS, N_USER_TOK = 256, 4, 2000
LEVEL_CH = "abcd"


def vocab_size():
    return OFF + CB * LEVELS + N_USER_TOK


def code_token(level, code):
    return OFF + CB * level + int(code)


def user_token(u):
    return OFF + CB * LEVELS + int(u)


# ----------------------------------------------------------------------------------- murmurhash3 (x86, 32 bit)
def murmurhash3_32(key, seed=0, signed=True):
    data = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    c1, c2, m = 0xCC9E2D51, 0x1B873593, 0xFFFFFFFF
    h = seed & m
    n = len(data) // 4
    for (k,) in struct.iter_unpack("<I", data[:4 * n]):
        k = (k * c1) & m
        k = ((k << 15) | (k >> 17)) & m
        k = (k * c2) & m
        h ^= k
        h = ((h << 13) | (h >> 19)) & m
        h = (h * 5 + 0xE6546B64) & m
    tail = data[4 * n:]
    k = 0
    if len(tail) >= 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (k * c1) & m
        k = ((k << 15) | (k >> 17)) & m
        k = (k * c2) & m
        h ^= k
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & m
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & m
    h ^= h >> 16
    if signed and h >= 1 << 31:
        h -= 1 << 32
    return h


def user_hash_token(raw_user_id, n=N_USER_TOK):
    return murmurhash3_32(str(raw_user_id)) % n   # python % of a signed value is non-negative (= reference repo)


# ----------------------------------------------------------------------------------- index / samples
def parse_index(index):
    """{"iid": ["<a_1>", "<b_2>", "<c_3>", "<d_0>"]} -> {iid(int): (c1, c2, c3, c4)}"""
    out = {}
    for k, toks in index.items():
        assert len(toks) == LEVELS, toks
        codes = []
        for l, t in enumerate(toks):
            assert t.startswith(f"<{LEVEL_CH[l]}_") and t.endswith(">"), t
            codes.append(int(t[3:-1]))
        out[int(k)] = tuple(codes)
    return out


def sid_str(codes):
    return "".join(f"<{LEVEL_CH[l]}_{c}>" for l, c in enumerate(codes))


def tokens_to_sid_str(toks):
    """4 generated token ids -> SID string; a token outside its level block is rendered <x_tokid> (invalid)."""
    s = []
    for l, t in enumerate(toks):
        t = int(t)
        c = t - OFF - CB * l
        s.append(f"<{LEVEL_CH[l]}_{c}>" if 0 <= c < CB else f"<x_{t}>")
    return "".join(s)


def item_tokens(codes):
    return [code_token(l, c) for l, c in enumerate(codes)]


def make_example(utok, hist_items, codes_of, max_his=20):
    h = hist_items[-max_his:] if max_his > 0 else hist_items
    toks = [] if utok is None else [user_token(utok)]   # utok None = no user token (B3, paper Table 8)
    for i in h:
        toks += item_tokens(codes_of[i])
    return toks


def build_split(inter, codes_of, utok_of, split, max_his=20, drop=None, drop_inputs=True):
    """split: train | valid | test. Returns list of (uid, input_tokens, target_item, history_items).
    drop: set of item ids removed (cold start, PREREG sec. 4/6): removed from the training part of every sequence;
    a validation sample whose target is in drop is skipped; with drop_inputs the validation/test inputs are also
    filtered (primary), otherwise test inputs keep the original history (secondary)."""
    drop = drop or set()
    out = []
    for u, seq in inter.items():
        train_part = [i for i in seq[:-2] if i not in drop]
        if split == "train":
            for t in range(1, len(train_part)):
                hist = train_part[:t]
                out.append((u, make_example(utok_of[u], hist, codes_of, max_his), train_part[t], hist[-max_his:]))
        elif split == "valid":
            if seq[-2] in drop or not train_part:
                continue
            hist = train_part
            out.append((u, make_example(utok_of[u], hist, codes_of, max_his), seq[-2], hist[-max_his:]))
        elif split == "test":
            hist = [i for i in seq[:-1] if i not in drop] if drop_inputs else list(seq[:-1])
            if not hist:
                continue
            out.append((u, make_example(utok_of[u], hist, codes_of, max_his), seq[-1], hist[-max_his:]))
        else:
            raise ValueError(split)
    return out


def pad_inputs(examples, device):
    L = max(len(e[1]) for e in examples)
    x = torch.zeros((len(examples), L), dtype=torch.long)
    lens = torch.zeros(len(examples), dtype=torch.long)
    for r, e in enumerate(examples):
        x[r, :len(e[1])] = torch.tensor(e[1])
        lens[r] = len(e[1])
    return x.to(device), lens.to(device)


# ----------------------------------------------------------------------------------- T5X-style Adafactor
def make_adafactor(params, lr, nosync=False):
    """HF Adafactor configured as T5X adafactor.Adafactor defaults (PREREG sec. 6 item 3): multiply_by_parameter_scale
    (scale_parameter=True), no relative step / warmup_init (external lr), decay_rate 0.8 (HF -0.8 = 1 - t^-0.8),
    clipping_threshold 1.0, no momentum (beta1 None), eps (1e-30, 1e-3), weight decay 0, and the T5X factoring rule
    min_dim_size_to_factor = 128 (factor a >= 2-D parameter only when its two largest dims are >= 128)."""
    from transformers.optimization import Adafactor

    class T5XAdafactor(Adafactor):
        @staticmethod
        def _get_options(param_group, param_shape):
            dims = sorted(param_shape, reverse=True)
            factored = len(param_shape) >= 2 and dims[1] >= 128
            return factored, param_group["beta1"] is not None

    class T5XAdafactorNoSync(T5XAdafactor):
        """speed option (recommender.speed.adafactor_nosync): HF _get_lr evaluates max(eps2, RMS) on a CUDA tensor,
        i.e. one GPU->CPU synchronisation per parameter per step. clamp(RMS, min=eps2) gives the same value without
        the sync (bitwise check: tests/tiger_orig_adafactor_equiv.py)."""
        @staticmethod
        def _get_lr(param_group, param_state):
            rel_step_sz = param_group["lr"]
            if param_group["scale_parameter"]:
                return rel_step_sz * torch.clamp(param_state["RMS"], min=param_group["eps"][1])
            return rel_step_sz

    if nosync:
        T5XAdafactor = T5XAdafactorNoSync  # noqa: N806

    return T5XAdafactor(params, lr=lr, eps=(1e-30, 1e-3), clip_threshold=1.0, decay_rate=-0.8, beta1=None,
                        weight_decay=0.0, scale_parameter=True, relative_step=False, warmup_init=False)


def rsqrt_lr(step, base=0.01, warmup=10000):
    """paper Sec. 4: 0.01 for the first 10k steps, then inverse square root decay (T5X rsqrt: 1/sqrt(max(step, 10k)))"""
    return base * math.sqrt(warmup / max(step, warmup))


# ----------------------------------------------------------------------------------- model
def make_model(config_json, seed=None, overrides=None):
    """overrides: T5Config fields to change (e.g. {"d_model": 384} for DIAG B7)"""
    from transformers import T5Config, T5ForConditionalGeneration
    cfg = T5Config.from_pretrained(config_json)
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    cfg.vocab_size = vocab_size()
    cfg.pad_token_id = PAD
    cfg.decoder_start_token_id = PAD
    cfg.eos_token_id = EOS
    cfg.use_cache = False
    if seed is not None:
        torch.manual_seed(seed)
    return T5ForConditionalGeneration(cfg)


# ----------------------------------------------------------------------------------- beam search
class Trie:
    """Dense GPU lookup of allowed level-l codes given the (l)-prefix of valid SIDs."""

    def __init__(self, sids, device):
        self.device = device
        sids = sorted(set(tuple(s) for s in sids))
        self.allow0 = torch.zeros(CB, dtype=torch.bool, device=device)
        nodes = [dict() for _ in range(LEVELS)]  # level l: prefix tuple (len l) -> node id
        for s in sids:
            for l in range(1, LEVELS):
                nodes[l].setdefault(s[:l], len(nodes[l]))
        self.masks = [None] + [torch.zeros((len(nodes[l]), CB), dtype=torch.bool) for l in range(1, LEVELS)]
        for s in sids:
            self.allow0[s[0]] = True
            for l in range(1, LEVELS):
                self.masks[l][nodes[l][s[:l]], s[l]] = True
        self.masks = [None] + [m.to(device) for m in self.masks[1:]]
        # dense prefix -> node tables (levels 1, 2, 3)
        self.t1 = torch.full((CB,), -1, dtype=torch.long)
        self.t2 = torch.full((CB, CB), -1, dtype=torch.long)
        self.t3 = torch.full((CB, CB, CB), -1, dtype=torch.int32)
        for p, n in nodes[1].items():
            self.t1[p[0]] = n
        for p, n in nodes[2].items():
            self.t2[p[0], p[1]] = n
        for p, n in nodes[3].items():
            self.t3[p[0], p[1], p[2]] = n
        self.t1, self.t2, self.t3 = self.t1.to(device), self.t2.to(device), self.t3.to(device)

    def mask(self, level, codes):
        """codes: [N, level] long (codes of the prefix, possibly garbage for dead beams) -> [N, CB] bool"""
        if level == 0:
            return self.allow0.unsqueeze(0).expand(codes.shape[0], CB)
        c = codes.clamp(0, CB - 1)
        if level == 1:
            node = self.t1[c[:, 0]]
        elif level == 2:
            node = self.t2[c[:, 0], c[:, 1]]
        else:
            node = self.t3[c[:, 0], c[:, 1], c[:, 2]].long()
        m = self.masks[level][node.clamp(min=0)]
        return m & (node >= 0).unsqueeze(1)


@torch.no_grad()
def beam_search(model, x, lens, K=20, trie=None):
    """x [B, L] right-padded inputs. Returns tokens [B, K, 4] (long) and scores [B, K] (sum of log-probs, sorted).
    Each step: log_softmax over the full vocabulary of the last decoder position; constrained mode sets tokens
    outside the trie to -inf (no renormalisation, as HF prefix_allowed_tokens_fn); top-K over (beam, token)."""
    from transformers.modeling_outputs import BaseModelOutput
    B, L = x.shape
    attn = (torch.arange(L, device=x.device)[None, :] < lens[:, None]).long()
    enc = model.encoder(input_ids=x, attention_mask=attn).last_hidden_state
    enc = enc.repeat_interleave(K, 0)
    attn_r = attn.repeat_interleave(K, 0)
    V = model.config.vocab_size
    scores = torch.full((B, K), float("-inf"), device=x.device)
    scores[:, 0] = 0.0
    seq = torch.full((B * K, 1), PAD, dtype=torch.long, device=x.device)
    for t in range(LEVELS):
        out = model(encoder_outputs=BaseModelOutput(last_hidden_state=enc), attention_mask=attn_r,
                    decoder_input_ids=seq, use_cache=False)
        logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)  # [B*K, V]
        if trie is not None:
            lo = OFF + CB * t
            codes = seq[:, 1:] - (OFF + CB * torch.arange(t, device=x.device))[None, :]
            m = trie.mask(t, codes)
            masked = torch.full_like(logp, float("-inf"))
            masked[:, lo:lo + CB] = torch.where(m, logp[:, lo:lo + CB], torch.full_like(m, float("-inf"),
                                                                                        dtype=logp.dtype))
            logp = masked
        cand = (scores.view(B * K, 1) + logp).view(B, K * V)
        top, idx = cand.topk(K, dim=1)
        beam = idx // V
        tok = idx % V
        base = (torch.arange(B, device=x.device) * K)[:, None]
        seq = torch.cat([seq[(base + beam).view(-1)], tok.view(-1, 1)], dim=1)
        scores = top
    return seq[:, 1:].view(B, K, LEVELS), scores


def ndcg_hit(ranked, target, ks=(1, 5, 10, 20)):
    out = {}
    for k in ks:
        r = ranked[:k]
        out[f"hit@{k}"] = 1.0 if target in r else 0.0
        out[f"ndcg@{k}"] = sum(1.0 / math.log2(i + 2) for i, p in enumerate(r) if p == target)
    return out
