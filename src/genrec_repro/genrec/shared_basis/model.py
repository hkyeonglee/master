"""Differentiable token means over frozen, role/stage-specific SID memberships."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5Config, T5ForConditionalGeneration


def vocabulary(index, levels):
    items = sorted(index, key=int)
    lengths = {len(index[i]) for i in items}
    if lengths != {levels + 1}:
        raise ValueError('Expected semantic levels plus one independent collision token')
    keys = sorted({(stage, token) for i in items for stage, token in enumerate(index[i])})
    mapping = {key: n + 2 for n, key in enumerate(keys)}
    codes = torch.tensor([[mapping[(p, t)] for p, t in enumerate(index[i])] for i in items])
    rows, cols = [], []
    for i, row in enumerate(codes):
        for p in range(levels):
            rows.append(int(row[p])); cols.append(i)
    counts = torch.bincount(torch.tensor(rows), minlength=len(mapping) + 2)
    values = 1. / counts[rows].float()
    membership = torch.sparse_coo_tensor([rows, cols], values,
                                       (len(mapping) + 2, len(items))).coalesce()
    return items, codes, membership, {str(v): [p, t] for (p, t), v in mapping.items()}


class RoleEmbeddings(nn.Module):
    def __init__(self, history, target, content, levels, width, mode, seed=42):
        super().__init__()
        if mode not in ('single', 'independent', 'shared', 'frozen'):
            raise ValueError(mode)
        self.mode = mode
        hi, hc, hm, self.history_vocabulary = vocabulary(history, levels)
        ti, tc, tm, self.target_vocabulary = vocabulary(target, levels)
        if hi != ti or len(content) != len(hi):
            raise ValueError('Content and SID catalog must have identical item rows')
        if hi != [str(i) for i in range(len(hi))]:
            raise ValueError('Expected zero-based contiguous item IDs aligned to content')
        self.items = hi
        self.register_buffer('history_codes', hc)
        self.register_buffer('target_codes', tc)
        self.register_buffer('history_membership', hm)
        self.register_buffer('target_membership', tm)
        # Use a private RNG so backbone initialization is identical across all conditions.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.history = nn.Embedding(hm.shape[0], width)
            if mode == 'single':
                if history != target:
                    raise ValueError('Single condition needs identical H/T SID')
                self.target = self.history
            else:
                self.target = nn.Embedding(tm.shape[0], width)
            self.projection = None
            if mode in ('shared', 'frozen'):
                self.register_buffer('content', torch.as_tensor(content, dtype=torch.float32).clone())
                self.projection = nn.Linear(self.content.shape[1], width)
                # Match independent initial effective tables up to FP32 rounding.
                with torch.no_grad():
                    h, t = self.basis()
                    self.history.weight.sub_(h)
                    self.target.weight.sub_(t)
                if mode == 'frozen':
                    self.projection.requires_grad_(False)

    def basis(self):
        common = self.projection(self.content)
        return (torch.sparse.mm(self.history_membership, common),
                torch.sparse.mm(self.target_membership, common))

    def weights(self):
        if self.projection is None:
            return self.history.weight, self.target.weight
        h, t = self.basis()
        return h + self.history.weight, t + self.target.weight


class RoleGenerator(nn.Module):
    def __init__(self, embeddings, config):
        super().__init__()
        self.embeddings = embeddings
        conf = copy.deepcopy(config)
        conf.update(vocab_size=2, tie_word_embeddings=False, use_cache=False,
                    pad_token_id=0, eos_token_id=1, decoder_start_token_id=0)
        self.backbone = T5ForConditionalGeneration(T5Config(**conf))
        # All actual input and output lookups are dynamic, external tables.
        self.backbone.shared = nn.Identity()
        self.backbone.encoder.embed_tokens = nn.Identity()
        self.backbone.decoder.embed_tokens = nn.Identity()
        self.backbone.lm_head = nn.Identity()
        self.scale = self.backbone.config.d_model ** -.5

    def encode(self, input_ids, attention_mask, history_weight):
        return self.backbone.encoder(inputs_embeds=F.embedding(input_ids, history_weight),
            attention_mask=attention_mask, return_dict=True).last_hidden_state

    def decode(self, decoder_ids, hidden, attention_mask, target_weight, decoder_mask=None):
        state = self.backbone.decoder(inputs_embeds=F.embedding(decoder_ids, target_weight),
            attention_mask=decoder_mask, encoder_hidden_states=hidden,
            encoder_attention_mask=attention_mask, use_cache=False, return_dict=True).last_hidden_state
        # Decoder lookup and LM head use this SAME live differentiable target table.
        return F.linear(state * self.scale, target_weight)

    def forward(self, input_ids, attention_mask, labels):
        h, t = self.embeddings.weights()
        hidden = self.encode(input_ids, attention_mask, h)
        shifted = torch.zeros_like(labels)
        shifted[:, 1:] = labels[:, :-1].clamp_min(0)
        mask = torch.cat([torch.ones_like(labels[:, :1]), labels[:, :-1].ne(-100)], 1)
        logits = self.decode(shifted, hidden, attention_mask, t, mask)
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)
        return loss, logits

    def parameter_report(self):
        def storage_elements(buffer):
            if buffer.is_sparse:
                return buffer._indices().numel() + buffer._values().numel()
            return buffer.numel()
        projection = sum(p.numel() for p in self.embeddings.projection.parameters()) if self.embeddings.projection is not None else 0
        total = sum(p.numel() for p in self.parameters())
        return dict(total=total,
                    trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
                    projection=projection,
                    projection_percent_of_independent=100 * projection / (total-projection),
                    backbone=sum(p.numel() for p in self.backbone.parameters()),
                    frozen_buffer_storage_elements=sum(storage_elements(b) for b in self.buffers()))
