"""Full-vocabulary NLL and full-catalog trie-constrained beam ranking (no sampling)."""
import math
import torch
from torch.nn import functional as F


def trie(codes):
    tree, leaves = {}, {}
    for item, row in enumerate(codes.tolist()):
        path = tuple(row + [1])
        if path in leaves:
            raise ValueError('Target SID collision remains unresolved')
        leaves[path] = item
        for p in range(len(path)):
            tree.setdefault(path[:p], set()).add(path[p])
    return {p: sorted(v) for p, v in tree.items()}, leaves


@torch.no_grad()
def rank(model, batch, tree, leaves, width=20):
    """Batched beam; normalize over ALL target tokens before valid-SID masking."""
    h, t = model.embeddings.weights()
    hidden = model.encode(batch['input_ids'], batch['attention_mask'], h)
    beams = [[((), 0.)] for _ in range(len(hidden))]
    depth = len(next(iter(leaves)))
    for step in range(depth):
        owners, paths, scores = [], [], []
        for u, beam in enumerate(beams):
            for path, score in beam:
                owners.append(u); paths.append(path); scores.append(score)
        owners = torch.tensor(owners, device=hidden.device)
        dec = torch.tensor([[0, *p] for p in paths], device=hidden.device)
        logits = model.decode(dec, hidden[owners], batch['attention_mask'][owners], t)[:, -1]
        logp = F.log_softmax(logits, -1)
        # Keep one device-to-host synchronization per beam step, not per candidate.
        masked = torch.full_like(logp, float('-inf'))
        for r, path in enumerate(paths):
            allowed = tree[path]
            masked[r, allowed] = logp[r, allowed] + scores[r]
        next_beams = []
        offset = 0
        for beam in beams:
            values, indices = masked[offset:offset+len(beam)].flatten().topk(
                min(width, sum(len(tree[p]) for p, _ in beam)))
            values, indices = values.tolist(), indices.tolist()
            next_beams.append([(paths[offset + i // len(t)] + (i % len(t),), score)
                               for i, score in zip(indices, values)])
            offset += len(beam)
        beams = next_beams
    return [[leaves[path] for path, _ in b] for b in beams]


@torch.no_grad()
def evaluate(model, loader, device, frequencies, ranking=False, beam_width=20):
    model.eval()
    total, tokens, examples = 0., 0, 0
    groups = {g: [0, 0., 0.] for g in ('all', 'count_0', 'count_1_5', 'count_6_20', 'count_21_plus')}
    if ranking:
        tree, leaves = trie(model.embeddings.target_codes.cpu())
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss, _ = model(**{k: batch[k] for k in ('input_ids', 'attention_mask', 'labels')})
        count = int(batch['labels'].ne(-100).sum())
        total += float(loss) * count; tokens += count; examples += len(batch['items'])
        if ranking:
            predictions = rank(model, batch, tree, leaves, beam_width)
            for item, preds in zip(batch['items'].tolist(), predictions):
                n = frequencies[item]
                group = 'count_0' if n == 0 else 'count_1_5' if n <= 5 else 'count_6_20' if n <= 20 else 'count_21_plus'
                pos = preds[:10].index(item) + 1 if item in preds[:10] else 0
                for g in ('all', group):
                    groups[g][0] += 1
                    groups[g][1] += bool(pos)
                    groups[g][2] += 1 / math.log2(pos + 1) if pos else 0
    result = dict(token_nll=total/tokens, sequence_nll=total/examples, examples=examples,
                  predicted_tokens=tokens, nll_includes_eos=True)
    if ranking:
        result['ranking'] = {g: dict(queries=n, recall_at_10=r/n if n else None,
                                    ndcg_at_10=d/n if n else None) for g, (n, r, d) in groups.items()}
        result.update(beam_width=beam_width, candidates='all catalog; trie-constrained approximate beam; no seen-item filtering')
    return result
