"""Directed Train counts, raw-count cosine KNN, and fixed opposite-order triplets."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from genrec.common import dump_json, load_json, sha256_file


def transitions(inter, timestamps, n_items, window=3, strict_time=True, train_only=False):
    if window < 1:
        raise ValueError('window must be >=1')
    rows, cols = [], []
    train_events = skipped = 0
    for u, full in inter.items():
        seq = np.asarray(full if train_only else full[:-2], dtype=np.int64)
        train_events += len(seq)
        if len(seq) and ((seq < 0).any() or (seq >= n_items).any()):
            raise ValueError('item outside catalog')
        ts = timestamps.get(u) if timestamps is not None else None
        if strict_time:
            if ts is None or len(ts) != len(full) or any(t is None for t in ts):
                raise ValueError('strict_time requires complete, aligned timestamps; no invented timestamps')
            ts = np.asarray(ts if train_only else ts[:-2])
            if (np.diff(ts) < 0).any():
                raise ValueError('timestamps must be ordered')
        for d in range(1, min(window, len(seq)-1)+1):
            keep = ts[d:] > ts[:-d] if strict_time else np.ones(len(seq)-d, dtype=bool)
            skipped += int((~keep).sum())
            rows.extend(seq[:-d][keep]); cols.extend(seq[d:][keep])
    m = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_items,n_items)).tocsr()
    return m, dict(train_events=train_events, pairs=int(m.sum()), excluded_tied_pairs=skipped)


def cosine(m, ids):
    results = []
    for x in (m, m.T.tocsr()):
        x = x[ids].astype(float)
        norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        x = sparse.diags(1/np.maximum(norm, 1e-30)) @ x
        sim = np.clip((x @ x.T).toarray(), 0, 1)
        np.fill_diagonal(sim, 0)
        results.append(sim)
    return results


def neighbors(sim, ids, k):
    result = np.full((len(ids), k), -1, dtype=np.int64)
    scores = np.zeros((len(ids), k), dtype=np.float32)
    for j, i in enumerate(ids):
        order = [c for c in np.lexsort((ids, -sim[j])) if c != j and sim[j,c] > 0][:k]
        result[j,:len(order)] = ids[order]; scores[j,:len(order)] = sim[j,order]
    return result, scores


def build(inter_path, item_path, ts_path, out_dir, window=3, k=10, min_count=20,
          min_distinct=5, strict_time=True, triplet_margin=.05, max_triplets=50000, seed=42, train_only=False):
    p = Path(out_dir); p.mkdir(parents=True, exist_ok=True)
    inter, item = load_json(inter_path), load_json(item_path)
    if sorted(map(int,item)) != list(range(len(item))):
        raise ValueError('catalog IDs must be contiguous 0..N-1')
    timestamps = load_json(ts_path) if ts_path else None
    m, audit = transitions(inter,timestamps,len(item),window,strict_time,train_only)
    incoming, outgoing = np.asarray(m.sum(axis=0)).ravel(),np.asarray(m.sum(axis=1)).ravel()
    ids = np.flatnonzero((incoming>=min_count)&(outgoing>=min_count)&
                        (np.diff(m.indptr)>=min_distinct)&(np.diff(m.T.tocsr().indptr)>=min_distinct))
    h,t = cosine(m,ids)
    nh, sh = neighbors(h,ids,k); nt,st = neighbors(t,ids,k)
    lookup = {int(i):j for j,i in enumerate(ids)}
    triplets = []
    for j,a in enumerate(ids):
        for b in nh[j]:
            if b < 0: continue
            for c in nt[j]:
                if c < 0 or b == c: continue
                ib,ic = lookup[int(b)],lookup[int(c)]
                if h[j,ib]-h[j,ic] >= triplet_margin and t[j,ic]-t[j,ib] >= triplet_margin:
                    triplets.append((a,b,c))
    triplets = np.asarray(triplets,dtype=np.int64).reshape(-1,3)
    rng = np.random.default_rng(seed)
    if len(triplets)>max_triplets:
        triplets=triplets[np.sort(rng.choice(len(triplets),max_triplets,replace=False))]
    np.savez_compressed(p/'relations.npz',eligible=ids,h_neighbors=nh,t_neighbors=nt,
                        h_scores=sh,t_scores=st,incoming=incoming,outgoing=outgoing,triplets=triplets)
    sparse.save_npz(p/'transitions.npz',m)
    sources={k:dict(path=str(v),sha256=sha256_file(v)) for k,v in
             [('inter',inter_path),('item',item_path),('timestamps',ts_path)] if v}
    meta=dict(sources=sources,window=window,k=k,min_count=min_count,min_distinct=min_distinct,
              strict_time=strict_time,train_only=train_only,eligible_items=len(ids),n_items=len(item),triplets=len(triplets),
              triplet_margin=triplet_margin,triplet_seed=seed,tie_break='item ID',**audit,
              scope='Train-only relation construction; in-sample preservation diagnostic, not independent generalization')
    dump_json(meta,str(p/'relations.json'))
    return str(p/'relations.npz')


def main():
    a=argparse.ArgumentParser();a.add_argument('--inter',required=True);a.add_argument('--item',required=True)
    a.add_argument('--timestamps');a.add_argument('--out',required=True);a.add_argument('--window',type=int,default=3)
    a.add_argument('--k',type=int,default=10);a.add_argument('--min-count',type=int,default=20)
    a.add_argument('--min-distinct',type=int,default=5);a.add_argument('--allow-unknown-time',action='store_true')
    x=a.parse_args();print(build(x.inter,x.item,x.timestamps,x.out,x.window,x.k,x.min_count,x.min_distinct,not x.allow_unknown_time))

if __name__=='__main__': main()
