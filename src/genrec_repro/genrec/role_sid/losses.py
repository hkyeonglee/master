"""Sampled role InfoNCE on hard quantized values with encoder + codebook gradients."""
import numpy as np
import torch
from torch.nn import functional as F


class RelationSampler:
    def __init__(self, relation, seed=42):
        self.ids=np.asarray(relation['eligible']); self.rng=np.random.default_rng(seed)
        self.neighbors={r:np.asarray(relation[r+'_neighbors']) for r in ('h','t')}

    def sample(self, role, anchors=64, negatives=32):
        if negatives < 1: raise ValueError('negatives must be positive')
        rows=[]
        available=[j for j,p in enumerate(self.neighbors[role]) if (p>=0).any()]
        if not available: return np.empty((0,2+negatives),dtype=np.int64)
        for j in self.rng.choice(available,size=anchors,replace=True):
            a=int(self.ids[j]); pos=self.neighbors[role][j];pos=pos[pos>=0]
            allowed=self.ids[~np.isin(self.ids,np.r_[a,pos])]
            if not len(allowed): continue
            rows.append(np.r_[a,self.rng.choice(pos),self.rng.choice(allowed,size=negatives,replace=len(allowed)<negatives)])
        return np.asarray(rows,dtype=np.int64).reshape(-1,2+negatives)


def relation_loss(branch, text, samples, temperature=.1):
    if temperature <= 0: raise ValueError('temperature must be positive')
    if not len(samples): return next(branch.parameters()).sum()*0
    samples=torch.as_tensor(samples,device=text.device,dtype=torch.long)
    unique,inverse=torch.unique(samples,return_inverse=True)
    q=branch.relation_quantize(text[unique])
    q=F.normalize(q,dim=-1)[inverse.reshape(samples.shape)]
    logits=torch.einsum('bd,bnd->bn',q[:,0],q[:,1:])/temperature
    return F.cross_entropy(logits,torch.zeros(len(samples),dtype=torch.long,device=text.device))
