"""Same role InfoNCE; expanded candidate pool, cached negative exclusions."""
import numpy as np
from genrec.role_sid.losses import relation_loss
class RelationSampler:
    def __init__(self,relation,seed=42):
        self.ids=np.asarray(relation['eligible']);self.rng=np.random.default_rng(seed)
        self.neighbors={r:np.asarray(relation[r+'_neighbors']) for r in ('h','t')}
        self.available={r:np.flatnonzero((v>=0).any(axis=1)) for r,v in self.neighbors.items()}
        self.allowed={r:{} for r in ('h','t')}
    def sample(self,role,anchors=64,negatives=32):
        if negatives<1:raise ValueError('negatives must be positive')
        available=self.available[role]
        if not len(available):return np.empty((0,2+negatives),dtype=np.int64)
        rows=[]
        for j in self.rng.choice(available,size=anchors,replace=True):
            a=int(self.ids[j]);pos=self.neighbors[role][j];pos=pos[pos>=0]
            if int(j) not in self.allowed[role]:
                self.allowed[role][int(j)]=self.ids[~np.isin(self.ids,np.r_[a,pos])]
            allowed=self.allowed[role][int(j)]
            if not len(allowed):continue
            rows.append(np.r_[a,self.rng.choice(pos),self.rng.choice(allowed,size=negatives,replace=len(allowed)<negatives)])
        return np.asarray(rows,dtype=np.int64).reshape(-1,2+negatives)
