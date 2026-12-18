"""Train-only expanded KNN; sparse profiles remain explicit rather than invented."""
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from genrec.role_sid.behavior import load_contract
from genrec.role_sid.relations import transitions
from genrec.common import sha256_file
BASE=Path('/data2/home/hklee/ETC/DualSID/scope_expansion')
def main():
    spec=json.loads((BASE/'configs/letter.json').read_text());ins=spec['inputs']
    c,train,ts=load_contract(spec['cfg']['behavior_contract'],ins['item'])
    n=len(json.loads(Path(ins['item']).read_text()))
    ids=np.array(sorted({int(i) for seq in train.values() for i in seq}),dtype=np.int64)
    m,audit=transitions(train,ts,n,window=3,strict_time=True,train_only=True)
    arrays={};coverage={}
    for role,mat in [('h',m),('t',m.T.tocsr())]:
        x=mat[ids].astype(np.float64);norm=np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        x=sparse.diags(1/np.maximum(norm,1e-30))@x
        nh=np.full((len(ids),10),-1,dtype=np.int64);scores=np.zeros((len(ids),10),dtype=np.float32)
        for begin in range(0,len(ids),256):
            sim=np.clip((x[begin:begin+256]@x.T).toarray(),0,1)
            for local,j in enumerate(range(begin,min(begin+256,len(ids)))):
                sim[local,j]=0
                order=np.lexsort((ids,-sim[local]));order=order[sim[local,order]>0][:10]
                nh[j,:len(order)]=ids[order];scores[j,:len(order)]=sim[local,order]
        arrays[role+'_neighbors']=nh;arrays[role+'_scores']=scores
        coverage[role]=dict(nonempty_profiles=int((norm>0).sum()),anchors_with_positive_neighbor=int((nh>=0).any(axis=1).sum()),catalog_coverage=float((nh>=0).any(axis=1).sum()/n),minimum_neighbor_count=int((nh>=0).sum(axis=1).min()))
    incoming=np.asarray(m.sum(axis=0)).ravel();outgoing=np.asarray(m.sum(axis=1)).ravel()
    old=np.flatnonzero((incoming>=20)&(outgoing>=20)&(np.diff(m.indptr)>=5)&(np.diff(m.T.tocsr().indptr)>=5))
    arrays.update(eligible=ids,incoming=incoming,outgoing=outgoing,original_eligible=old,triplets=np.empty((0,3),dtype=np.int64))
    np.savez_compressed(BASE/'relations/relations.npz',**arrays);sparse.save_npz(BASE/'relations/transitions.npz',m)
    sources={k:dict(path=p,sha256=sha256_file(p)) for k,p in [('inter',c['files']['train']['path']),('item',ins['item']),('timestamps',c['files']['timestamps']['path'])]}
    meta=dict(sources=sources,train_only=True,window=3,k=10,strict_time=True,n_items=n,eligible_items=len(ids),original_eligible_items=len(old),behavior_event_fingerprint=c['event_fingerprint'],roles=coverage,**audit)
    (BASE/'relations/relations.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
