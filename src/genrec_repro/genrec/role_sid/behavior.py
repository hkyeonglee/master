"""One immutable allowed interaction set shared by CF, directional supervision, and future generators."""
import hashlib,json
from pathlib import Path
from genrec.common import load_json,dump_json,sha256_file


def create_contract(inter,ts,item_path,out_dir,name):
    root=Path(out_dir);train={u:s[:-2] for u,s in inter.items()};train_ts={u:ts[u][:-2] for u in inter}
    paths=dict(train=root/f'{name}.train.json',timestamps=root/f'{name}.train_ts.json')
    dump_json(train,str(paths['train']));dump_json(train_ts,str(paths['timestamps']))
    digest=hashlib.sha256();dates=[];count=0
    for u in sorted(train):
        for pos,(i,t) in enumerate(zip(train[u],train_ts[u])):
            digest.update((json.dumps([u,pos,i,t],separators=(',',':'))+'\n').encode());dates.append(t);count+=1
    contract=dict(version=1,event_fingerprint=digest.hexdigest(),unique_event_count=count,users=len(train),
                  train_min_timestamp=min(dates),train_max_timestamp=max(dates),max_train_length=max(map(len,train.values())),
                  files={k:dict(path=str(v.resolve()),sha256=sha256_file(v)) for k,v in paths.items()},
                  item_sha256=sha256_file(item_path),split='identical per-user last-two-held-out prefixes; not a global calendar cutoff',
                  forbidden='Validation/Test events must not be read by CF training/evaluation or SID relation construction',
                  generator_policy='Train Generator only on this same train event set; freeze SID before validation/test; no inference-time codebook/CF/relation updates',
                  interpretation='Equal underlying event identities/count/time range; derived pairs and optimization counts are method-specific, not equalized by this contract')
    path=root/f'{name}.behavior_contract.json';dump_json(contract,str(path));return contract


def load_contract(path,item_path=None):
    c=load_json(str(path))
    if c.get('version')!=1:raise ValueError('unsupported behavior contract')
    for record in c['files'].values():
        if sha256_file(record['path'])!=record['sha256']:raise ValueError('behavior source file changed')
    if item_path and sha256_file(item_path)!=c['item_sha256']:raise ValueError('behavior catalog mismatch')
    train=load_json(c['files']['train']['path']);ts=load_json(c['files']['timestamps']['path'])
    digest=hashlib.sha256();count=0
    if set(train)!=set(ts):raise ValueError('behavior timestamp users differ')
    for u in sorted(train):
        if len(train[u])!=len(ts[u]):raise ValueError('behavior timestamps not aligned')
        for pos,(i,t) in enumerate(zip(train[u],ts[u])):
            digest.update((json.dumps([u,pos,i,t],separators=(',',':'))+'\n').encode());count+=1
    if count!=c['unique_event_count'] or digest.hexdigest()!=c['event_fingerprint']:raise ValueError('behavior event fingerprint mismatch')
    return c,train,ts
