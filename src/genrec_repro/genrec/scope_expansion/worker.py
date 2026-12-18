"""Checkpoint-segment worker and immutable SID export for full-scope ablation."""
import argparse,copy,json,os,time
from pathlib import Path
import numpy as np
import torch
from genrec.common import sha256_file
from genrec.role_sid.model import make_branch
from genrec.scope_expansion.trainer import train
BASE=Path('/data2/home/hklee/ETC/DualSID/scope_expansion')
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');os.replace(tmp,path)
def export(mode,epoch):
    spec=json.loads((BASE/f'configs/{mode}.json').read_text());root=BASE/f'runs/{mode}/epoch{epoch}';root.mkdir(parents=True,exist_ok=True)
    ck=Path(spec['out_dir'])/f'checkpoint_epoch_{epoch:05d}.pt'
    if (root/'manifest.json').exists():return
    state=torch.load(ck,map_location='cpu',weights_only=False);args=state['model_args'];text=np.load(spec['inputs']['emb'])
    old=np.load(BASE/'relations/relations.npz')['original_eligible'];outside=np.setdiff1d(np.arange(len(text)),old)
    train_ids=np.load(BASE/'relations/relations.npz')['eligible'];raw=[];reports={}
    for number,sd in enumerate(state['models']):
        b=make_branch(text.shape[1],np.zeros((len(text),args['e_dim']),np.float32),args).cuda();b.load_state_dict(sd);b.eval()
        codes=[];squared=[]
        with torch.no_grad():
            for begin in range(0,len(text),1024):
                x=torch.tensor(text[begin:begin+1024],device='cuda',dtype=torch.float32);z=b.encoder(x);q=torch.zeros_like(z)
                for layer in b.rq.vq_layers:
                    d=z.square().sum(-1,keepdim=True)+layer.embedding.weight.square().sum(-1)[None,:]-2*z@layer.embedding.weight.T
                    ix=d.argmin(-1);part=layer.embedding(ix);q+=part;z-=part
                ix=b.hard_indices(x);codes.append(ix.cpu().numpy());squared.append((b.decoder(q)-x).square().mean(-1).cpu().numpy())
        values=np.concatenate(codes);mse=np.concatenate(squared);raw.append(values)
        def summarize(ids):
            vals=values[ids];_,counts=np.unique(vals,axis=0,return_counts=True)
            return dict(items=len(ids),unique_semantic_ids=len(counts),duplicate_assignment_fraction=float(1-len(counts)/len(ids)),items_in_colliding_groups_fraction=float(counts[counts>1].sum()/len(ids)),largest_collision=int(counts.max()),mean_reconstruction_mse=float(mse[ids].mean()),used_codes_per_level=[len(np.unique(vals[:,i])) for i in range(vals.shape[1])])
        reports[('history','target')[number] if len(state['models'])==2 else 'single']={name:summarize(ids) for name,ids in [('catalog',np.arange(len(text))),('train_observed',train_ids),('original1953',old),('outside_original1953',outside)]}
        del b
    if len(raw)==1:raw.append(raw[0].copy())
    def index(values,role):
        result={};counts={}
        for i,row in enumerate(values):
            key=tuple(map(int,row));suffix=counts.get(key,0);counts[key]=suffix+1
            result[str(i)]=[f'<{role}_{j}_{v}>' if len(state['models'])==2 else f'<{j}_{v}>' for j,v in enumerate(row)]+[f'<{role}_unique_{suffix}>' if len(state['models'])==2 else f'<unique_{suffix}>']
        return result
    h=root/'history.json';t=root/'target.json';write(h,index(raw[0],'h'));write(t,index(raw[1],'t'));np.savez_compressed(root/'role_codes.npz',history=raw[0],target=raw[1])
    metadata=dict(checkpoint=str(ck),checkpoint_sha256=sha256_file(ck),semantic_levels=len(args['num_emb_list']),branches=len(state['models']),behavior_event_fingerprint=state['behavior_event_fingerprint'],epoch=epoch,history_index=str(h),target_index=str(t),raw_codes=str(root/'role_codes.npz'),disambiguation='Original stable catalog-order suffix; excluded from collision statistics')
    write(root/'role_index.json',metadata);write(root/'collision.json',dict(mode=mode,epoch=epoch,reports=reports,checkpoint_sha256=metadata['checkpoint_sha256'],note='Hard nearest-code semantic SID before unique suffix; not an independent recommendation metric'))
    records={name:dict(path=str(path),sha256=sha256_file(path)) for name,path in [('history_index',h),('index',t),('raw_codes',root/'role_codes.npz'),('role_index',root/'role_index.json')]}
    manifest=dict(steps=dict(tokenizer=dict(status='done'),index=dict(status='done',outputs=records),evaluate=dict(status='done',scope='collision diagnostic only; no recommendation claim'),text_emb=dict(outputs=dict(emb=dict(path=spec['inputs']['emb'],sha256=sha256_file(spec['inputs']['emb']))))))
    write(root/'manifest.json',manifest)
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['letter','joint','dual'],required=True);p.add_argument('--stop-after',type=int,required=True);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','1'):raise ValueError('Only GPU0/1 permitted')
    spec=json.loads((BASE/f'configs/{a.mode}.json').read_text());spec['stop_after']=a.stop_after
    train(spec)
    for epoch in spec['cfg']['milestones']:
        if epoch==a.stop_after and (Path(spec['out_dir'])/f'checkpoint_epoch_{epoch:05d}.pt').exists():export(a.mode,epoch)
    write(BASE/f'runs/{a.mode}/phase_{a.stop_after}.done.json',dict(completed=time.time(),mode=a.mode,epochs=a.stop_after))
if __name__=='__main__':main()
