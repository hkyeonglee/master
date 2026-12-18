"""Fresh lambda=.01 ablation; Dual has separate objectives, optimizers and clipping."""
import copy
import json
import random
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from genrec.common import dump_json,load_json,sha256_file
from genrec.role_sid.model import make_branch,diversity_labels
from genrec.scope_expansion.losses import RelationSampler,relation_loss

MODEL_DEFAULTS=dict(num_emb_list=[256]*3,e_dim=32,layers=[2048,1024,512,256,128,64],dropout_prob=0.,bn=False,
                    loss_type='mse',quant_loss_weight=1.,kmeans_init=True,kmeans_iters=100,
                    sk_epsilons=[0.,0.,.003],sk_iters=50,alpha=.01,beta=.0001,n_clusters=10,sample_strategy='all')


def resolve_initial(cfg):
    if cfg.get('init_checkpoint'):return str(Path(cfg['init_checkpoint']).resolve())
    if cfg.get('init_from_run'):
        manifest=load_json(str(Path(cfg['init_from_run'])/'manifest.json'))
        step=manifest['steps'].get('tokenizer',{})
        if step.get('status')!='done':raise ValueError('E0 tokenizer must complete before continuation')
        tok=load_json(step['outputs']['tokenizer_json']['path'])
        return str(Path(tok['run_dir'])/tok['checkpoint'])
    return None


def fingerprint(inputs):
    return {k:sha256_file(inputs[k]) for k in ('emb','cf','inter','item','inter_ts','behavior_contract','behavior_train','behavior_ts') if inputs.get(k)}


def train(spec):
    cfg=spec['cfg'];ins=spec['inputs'];out=Path(spec['out_dir']);out.mkdir(parents=True,exist_ok=True)
    from genrec.official_patches import limit_cuda_memory
    limit_cuda_memory()
    mode=cfg.get('condition','joint')
    if mode not in ('neutral','letter','letter_control','joint','dual'):raise ValueError('unknown condition')
    seed=int(cfg.get('seed',42));random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    device=torch.device(cfg.get('device','cuda:0'))
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use device=cpu for a diagnostic only')
    torch.set_num_threads(int(cfg.get('threads',4)))
    if cfg.get('behavior_contract') and mode in ('neutral','joint','dual') and ins.get('cf'):
        raise ValueError('directional and neutral methods must not read CF embeddings')
    text=np.load(ins['emb'])
    n_items=len(load_json(ins['item']))
    args={**MODEL_DEFAULTS,**cfg.get('model',{})}
    cf=torch.load(ins['cf'],map_location='cpu',weights_only=False).detach().float().numpy() if ins.get('cf') else np.zeros((n_items,args['e_dim']),dtype=np.float32)
    contract=None
    if cfg.get('behavior_contract'):
        from genrec.role_sid.behavior import load_contract
        contract,_,_=load_contract(cfg['behavior_contract'],ins['item'])
        if mode in ('joint','dual','neutral') and args['alpha']!=0:raise ValueError('directional/neutral conditions must not use CF alignment')
        if mode=='letter':
            if not ins.get('cf') or args['alpha']<=0:raise ValueError('LETTER condition requires CF alignment')
            cf_audit=load_json(str(Path(ins['cf']).parent/'cf_export.json'))
            if cf_audit.get('behavior_event_fingerprint')!=contract['event_fingerprint'] or cf_audit.get('heldout_evaluation')!='disabled':
                raise ValueError('CF was not fitted under the exact common Train contract')
    if text.ndim!=2 or len(text)!=n_items or cf.ndim!=2 or len(cf)!=n_items:raise ValueError('text/CF/catalog row mismatch')
    if not np.isfinite(text).all() or not np.isfinite(cf).all():raise ValueError('non-finite embeddings')
    args={**MODEL_DEFAULTS,**cfg.get('model',{})}
    if cf.shape[1]!=args['e_dim']:raise ValueError('CF dimension must equal latent dimension')
    if len(args['num_emb_list'])!=len(args['sk_epsilons']):raise ValueError('codebook/epsilon length mismatch')
    # Original init_emb hardcodes 256 clusters. Refuse unsupported settings rather than silently patch official code.
    if args['kmeans_init'] and any(x!=256 for x in args['num_emb_list']):raise ValueError('official kmeans initializer supports 256 codes only')
    relation=np.load(ins['relations']);meta=load_json(str(Path(ins['relations']).with_suffix('.json')))
    for key in ('inter','item','timestamps'):
        name='inter_ts' if key=='timestamps' else key
        expected=ins.get('behavior_train',ins['inter']) if key=='inter' else ins.get('behavior_ts',ins['inter_ts']) if key=='timestamps' else ins['item']
        if meta['sources'].get(key,{}).get('sha256')!=sha256_file(expected):raise ValueError('relation source mismatch: '+key)
    if contract and (not meta.get('train_only') or meta['train_events']!=contract['unique_event_count']):
        raise ValueError('directional graph did not use the exact complete Train event set')
    data_hash=fingerprint(ins);initial=resolve_initial(cfg)
    if mode in ('joint','dual','letter_control') and initial is None:raise ValueError('continuation requires a completed E0 checkpoint')
    if cfg.get('require_behavior_free_initialization') and not initial:raise ValueError('common behavior-free initialization is required')
    branch=make_branch(text.shape[1],cf,args)
    if initial:
        source=torch.load(initial,map_location='cpu',weights_only=False)
        if 'input_sha256' not in source:
            if not cfg.get('init_from_run'):
                raise ValueError('official warm start requires init_from_run for input lineage audit')
            run=load_json(str(Path(cfg['init_from_run'])/'manifest.json'))
            prior=load_json(str(Path(run['steps']['tokenizer']['outputs']['tokenizer_json']['path']).parent/'spec.json'))
            for key in ('emb','cf','inter','item'):
                if sha256_file(prior['inputs'][key])!=data_hash[key]:
                    raise ValueError('official E0 input mismatch: '+key)
                if key in ('emb','cf'):
                    recorded=run['steps']['tokenizer'].get('inputs',{}).get(key,{}).get('sha256')
                    if recorded!=data_hash[key]:raise ValueError('missing or changed official E0 recorded input hash: '+key)
            prior_args=vars(source['args']) if hasattr(source['args'],'__dict__') else source['args']
            prior_model={k:prior_args.get(k,v) for k,v in MODEL_DEFAULTS.items()}
            source=dict(input_sha256=data_hash,model_args=prior_model,models=[source['state_dict']])
        neutral_source=source.get('config',{}).get('condition')=='neutral' and source['model_args']['alpha']==0
        if cfg.get('require_behavior_free_initialization'):
            if not neutral_source:raise ValueError('CF-trained or relation-trained initialization is forbidden')
            if {k:v for k,v in source['input_sha256'].items() if k!='cf'}!={k:v for k,v in data_hash.items() if k!='cf'}:
                raise ValueError('common-initialization data lineage mismatch')
        elif source['input_sha256']!=data_hash:raise ValueError('warm-start data/embedding lineage mismatch')
        expand=bool(cfg.get('expand_codebooks_from_initial',False))
        compared_source=dict(source['model_args'])
        if cfg.get('require_behavior_free_initialization') and neutral_source:
            compared_source['alpha']=args['alpha']  # Only the behavior objective changes from the common neutral state.
        if compared_source!=args:
            compatible={k:v for k,v in source['model_args'].items() if k not in ('num_emb_list','sk_epsilons')}=={k:v for k,v in args.items() if k not in ('num_emb_list','sk_epsilons')}
            if not expand or not compatible:raise ValueError('warm-start architecture/loss arguments differ')
        if len(source['models'])!=1:raise ValueError('E0 must have one branch')
        sd=dict(source['models'][0])
        if expand:
            old_levels=len(source['model_args']['num_emb_list'])
            if len(args['num_emb_list'])<=old_levels:raise ValueError('capacity expansion requires additional levels')
            if args['num_emb_list'][:old_levels]!=source['model_args']['num_emb_list'] or args['sk_epsilons'][:old_levels]!=source['model_args']['sk_epsilons']:
                raise ValueError('capacity expansion must preserve original levels and assignment settings')
            for j in range(old_levels,len(args['num_emb_list'])):
                sd[f'rq.vq_layers.{j}.embedding.weight']=sd[f'rq.vq_layers.{j%old_levels}.embedding.weight'].clone()
        branch.load_state_dict(sd)
        for layer in branch.rq.vq_layers:layer.initted=True
    branches=[branch.to(device)]
    if mode=='dual':branches.append(copy.deepcopy(branches[0]))
    tx=torch.tensor(text,dtype=torch.float32,device=device)
    if not initial and args['kmeans_init']:
        with torch.no_grad():branches[0].vq_initialization(tx,use_sk=True)
    params=[p for b in branches for p in b.parameters()]
    optimizers=[torch.optim.AdamW(list(b.parameters()) if mode=='dual' else params,lr=float(cfg.get('lr',.001)),weight_decay=float(cfg.get('weight_decay',.0001))) for b in (branches if mode=='dual' else branches[:1])]
    sampler=RelationSampler(relation,seed)
    weights=cfg.get('role_weights',[.5,.5]);strength=float(cfg.get('relation_strength',1.))
    if len(weights)!=2 or min(weights)<0 or not np.isclose(sum(weights),1):raise ValueError('role_weights must be nonnegative and sum to 1')
    if mode in ('neutral','letter','letter_control'):strength=0.
    epochs=int(cfg.get('epochs',2000));batch=int(cfg.get('batch_size',1024));start=0;history=[]
    checkpoint=out/'checkpoint.pt'
    def save(epoch):
        state=dict(epoch=epoch,models=[b.state_dict() for b in branches],model_args=args,text_dim=text.shape[1],
                   optimizers=[o.state_dict() for o in optimizers],input_sha256=data_hash,config=cfg,initial_checkpoint=initial,
                   python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,sampler_rng=sampler.rng.bit_generator.state,
                   parameter_count=sum(p.numel() for p in params),history=history,initial_parameter_hashes=initial_hashes,behavior_event_fingerprint=contract['event_fingerprint'] if contract else None)
        torch.save(state,str(checkpoint)+'.tmp');Path(str(checkpoint)+'.tmp').replace(checkpoint)
        if epoch+1 in cfg.get('milestones',[]):
            target=out/f'checkpoint_epoch_{epoch+1:05d}.pt'
            if not target.exists():shutil.copy2(checkpoint,target)
    if checkpoint.exists() and cfg.get('resume',True):
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['input_sha256']!=data_hash or state['config']!=cfg:raise ValueError('resume lineage/config mismatch')
        for b,sd in zip(branches,state['models']):
            b.load_state_dict(sd)
            for layer in b.rq.vq_layers:layer.initted=True
        assert len(optimizers)==len(state['optimizers'])
        for opt,sd in zip(optimizers,state['optimizers']):opt.load_state_dict(sd)
        start=state['epoch']+1;history=state['history']
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
        sampler.rng.bit_generator.state=state['sampler_rng']
    initial_hashes=[]
    for b in branches:
        import hashlib
        hh=hashlib.sha256()
        for p in b.parameters():hh.update(p.detach().cpu().numpy().tobytes())
        initial_hashes.append(hh.hexdigest())
    if start:
        initial_hashes=state['initial_parameter_hashes']
    for epoch in range(start,min(epochs,int(spec.get("stop_after",epochs)))):
        epoch_started=time.monotonic()
        for b in branches:b.train()
        labels=[diversity_labels(b) for b in branches]
        order=torch.randperm(n_items,device=device);sums=dict(loss=0.,letter=0.,history=0.,target=0.,reconstruction=0.,cf=0.)
        steps=0
        for begin in range(0,n_items,batch):
            ix=order[begin:begin+batch];x=tx[ix]
            for opt in optimizers:opt.zero_grad(set_to_none=True)
            base=[];recon=[];cfl=[]
            for b,l in zip(branches,labels):
                decoded,vq,_,q=b(x,l,use_sk=True)
                if args['alpha']==0:
                    from torch.nn import functional as F
                    rec=F.mse_loss(decoded,x) if args['loss_type']=='mse' else F.l1_loss(decoded,x)
                    cf_loss=rec*0;total=rec+args['quant_loss_weight']*vq
                elif contract and cfg.get('cf_alignment_scope')=='eligible':
                    from torch.nn import functional as F
                    rec=F.mse_loss(decoded,x) if args['loss_type']=='mse' else F.l1_loss(decoded,x)
                    allowed=torch.as_tensor(relation['eligible'],device=ix.device)
                    keep=torch.isin(ix,allowed)
                    cf_target=torch.as_tensor(cf[ix[keep].cpu().numpy()],device=q.device)
                    cf_loss=b.CF_loss(q[keep],cf_target) if keep.any() else rec*0
                    total=rec+args['quant_loss_weight']*vq+args['alpha']*cf_loss
                else:
                    total,cf_loss,rec,_=b.compute_loss(decoded,vq,ix.cpu(),q,xs=x)
                base.append(total);recon.append(rec);cfl.append(cf_loss)
            base_loss=torch.stack(base).mean();lh=base_loss*0;lt=base_loss*0
            if strength:
                for r,coefficient in enumerate(weights):
                    if not coefficient:continue
                    branch_r=branches[r] if mode=='dual' else branches[0]
                    samples=sampler.sample(('h','t')[r],int(cfg.get('relation_batch_size',64)),int(cfg.get('negatives',32)))
                    value=relation_loss(branch_r,tx,samples,float(cfg.get('temperature',.1)))
                    if r==0:lh=value
                    else:lt=value
            branch_losses=[base[0]+strength*lh,base[1]+strength*lt] if mode=='dual' else [base_loss+strength*(weights[0]*lh+weights[1]*lt)]
            loss=torch.stack(branch_losses).mean()
            if not torch.isfinite(loss):raise ValueError('non-finite loss')
            for j,(objective,opt) in enumerate(zip(branch_losses,optimizers)):
                objective.backward()
                torch.nn.utils.clip_grad_norm_(list(branches[j].parameters()) if mode=='dual' else params,float(cfg.get('grad_clip',10.)))
                opt.step()
            for key,value in [('loss',loss),('letter',base_loss),('history',lh),('target',lt),('reconstruction',torch.stack(recon).mean()),('cf',torch.stack(cfl).mean())]:sums[key]+=float(value.detach())
            steps+=1
        record=dict(epoch=epoch,seconds=time.monotonic()-epoch_started,**{k:v/steps for k,v in sums.items()});history.append(record)
        print(json.dumps(record),flush=True)
        if (epoch+1)%int(cfg.get('save_every',10))==0 or epoch+1==epochs or epoch+1 in cfg.get('milestones',[]) or epoch+1==int(spec.get('stop_after',epochs)):save(epoch)
    if epochs==0 and mode=='neutral':save(-1)
    if not checkpoint.exists():raise ValueError('epochs must be positive except for neutral initialization')
    dump_json(dict(run_dir=str(out),checkpoint=checkpoint.name,condition=mode,branches=len(branches),epochs=epochs,
                   initial_parameter_hashes=initial_hashes,input_sha256=data_hash,model_args=args,
                   parameters=sum(p.numel() for p in params),initial_checkpoint=initial,behavior_event_fingerprint=contract['event_fingerprint'] if contract else None,behavior_objective='none' if mode=='neutral' else 'CF' if mode=='letter' else 'directional',behavior_supervision_anchors=len(relation['eligible']) if contract else None,
                   scope='Controlled LETTER-derived tokenizer; CPU smoke is not baseline reproduction'),str(out/'tokenizer.json'))
    dump_json(history,str(out/'history.json'))
    return str(checkpoint)
