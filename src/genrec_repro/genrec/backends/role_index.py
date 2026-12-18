"""Role indices with deterministic hard quantization and separate disambiguation suffixes."""
from pathlib import Path
import numpy as np
import torch
from genrec.common import parse_spec,load_json,dump_json,sha256_file
from genrec.role_sid.model import make_branch
from genrec.role_sid.trainer import MODEL_DEFAULTS
from genrec.role_sid.relations import build
from genrec.role_sid.evaluate import evaluate


def export(spec):
    out=Path(spec['out_dir']);out.mkdir(parents=True,exist_ok=True);ins=spec['inputs'];cfg=spec['cfg'];name=spec['dataset']
    from genrec.official_patches import limit_cuda_memory
    limit_cuda_memory()
    tok=load_json(ins['tokenizer_json']);checkpoint=str(Path(tok['run_dir'])/tok['checkpoint'])
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);text=np.load(ins['emb'])
    if 'models' in state:
        args=state['model_args'];states=state['models']
        if state['input_sha256']['emb']!=sha256_file(ins['emb']):raise ValueError('index embeddings differ from training')
    else:
        official=vars(state['args']) if hasattr(state['args'],'__dict__') else state['args']
        args={k:official.get(k,v) for k,v in MODEL_DEFAULTS.items()};states=[state['state_dict']]
        if sha256_file(official['data_path'])!=sha256_file(ins['emb']):raise ValueError('official index text mismatch')
    device=cfg.get('device','cuda:0');cf=np.zeros((len(text),args['e_dim']),dtype=np.float32)
    codes=[]
    for sd in states:
        b=make_branch(text.shape[1],cf,args).to(device);b.load_state_dict(sd);b.eval()
        pieces=[]
        for start in range(0,len(text),int(cfg.get('batch_size',1024))):
            pieces.append(b.hard_indices(torch.tensor(text[start:start+int(cfg.get('batch_size',1024))],dtype=torch.float32,device=device)).cpu().numpy())
        codes.append(np.concatenate(pieces))
    if len(codes)==1:codes.append(codes[0].copy())
    def index(raw,role):
        result={};counts={}
        for i,row in enumerate(raw):
            key=tuple(map(int,row));suffix=counts.get(key,0);counts[key]=suffix+1
            labels=[f'<{role}_{j}_{v}>' if len(states)==2 else f'<{j}_{v}>' for j,v in enumerate(row)]
            result[str(i)]=labels+[f'<{role}_unique_{suffix}>' if len(states)==2 else f'<unique_{suffix}>']
        return result
    tag=cfg.get('tag','role_sid')
    dump_json(index(codes[0],'h'),str(out/f'{name}.history.{tag}.json'))
    dump_json(index(codes[1],'t'),str(out/f'{name}.index.{tag}.json'))
    np.savez_compressed(out/'role_codes.npz',history=codes[0],target=codes[1])
    if cfg.get('behavior_contract'):
        from genrec.role_sid.behavior import load_contract
        contract,_,_=load_contract(cfg['behavior_contract'],ins['item'])
        if state.get('behavior_event_fingerprint')!=contract['event_fingerprint']:raise ValueError('SID checkpoint behavior scope mismatch')
        relation=build(contract['files']['train']['path'],ins['item'],contract['files']['timestamps']['path'],str(out/'relations'),train_only=True,**cfg.get('relations',{}))
    else:
        relation=build(ins['inter'],ins['item'],ins.get('inter_ts'),str(out/'relations'),**cfg.get('relations',{}))
    meta=dict(checkpoint=checkpoint,checkpoint_sha256=sha256_file(checkpoint),relations=relation,semantic_levels=len(args['num_emb_list']),
              branches=len(states),parameters=sum(v.numel() for sd in states for v in sd.values()),codebook_sizes=args['num_emb_list'],history_index=str(out/f'{name}.history.{tag}.json'),target_index=str(out/f'{name}.index.{tag}.json'),
              raw_codes=str(out/'role_codes.npz'),behavior_contract=cfg.get('behavior_contract'),behavior_event_fingerprint=state.get('behavior_event_fingerprint'),disambiguation='stable catalog-order collision suffix; excluded from semantic metrics')
    dump_json(meta,str(out/'role_index.json'))
    return meta


def main():export(parse_spec())
if __name__=='__main__':main()
