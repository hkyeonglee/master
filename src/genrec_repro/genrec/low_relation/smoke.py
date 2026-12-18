"""Check fresh initialization, two-optimizer resume, and deployable SID export."""
import json
from pathlib import Path
import torch
from genrec.low_relation.trainer import train
from genrec.low_relation import worker
BASE=worker.BASE;SMOKE=BASE/'smoke';(SMOKE/'configs').mkdir(parents=True,exist_ok=True)
if not (SMOKE/'relations').exists():(SMOKE/'relations').symlink_to(BASE/'relations',target_is_directory=True)
for mode in ['joint','dual']:
 spec=json.loads((BASE/f'configs/{mode}.json').read_text());spec['out_dir']=str(SMOKE/f'runs/{mode}/tokenizer');spec['cfg'].update(epochs=2,save_every=1,milestones=[1,2]);spec['stop_after']=1
 (SMOKE/f'configs/{mode}.json').write_text(json.dumps(spec))
 train(spec);spec['stop_after']=2;train(spec)
 state=torch.load(Path(spec['out_dir'])/'checkpoint_epoch_00002.pt',map_location='cpu',weights_only=False)
 initial=torch.load(state['initial_checkpoint'],map_location='cpu',weights_only=False)
 assert state['epoch']==1 and len(state['history'])==2
 assert state['initial_parameter_hashes']==initial['initial_parameter_hashes']*len(state['models'])
 assert len(state['optimizers'])==(2 if mode=='dual' else 1)
 if mode=='dual':
  for opt in state['optimizers']:assert all(int(v['step'])==24 for v in opt['state'].values())
 worker.BASE=SMOKE;worker.export(mode,2);worker.BASE=BASE
 print('SMOKE_PASS',mode,flush=True)
print('ALL_SMOKE_PASS',flush=True)
