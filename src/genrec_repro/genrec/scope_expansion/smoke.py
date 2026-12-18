"""Actual-data resumability, immutable SID export, and T5 integration check."""
import copy,json,os
from pathlib import Path
import torch
from genrec.scope_expansion.trainer import train
from genrec.scope_expansion import worker
BASE=worker.BASE
SMOKE=BASE/'smoke';(SMOKE/'configs').mkdir(parents=True,exist_ok=True)
if not (SMOKE/'relations').exists():(SMOKE/'relations').symlink_to(BASE/'relations',target_is_directory=True)
for mode in ['letter','joint','dual']:
 spec=json.loads((BASE/f'configs/{mode}.json').read_text());spec['out_dir']=str(SMOKE/f'runs/{mode}/tokenizer');spec['cfg'].update(epochs=2,save_every=1,milestones=[1,2]);spec['stop_after']=1
 (SMOKE/f'configs/{mode}.json').write_text(json.dumps(spec))
 train(spec)
 before=torch.load(Path(spec['out_dir'])/'checkpoint_epoch_00001.pt',map_location='cpu',weights_only=False)
 spec['stop_after']=2;train(spec)
 after=torch.load(Path(spec['out_dir'])/'checkpoint_epoch_00002.pt',map_location='cpu',weights_only=False)
 assert before['epoch']==0 and after['epoch']==1 and len(after['history'])==2
 initial=torch.load(after['initial_checkpoint'],map_location='cpu',weights_only=False)
 assert after['initial_parameter_hashes']==initial['initial_parameter_hashes']*len(after['models'])
 worker.BASE=SMOKE;worker.export(mode,2);worker.BASE=BASE
 print('SMOKE_PASS',mode,flush=True)
print('ALL_SMOKE_PASS',flush=True)
