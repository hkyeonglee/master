import json,torch
from pathlib import Path
from genrec.shared_basis.train import prepare
from genrec.shared_basis.data import collate
BASE=Path('/data2/home/hklee/ETC/DualSID/low_relation')
for mode in ['joint','dual']:
 cfg=json.loads((BASE/f'configs/{mode}_generator.json').read_text());cfg['sid_run']=str(BASE/f'smoke/runs/{mode}/epoch2')
 model,data,_,provenance=prepare(cfg);model=model.cuda()
 batch=collate([data['train'][i] for i in range(4)]);batch={k:v.cuda() for k,v in batch.items() if k!='items'}
 loss,_=model(**batch);assert torch.isfinite(loss);loss.backward()
 assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
 print(mode,'GENERATOR_INTEGRATION_PASS',float(loss.detach()),flush=True)
 del model;torch.cuda.empty_cache()
