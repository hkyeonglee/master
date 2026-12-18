import json,torch
from pathlib import Path
from genrec.shared_basis.train import prepare
from genrec.shared_basis.data import collate
BASE=Path('/data2/home/hklee/ETC/DualSID/scope_expansion')
for mode in ['letter','joint','dual']:
 cfg=json.loads((BASE/f'configs/{mode}_generator.json').read_text());cfg['sid_run']=str(BASE/f'smoke/runs/{mode}/epoch2')
 model,datasets,freq,provenance=prepare(cfg);model=model.cuda()
 batch=collate([datasets['train'][i] for i in range(8)]);batch={k:v.cuda() for k,v in batch.items() if k!='items'}
 loss,_=model(**batch);assert torch.isfinite(loss);loss.backward()
 assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
 print(mode,'T5_INTEGRATION_PASS',float(loss.detach()),provenance['parameters'],flush=True)
 del model;torch.cuda.empty_cache()
