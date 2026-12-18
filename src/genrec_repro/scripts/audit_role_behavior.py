"""Fail-closed equality audit for the controlled LETTER / Joint / Dual comparison."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from genrec import config as C
from genrec.common import sha256_file
from genrec.role_sid.behavior import load_contract
from genrec.role_sid.relations import build
import numpy as np


def main():
    cfgs={k:C.load(ROOT/f'configs/role_sid/fair/{k}.yaml') for k in ('letter','joint','dual')}
    contracts=[load_contract(c['tokenizer']['behavior_contract'])[0] for c in cfgs.values()]
    assert len({c['event_fingerprint'] for c in contracts})==1
    assert len({c['unique_event_count'] for c in contracts})==1
    assert len({(c['train_min_timestamp'],c['train_max_timestamp']) for c in contracts})==1
    assert cfgs['letter']['cf_emb']['backend']=='sasrec_pmixer'
    assert all(cfgs[k]['cf_emb']['backend']=='none' for k in ('joint','dual'))
    assert cfgs['letter']['tokenizer']['model']['alpha']==.01
    assert all(cfgs[k]['tokenizer']['model']['alpha']==0 for k in ('joint','dual'))
    for key in ('epochs','batch_size','seed','lr','weight_decay','init_from_run','relations','cf_alignment_scope'):
        assert len({json.dumps(c['tokenizer'][key],sort_keys=True) for c in cfgs.values()})==1,key
    assert len({c['tokenizer']['model']['beta'] for c in cfgs.values()})==1
    assert len({sha256_file(C.resolve_path(c['text_emb']['path'])) for c in cfgs.values()})==1
    c=contracts[0];base=Path('/data2/home/hklee/ETC/DualSID/fair');base.mkdir(exist_ok=True)
    item=Path(C.resolve_path(cfgs['letter']['data_root']))/'BeautyFairSID/BeautyFairSID.item.json'
    relpath=build(c['files']['train']['path'],item,c['files']['timestamps']['path'],base/'relations',train_only=True,**cfgs['letter']['tokenizer']['relations'])
    rel=np.load(relpath);meta=json.loads((base/'relations/relations.json').read_text())
    assert meta['train_events']==c['unique_event_count']==153776
    assert len(rel['eligible'])==1953
    result=dict(event_fingerprint=c['event_fingerprint'],train_events=c['unique_event_count'],users=c['users'],
                train_min_timestamp=c['train_min_timestamp'],train_max_timestamp=c['train_max_timestamp'],
                eligible_supervision_items=len(rel['eligible']),triplets=len(rel['triplets']),
                all_methods_same_events=True,all_methods_same_time_range=True,shared_behavior_free_initialization=True,
                tokenizer_epochs=cfgs['letter']['tokenizer']['epochs'],diversity_beta=cfgs['letter']['tokenizer']['model']['beta'],
                CF_alignment_only_for_LETTER=True,CF_heldout_evaluation='disabled',CF_maxlen='full Train length (202)',
                generator='not trained yet; must use same Train contract and frozen SID',
                limitations='Per-user leave-two-out, not a global calendar split. Same unique event scope does not imply same derived pair counts or no overfitting.')
    (base/'behavior_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
