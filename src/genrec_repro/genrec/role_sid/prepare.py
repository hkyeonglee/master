"""Import the exact timestamped Beauty catalog previously analyzed under DualSID."""
from pathlib import Path
import numpy as np
from genrec.common import load_json,dump_json,sha256_file


def beauty(cfg,out_dir,name):
    source=Path(cfg['source_dir']);mapping=load_json(str(source/'id_mapping.json'));raw=load_json(str(source/'sequences_with_timestamps.json'))
    split=load_json(str(source/'split.json'))['users'];items=load_json(str(source/'items.json'))
    asin_to_id={a:j for j,a in enumerate(mapping['item_asins'])};inter={};timestamps={}
    for u in sorted(raw):
        s=[asin_to_id[x['asin']] for x in raw[u]]
        assert s[:-2]==split[u]['train'] and s[-2]==split[u]['validation'] and s[-1]==split[u]['test']
        inter[u]=s;timestamps[u]=[x['timestamp'] for x in raw[u]]
    catalog={str(j):items[a] for j,a in enumerate(mapping['item_asins'])}
    prefix=Path(out_dir)/name
    for suffix,obj in [('inter',inter),('inter_ts',timestamps),('item',catalog)]:dump_json(obj,str(prefix)+'.'+suffix+'.json')
    meta=dict(source=str(source),source_hashes={f:sha256_file(source/f) for f in ['id_mapping.json','split.json','items.json','sequences_with_timestamps.json']},
              item_original_ids=mapping['item_asins'],split='last two held out per user; train prefixes verified against original split.json')
    dump_json(meta,str(prefix)+'.meta.json')
    return meta


def fair_beauty(cfg,out_dir,name):
    from genrec.role_sid.behavior import create_contract
    meta=beauty(cfg,out_dir,name)
    p=Path(out_dir)
    contract=create_contract(load_json(str(p/f'{name}.inter.json')),load_json(str(p/f'{name}.inter_ts.json')),
                             p/f'{name}.item.json',p,name)
    meta['behavior_event_fingerprint']=contract['event_fingerprint']
    dump_json(meta,str(p/f'{name}.meta.json'))
    return meta
