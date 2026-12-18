import numpy as np
from genrec.common import parse_spec,load_json,dump_json
from genrec.role_sid.evaluate import evaluate


def main():
    from pathlib import Path
    spec=parse_spec();meta=load_json(spec['inputs']['role_index']);codes=np.load(meta['raw_codes']);rel=np.load(meta['relations'])
    result=evaluate(codes['history'],codes['target'],rel)
    result['index_checkpoint_sha256']=meta['checkpoint_sha256']
    result['tokenizer_parameters']=meta['parameters']
    result['behavior_event_fingerprint']=meta.get('behavior_event_fingerprint')
    result['behavior_contract']=meta.get('behavior_contract')
    for role in ('history','target'):
        usage=result[role+'_usage']
        usage['codebook_sizes']=meta['codebook_sizes']
        usage['utilization_per_level']=[a/b for a,b in zip(usage['active_codes_per_level'],meta['codebook_sizes'])]
    dump_json(result,str(Path(spec['out_dir'])/'prefix_report.json'))
if __name__=='__main__':main()
