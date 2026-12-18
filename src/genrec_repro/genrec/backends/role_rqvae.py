"""genrec step-3 adapter; builds audited train relations before Joint/Dual training."""
from pathlib import Path
from genrec.common import parse_spec
from genrec.role_sid.relations import build
from genrec.role_sid.trainer import train


def main():
    spec=parse_spec();cfg=spec['cfg'];ins=spec['inputs']
    from genrec.official_patches import joblib_no_memmap
    joblib_no_memmap()
    relcfg=dict(cfg.get('relations',{}))
    if cfg.get('behavior_contract'):
        from genrec.role_sid.behavior import load_contract
        c,_,_=load_contract(cfg['behavior_contract'],ins['item'])
        ins['behavior_contract']=cfg['behavior_contract']
        ins['behavior_train']=c['files']['train']['path'];ins['behavior_ts']=c['files']['timestamps']['path']
        ins['relations']=build(ins['behavior_train'],ins['item'],ins['behavior_ts'],str(Path(spec['out_dir'])/'relations'),train_only=True,**relcfg)
    else:
        ins['relations']=build(ins['inter'],ins['item'],ins.get('inter_ts'),str(Path(spec['out_dir'])/'relations'),**relcfg)
    train(spec)

if __name__=='__main__': main()
