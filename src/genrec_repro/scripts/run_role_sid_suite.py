"""Generate the fair CF-vs-Joint-vs-Dual suite; neutral initialization and identical Train contracts."""
import argparse,json,os,subprocess,sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from genrec import config as C


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true');p.add_argument('--seeds',type=int,nargs='+',default=[42])
    p.add_argument('--gpu',type=int,choices=[0,1],default=1);p.add_argument('--memory-mb',type=int,default=8192)
    p.add_argument('--capacity-control',action='store_true');p.add_argument('--output',default='/data2/home/hklee/ETC/DualSID/fair/suite')
    a=p.parse_args()
    if not 0<a.memory_mb<=8192:raise SystemExit('Allocator limit must be in 1..8192 MiB')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);commands=[];files=[]
    for seed in a.seeds:
        for mode in ('neutral','letter','joint','dual')+ (('joint6',) if a.capacity_control else ()):
            cfg=C.load(ROOT/f'configs/role_sid/fair/{"joint" if mode=="joint6" else mode}.yaml');cfg.pop('_config_path',None)
            cfg['run_name']=f'fair_{mode}_s{seed}';cfg['gpus']=str(a.gpu);cfg['tokenizer']['seed']=seed
            if mode!='neutral':cfg['tokenizer']['init_from_run']=f'/data2/home/hklee/ETC/DualSID/fair/runs/fair_neutral_s{seed}'
            if mode=='letter':cfg['cf_emb']['sasrec']['seed']=seed
            if mode=='joint6':
                cfg['tokenizer']['expand_codebooks_from_initial']=True
                cfg['tokenizer']['model']['num_emb_list']=[256]*6
                cfg['tokenizer']['model']['sk_epsilons']=[0.,0.,.003]*2
            for stage in ('cf_emb','tokenizer','index','evaluate'):
                cfg[stage]['gpus']=str(a.gpu);cfg[stage].setdefault('environ',{})['GENREC_CUDA_MEMORY_MB']=str(a.memory_mb)
            path=out/(cfg['run_name']+'.yaml');path.write_text(yaml.safe_dump(cfg,sort_keys=False));files.append(str(path))
            commands.append([sys.executable,'-m','genrec.run','--config',str(path),'--steps','0-4' if mode=='neutral' else '0-4,6'])
    (out/'plan.json').write_text(json.dumps(dict(protocol='fair_shared_train_v1',commands=commands,seeds=a.seeds,gpu=a.gpu,allocator_mb=a.memory_mb,
        warning='CF only for LETTER; Joint/Dual have no CF. One neutral content-only initialization per seed. Six-level Single matches codebook-vector count, not full parameters. Use cron+flock for persistent execution.'),indent=2))
    print(f'Prepared {len(commands)} fair-protocol commands in {out}')
    if a.execute:
        import torch
        if not torch.cuda.is_available():raise SystemExit('CUDA unavailable; run outside sandbox with the specified .venv-letter Python')
        for cmd in commands:subprocess.run(cmd,cwd=ROOT,check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(a.gpu),'GENREC_CUDA_MEMORY_MB':str(a.memory_mb),'PYTHONDONTWRITEBYTECODE':'1'})
if __name__=='__main__':main()
