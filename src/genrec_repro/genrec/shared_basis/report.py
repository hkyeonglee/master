"""Consolidate matched runs and E3-E2 differences without touching existing results."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);args=p.parse_args()
    root=Path(args.root);rows={}
    for run in sorted((root/'runs').glob('*')):
        if (run/'metrics.json').exists():rows[run.name]=json.loads((run/'metrics.json').read_text())
    differences={}
    if 'e2_dual' in rows:
        for name in ('e3_shared_dual','e3_frozen_basis'):
            if name not in rows:continue
            a,b=rows[name],rows['e2_dual']
            differences[name]={}
            for split in ('validation','test'):
                differences[name][split]={'token_nll':a[split]['token_nll']-b[split]['token_nll']}
                for group in a[split]['ranking']:
                    differences[name][split][group]={}
                    for metric in ('recall_at_10','ndcg_at_10'):
                        x,y=a[split]['ranking'][group][metric],b[split]['ranking'][group][metric]
                        differences[name][split][group][metric]=x-y if x is not None and y is not None else None
            differences[name]['trainable_parameters']=a['parameters']['trainable']-b['parameters']['trainable']
    print(json.dumps(dict(runs=rows,e3_minus_e2=differences),indent=2))


if __name__=='__main__':main()
