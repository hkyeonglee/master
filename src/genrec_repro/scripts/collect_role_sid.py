"""Collect completed scientific Prefix reports; skips smoke fixtures and incomplete runs."""
import argparse,csv,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',default='/data2/home/hklee/ETC/DualSID/fair/runs');p.add_argument('--out',default='/data2/home/hklee/ETC/DualSID/fair/tokenizer_comparison.csv');a=p.parse_args()
    rows=[]
    for path in sorted(Path(a.runs).glob('*/manifest.json')):
        m=json.loads(path.read_text());step=m.get('steps',{}).get('evaluate',{})
        if step.get('status')!='done' or step.get('backend')!='role_prefix':continue
        report=json.loads(Path(step['outputs']['results']['path']).read_text());tokstep=m['steps']['tokenizer']
        tok=json.loads(Path(tokstep['outputs']['tokenizer_json']['path']).read_text());cfg=m['config_resolved']['tokenizer']
        accuracy=report['strict_prefix_relation_accuracy'];preserve=report['neighbor_prefix_preservation']
        rows.append(dict(run=m['run_name'],behavior_event_fingerprint=report.get('behavior_event_fingerprint'),condition=cfg.get('condition','official_letter'),role_weights=json.dumps(cfg.get('role_weights')),seed=cfg.get('seed',42),parameters=tok.get('parameters',report.get('tokenizer_parameters')),semantic_levels=len(report['history_usage']['active_codes_per_level']),triplets=report['triplet_count'],history_accuracy=accuracy['history'],target_accuracy=accuracy['target'],joint_satisfaction=accuracy['joint_satisfaction'],history_ties=accuracy['history_ties'],target_ties=accuracy['target_ties'],history_prefix_knn_overlap=preserve['h']['prefix_knn_expected_overlap'],target_prefix_knn_overlap=preserve['t']['prefix_knn_expected_overlap'],history_semantic_collision=report['history_usage']['semantic_collision_rate'],target_semantic_collision=report['target_usage']['semantic_collision_rate']))
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    if rows:
        fingerprints={r['behavior_event_fingerprint'] for r in rows}
        if len(fingerprints)!=1 or None in fingerprints:raise ValueError('Refusing to combine unaudited or different behavioral event scopes')
        with out.open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'{len(rows)} completed scientific runs'+(f' -> {out}' if rows else '; no experimental results fabricated'))
if __name__=='__main__':main()
