"""Standalone matched Generator runner. All tokenizer inputs are read-only, hash-checked."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from genrec.common import sha256_file
from genrec.official_patches import limit_cuda_memory
from .data import Prefixes, collate, load_data
from .model import RoleEmbeddings, RoleGenerator
from .evaluate import evaluate


class NotReady(Exception):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n'); os.replace(tmp, path)


def artifacts(run):
    path = Path(run) / 'manifest.json'
    if not path.exists():
        raise NotReady(str(path))
    m = read(path)
    for step in ('tokenizer', 'index', 'evaluate'):
        if m['steps'].get(step, {}).get('status') != 'done':
            raise NotReady(f'{run}: {step} not done')
    outputs = m['steps']['index']['outputs']
    for record in outputs.values():
        if sha256_file(record['path']) != record['sha256']:
            raise ValueError('Final SID artifact hash mismatch')
    return m, outputs


def prepare(cfg):
    # All original experiments must finish before ANY new Generator optimization.
    for run in cfg['wait_for_runs']:
        artifacts(run)
    manifest, outputs = artifacts(cfg['sid_run'])
    metadata = read(outputs['role_index']['path'])
    if metadata['branches'] != (1 if cfg['mode'] == 'single' else 2):
        raise ValueError('Condition and SID role count differ')
    content_record = manifest['steps']['text_emb']['outputs']['emb']
    if sha256_file(content_record['path']) != content_record['sha256']:
        raise ValueError('Frozen content embedding changed')
    if sha256_file(metadata['checkpoint']) != metadata['checkpoint_sha256']:
        raise ValueError('Final tokenizer checkpoint changed')
    contract, train, full, freq = load_data(cfg['behavior_contract'], cfg['full_interactions'])
    if contract['event_fingerprint'] != metadata['behavior_event_fingerprint']:
        raise ValueError('SID and Generator behavior event identities differ')
    provenance = dict(config=cfg, indices=outputs, content=content_record,
                      behavior_event_fingerprint=contract['event_fingerprint'],
                      full_interactions_sha256=sha256_file(cfg['full_interactions']),
                      contract_sha256=sha256_file(cfg['behavior_contract']),
                      tokenizer_checkpoint_sha256=metadata['checkpoint_sha256'],
                      source={p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
                      torch=torch.__version__)
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    torch.manual_seed(cfg['seed']); random.seed(cfg['seed']); np.random.seed(cfg['seed'])
    emb = RoleEmbeddings(read(outputs['history_index']['path']), read(outputs['index']['path']),
                         np.load(content_record['path']), metadata['semantic_levels'],
                         cfg['backbone']['d_model'], cfg['mode'], cfg['seed'])
    model = RoleGenerator(emb, cfg['backbone'])
    datasets = {split: Prefixes(train, full, emb.history_codes, emb.target_codes, split,
                               cfg['max_history']) for split in ('train', 'validation', 'test')}
    provenance.update(fingerprint=fingerprint, parameters=model.parameter_report(),
                      examples={s: len(d) for s, d in datasets.items()},
                      history_vocab_size=len(emb.history.weight), target_vocab_size=len(emb.target.weight),
                      sparse_definition='Target item training-event count: 0, 1-5, 6-20, 21+',
                      initialization='Same E2/E3 materialized H/T weights; shared basis compensated in residuals',
                      training='All train prefixes; no validation/test events in optimizer; best validation token NLL')
    return model, datasets, freq, provenance


def atomic_save(path, state):
    temp = str(path) + '.tmp'
    torch.save(state, temp); os.replace(temp, path)


def run(cfg, dry_run=False):
    model, datasets, freq, provenance = prepare(cfg)
    if dry_run:
        print(json.dumps(provenance, indent=2)); return
    output = Path(cfg['output']); output.mkdir(parents=True, exist_ok=True)
    if (output / 'provenance.json').exists():
        if read(output/'provenance.json')['fingerprint'] != provenance['fingerprint']:
            raise ValueError('Refusing to mix changed configuration, code, or inputs with existing run')
    else:
        write(output/'provenance.json', provenance)
    if (output/'DONE.json').exists():
        return
    device = torch.device(cfg.get('device', 'cuda'))
    if device.type == 'cuda':
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0', '1'):
            raise ValueError('Explicitly select GPU 0 or 1; GPU 2 is forbidden')
        limit_cuda_memory()
        torch.cuda.manual_seed_all(cfg['seed'])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    model.to(device)
    rng = torch.Generator().manual_seed(cfg['seed'])
    loaders = {s: DataLoader(d, batch_size=cfg['batch_size'] if s == 'train' else cfg['eval_batch_size'],
                shuffle=s == 'train', generator=rng if s == 'train' else None,
                collate_fn=collate, num_workers=0) for s, d in datasets.items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                    lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    steps_per_epoch = math.ceil(len(loaders['train']) / cfg['accumulation'])
    total_steps = steps_per_epoch * cfg['epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps*cfg['warmup_ratio']), total_steps)
    start, best, stale = 0, float('inf'), 0
    if (output/'last.pt').exists():
        state = torch.load(output/'last.pt', map_location='cpu', weights_only=False)
        if state['fingerprint'] != provenance['fingerprint']:
            raise ValueError('Resume provenance mismatch')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, best, stale = state['epoch']+1, state['best'], state['stale']
        rng.set_state(state['loader_rng']); torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['random_rng']); np.random.set_state(state['numpy_rng'])
    for epoch in range(start, cfg['epochs']):
        if stale >= cfg['patience']:
            break
        model.train(); optimizer.zero_grad(set_to_none=True)
        running, batches = 0., len(loaders['train'])
        for n, batch in enumerate(loaders['train']):
            batch = {k: v.to(device) for k, v in batch.items() if k != 'items'}
            loss, _ = model(**batch)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite Generator loss')
            # Weight microbatches by examples, including the smaller final batch.
            group_start = (n // cfg['accumulation']) * cfg['accumulation']
            group_examples = min(cfg['batch_size'] * cfg['accumulation'],
                                 len(datasets['train']) - group_start * cfg['batch_size'])
            (loss * len(batch['labels']) / group_examples).backward()
            running += float(loss.detach())
            if (n+1) % cfg['accumulation'] == 0 or n+1 == batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        val = evaluate(model, loaders['validation'], device, freq)
        improved = val['token_nll'] < best
        if improved: best, stale = val['token_nll'], 0
        else: stale += 1
        record = dict(epoch=epoch, train_microbatch_mean_nll=running/batches, validation=val, best=best, stale=stale)
        with (output/'epochs.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     epoch=epoch, best=best, stale=stale, fingerprint=provenance['fingerprint'],
                     loader_rng=rng.get_state(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                     random_rng=random.getstate(), numpy_rng=np.random.get_state())
        if improved: atomic_save(output/'best.pt', dict(model=state['model'], epoch=epoch, best=best,
                                                      fingerprint=provenance['fingerprint']))
        atomic_save(output/'last.pt', state)
    state = torch.load(output/'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(state['model'])
    results = {s: evaluate(model, loaders[s], device, freq, True, cfg['beam_width'])
               for s in ('validation', 'test')}
    results.update(best_epoch=state['epoch'], parameters=provenance['parameters'],
                   fingerprint=provenance['fingerprint'])
    write(output/'metrics.json', results)
    write(output/'DONE.json', dict(metrics=str(output/'metrics.json'), fingerprint=provenance['fingerprint']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True); parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    cfg = read(args.config)
    lock = None
    if not args.dry_run:
        Path(cfg['output']).mkdir(parents=True, exist_ok=True)
        lock = (Path(cfg['output'])/'worker.lock').open('a+')
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Run already locked', flush=True); sys.exit(76)
    try: run(cfg, args.dry_run)
    except NotReady as e:
        print(f'WAIT: {e}', flush=True); sys.exit(76)


if __name__ == '__main__': main()
