"""Bounded E2 grade-1/2 ranking pilot with a matched BCE control."""
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import retina_binary as b
import retina_d10_common as c
from retina_boundary_common import validate
from run_retina_d10 import atomic_json
from run_retina_d10a import model_optimizer, settings

CONFIG = Path(__file__).resolve().parents[1] / 'configs/retina_e2.json'


def paired_order(rows, seed):
    rng = np.random.default_rng(seed)
    by_source = defaultdict(lambda: {1: [], 2: []})
    for i, r in enumerate(rows):
        g = int(r['grade'])
        if g in (1, 2):
            by_source[r['source_dataset']][g].append(i)
    pairs, used = [], set()
    for source in sorted(by_source):
        a = list(rng.permutation(by_source[source][1]))
        remaining = list(rng.permutation(by_source[source][2]))
        for i in a:
            j = next((j for j in remaining if rows[j]['group_id'] != rows[i]['group_id']), None)
            if j is None:
                continue
            remaining.remove(j)
            pairs.append([int(i), int(j)])
            used.update((i, j))
    rest = list(rng.permutation([i for i in range(len(rows)) if i not in used]))
    units = pairs + [list(map(int, rest[i:i+2])) for i in range(0, len(rest), 2)]
    # Keep any singleton last so resume always occurs on a batch boundary.
    doubles = [u for u in units if len(u) == 2]
    singles = [u for u in units if len(u) == 1]
    rng.shuffle(doubles)
    order = [i for u in doubles + singles for i in u]
    if sorted(order) != list(range(len(rows))) or not pairs:
        raise ValueError('Invalid paired training order.')
    return [rows[i] for i in order], len(pairs)


def loss_fn(logits, grades, rows, rank_weight):
    z = logits.reshape(-1).float()
    y = (grades >= 2).float()
    loss = F.binary_cross_entropy_with_logits(z, y)
    if (rank_weight and len(rows) == 2 and {int(r['grade']) for r in rows} == {1, 2}
            and rows[0]['source_dataset'] == rows[1]['source_dataset']
            and rows[0]['group_id'] != rows[1]['group_id']):
        neg = 0 if int(rows[0]['grade']) == 1 else 1
        pos = 1 - neg
        loss = loss + rank_weight * F.softplus(z[neg] - z[pos])
    return loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'plan', 'cache', 'checkpoint', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--arm', choices=('control', 'rank'), required=True)
    p.add_argument('--confirm-pilot', action='store_true')
    a = p.parse_args()
    if not a.confirm_pilot:
        p.error('Explicit --confirm-pilot is required.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required.')
    cfg = json.loads(CONFIG.read_text())
    if (cfg['size'], cfg['batch'], cfg['accumulate'], cfg['seed'], cfg['epochs']) != (384, 2, 4, 42, 1):
        raise ValueError('Unexpected E2 recipe.')
    _, record, train, val = validate(a)
    for r in train + val:
        if b.d1.sha(a.cache / r['relative_path']) != r['sha256']:
            raise ValueError('Cache checksum mismatch.')
    ordered, pair_n = paired_order(train, cfg['seed'])
    args = settings(a, cfg['size'])
    b.setup(args)
    model, opt = model_optimizer(a, record['train_val_sha256'])
    sig = {'experiment': cfg['version'], 'arm': a.arm, 'runner': b.d1.sha(__file__),
           'config': b.d1.sha(CONFIG), 'manifest': record['train_val_sha256'],
           'plan': b.d1.sha(a.plan / 'plan.json'), 'checkpoint': c.D6_SHA, 'pairs': pair_n}
    a.output.mkdir(parents=True, exist_ok=True)
    latest = a.output / 'latest.pt'
    if not latest.exists() and any(a.output.iterdir()):
        raise ValueError('Preserve existing output.')
    seen = 0
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['signature'] != sig:
            raise ValueError('Resume signature mismatch.')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        seen = state['seen']
        b.d1.restore_rng(state['rng'], True)
    if not 0 <= seen <= len(ordered) or (seen % 8 and seen != len(ordered)):
        raise ValueError('Invalid optimizer boundary.')

    def save():
        b.d1.save(latest, {'signature': sig, 'model': model.state_dict(),
            'optimizer': opt.state_dict(), 'seen': seen, 'rng': b.d1.rng_state(True)})

    if not latest.exists():
        save()
    grade_rows = [{**r, 'label': r['grade']} for r in ordered]
    dataset = b.d1.FundusDataset(grade_rows, a.cache, args.size, True, args.seed, 0)
    loader = DataLoader(dataset, batch_size=2, sampler=range(seen, len(ordered)), num_workers=args.workers,
        pin_memory=True, timeout=120, generator=torch.Generator().manual_seed(args.seed))
    start = time.monotonic()
    opt.zero_grad(set_to_none=True)
    print(f'E2 {a.arm} resume {seen:,}/{len(ordered):,}; planned pairs={pair_n}', flush=True)
    for x, grades, _ in loader:
        n = len(grades)
        group_size = min(8, len(ordered) - (seen // 8) * 8)
        loss = loss_fn(model(x.cuda()), grades.cuda(), ordered[seen:seen+n],
                       cfg['rank_weight'] if a.arm == 'rank' else 0)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss.')
        (loss * n / group_size).backward()
        seen += n
        if seen % 8 == 0 or seen == len(ordered):
            opt.step()
            opt.zero_grad(set_to_none=True)
            if seen % 64 == 0 or seen == len(ordered):
                save()
            if seen % 256 == 0:
                print(f'E2 {a.arm} {seen:,}/{len(ordered):,}', flush=True)
    result = b.evaluate(model, val, args, predictions=a.output / 'predictions.csv')
    atomic_json(a.output / 'metrics.json', {'signature': sig, 'validation': result,
        'train_source_counts': dict(Counter(r['source_dataset'] for r in train)),
        'seconds': time.monotonic() - start, 'test_evaluated': False})
    print(f'E2 {a.arm} development evaluation complete.', flush=True)


if __name__ == '__main__':
    main()
