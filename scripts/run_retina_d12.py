"""Manual, bounded D12 ordinal pilot. No locked-test entry point."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

import retina_binary as b
import retina_d10_common as c
from retina_boundary_common import validate, ordinal_model, ordinal_loss, grade_rows
from run_retina_d10 import atomic_json
from run_retina_d10a import settings


@torch.inference_mode()
def evaluate(model, rows, args, output):
    model.eval()
    scores = []
    for x, _, _ in b.loader(rows, args):
        logits = model(x.cuda()).float()
        if not torch.isfinite(logits).all() or (logits[:, 1:] > logits[:, :-1]).any():
            raise ValueError('Invalid ordinal predictions.')
        scores.extend(logits[:, 1].sigmoid().cpu().tolist())
    if len(scores) != len(rows):
        raise ValueError('Prediction count mismatch.')
    path = output / 'predictions.csv'
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_id', 'source', 'grade', 'target', 'score', 'threshold', 'prediction'])
        for r, s in zip(rows, scores):
            writer.writerow([Path(r['relative_path']).stem, r['source_dataset'], r['grade'],
                             r['label'], s, .5, int(s >= .5)])
    tmp.replace(path)
    return c.metrics(np.array([int(r['label']) for r in rows]),
                     np.array([int(r['grade']) for r in rows]), np.array(scores), .5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'plan', 'cache', 'checkpoint', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--confirm-pilot', action='store_true')
    a = p.parse_args()
    if not a.confirm_pilot:
        p.error('Explicit --confirm-pilot is required for training.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required.')
    cfg, record, train, val = validate(a)
    for r in train + val:
        if b.d1.sha(a.cache / r['relative_path']) != r['sha256']:
            raise ValueError('Training/development cache checksum mismatch.')
    args = settings(a, cfg['d12_size'])
    b.setup(args)
    model, opt = ordinal_model(a, record['train_val_sha256'], cfg)
    signature = {'experiment': 'd12-monotonic-v1', 'runner': b.d1.sha(__file__),
                 'common': b.d1.sha(Path(__file__).with_name('retina_boundary_common.py')),
                 'config': b.d1.sha(Path(__file__).resolve().parents[1] / 'configs/retina_d11_d12.json'),
                 'manifest': record['train_val_sha256'], 'plan': cfg['plan_sha256'],
                 'checkpoint': c.D6_SHA}
    a.output.mkdir(parents=True, exist_ok=True)
    latest = a.output / 'latest.pt'
    if not latest.exists() and any(a.output.iterdir()):
        raise ValueError('Preserve existing output.')
    seen = 0
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            raise ValueError('Resume signature mismatch.')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        seen = state['seen']
        b.d1.restore_rng(state['rng'], True)
    if not 0 <= seen <= len(train) or (seen % 8 and seen != len(train)):
        raise ValueError('Invalid optimizer boundary.')

    def save():
        b.d1.save(latest, {'signature': signature, 'model': model.state_dict(),
                          'optimizer': opt.state_dict(), 'seen': seen, 'rng': b.d1.rng_state(True)})

    if not latest.exists():
        save()
    start = time.monotonic()
    opt.zero_grad(set_to_none=True)
    print(f'D12 resume {seen:,}/{len(train):,}', flush=True)
    if seen < len(train):
        for x, grades, _ in b.loader(grade_rows(train), args, True, 0, seen):
            group_size = min(8, len(train) - (seen // 8) * 8)
            loss = ordinal_loss(model(x.cuda()), grades.cuda(), cfg)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss.')
            (loss * len(grades) / group_size).backward()
            seen += len(grades)
            if seen % 8 == 0 or seen == len(train):
                opt.step()
                opt.zero_grad(set_to_none=True)
                if seen % 64 == 0 or seen == len(train):
                    save()
                if seen % 256 == 0:
                    print(f'D12 {seen:,}/{len(train):,}', flush=True)
    metrics = evaluate(model, val, args, a.output)
    atomic_json(a.output / 'metrics.json', {'signature': signature, 'validation': metrics,
                'seconds': time.monotonic() - start, 'test_evaluated': False})
    print('D12 development evaluation complete.', flush=True)


if __name__ == '__main__':
    main()
