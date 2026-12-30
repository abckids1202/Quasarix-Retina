"""Full-size resumable head-only grade-boundary sampling trial."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import retina_binary as b


def select(rows, count, seed, mode):
    if count > len(rows) or count < 16:
        raise ValueError('Invalid pilot size.')
    rng = np.random.default_rng(seed)
    weights = np.array([2.0 if r['grade'] in ('1', '2') else 1.0 for r in rows])
    probability = weights / weights.sum() if mode == 'boundary' else None
    indices = rng.choice(len(rows), size=count, replace=True, p=probability)
    return [rows[int(i)] for i in indices]


def run(a):
    b.setup(a)
    record, train, val = b.load_rows(a)
    chosen = select(train, a.count, a.seed, a.mode)
    selection_hash = hashlib.sha256('\n'.join(r['relative_path'] for r in chosen).encode()).hexdigest()
    signature = {'experiment': 'binary-d8-boundary-full-e1-v1', 'mode': a.mode,
        'runner_sha256': b.d1.sha(__file__), 'binary_code_sha256': b.d1.sha(b.__file__),
        'manifest_sha256': record['train_val_sha256'], 'init_sha256': b.INIT_SHA,
        'selection_sha256': selection_hash, 'count': a.count, 'seed': a.seed,
        'batch': a.batch, 'accumulate': a.accumulate, 'size': a.size, 'head_lr': 1e-4,
        'loss': 'unweighted_bce_logits', 'sampling': 'with_replacement_grade_1_2_weight_2' if a.mode == 'boundary' else 'uniform_with_replacement'}
    a.output.mkdir(parents=True, exist_ok=True)
    latest = a.output / 'latest.pt'
    if not latest.exists() and any(a.output.iterdir()):
        raise ValueError('Nonempty output without a checkpoint. Preserve the directory.')
    model = b.initialized(a.init, binary=True).to(a.device)
    for p in model.backbone.features.parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(model.backbone.classifier.parameters(), lr=1e-4, weight_decay=1e-4)
    seen, loss_sum = 0, 0.
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            raise ValueError('Pilot resume signature mismatch.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        seen, loss_sum = state['seen'], state['loss_sum']
        b.d1.restore_rng(state['rng'], a.device == 'cuda')
    effective = a.batch * a.accumulate
    if seen % effective and seen != len(chosen):
        raise ValueError('Checkpoint not at an optimizer boundary.')
    def save():
        b.d1.save(latest, {'signature': signature, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'seen': seen, 'loss_sum': loss_sum, 'rng': b.d1.rng_state(a.device == 'cuda')})
    if not latest.exists():
        save()
    b.stage_mode(model, False)
    optimizer.zero_grad(set_to_none=True)
    accumulated = torch.tensor(loss_sum, device=a.device)
    start = time.monotonic()
    if seen < len(chosen):
        for x, y, _ in b.loader(chosen, a, True, 0, seen):
            group_size = min(effective, len(chosen) - (seen // effective) * effective)
            x, y = x.to(a.device), y.to(a.device, dtype=torch.float32)
            loss = F.binary_cross_entropy_with_logits(model(x).reshape(-1).float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite pilot loss.')
            (loss * len(y) / group_size).backward()
            accumulated += loss.detach() * len(y)
            seen += len(y)
            if seen % effective == 0 or seen == len(chosen):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if seen % (effective * 16) == 0 or seen == len(chosen):
                    loss_sum = float(accumulated)
                    save()
                if seen % 1024 == 0:
                    print(f'D8 {a.mode} {seen:,}/{len(chosen):,}', flush=True)
    result = b.evaluate(model, val, a, predictions=a.output / 'predictions.csv')
    result.update(signature=signature, selected_grade_counts=dict(Counter(r['grade'] for r in chosen)),
                  unique_training_images=len({r['relative_path'] for r in chosen}),
                  train_loss=loss_sum / len(chosen), seconds=time.monotonic()-start)
    b.d1.save(a.output / 'head.pt', {'signature': signature, 'model': model.state_dict(), 'epoch': 1,
                                    'validation': result})
    b.d1.write_json(a.output / 'metrics.json', result)
    print(f"D8 {a.mode}: val accuracy={result['accuracy']:.4f} AUC={result['roc_auc']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'cache', 'init', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--mode', choices=['boundary'], default='boundary')
    p.add_argument('--count', type=int, default=56676)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--accumulate', type=int, default=4)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--size', type=int, default=384)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--allow-cpu', action='store_true', help='Synthetic tests only.')
    a = p.parse_args()
    if not 2 <= a.batch <= 8 or a.accumulate < 1 or a.workers < 0:
        p.error('Invalid batch, accumulation or workers.')
    run(a)

if __name__ == '__main__':
    main()
