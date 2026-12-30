"""Controlled D7: D6 recipe with a train-only square-root positive BCE weight."""
import argparse
from collections import Counter
from pathlib import Path
import time
import json

import torch
from torch.nn import functional as F
import retina_binary as b
from retina_binary import d1, INIT_SHA, initialized, stage_mode, loader, evaluate

def train(a, record, train_rows, val):
    if not 1 <= a.batch <= 8 or a.accumulate < 1 or not 1 <= a.head_epochs < a.epochs or a.patience < 1 or not 0 < a.session_hours <= 10:
        raise ValueError('Invalid batch, stage, epoch, patience or session settings.')
    counts = Counter(int(r['label']) for r in train_rows)
    if set(counts) != {0, 1} or {int(r['label']) for r in val} != {0, 1}:
        raise ValueError('Both classes required in train and validation.')
    positive_weight = min(2.0, max(1.0, (counts[0] / counts[1]) ** 0.5))
    pos_weight = torch.tensor(positive_weight, dtype=torch.float32, device=a.device)
    signature = {'experiment': 'binary-d7-weighted-b1-v1', 'runner_sha256': d1.sha(__file__),
        'binary_code_sha256': d1.sha(b.__file__), 'data_code_sha256': d1.sha(d1.__file__), 'manifest_sha256': record['train_val_sha256'],
        'init_sha256': INIT_SHA, 'size': a.size, 'batch': a.batch, 'accumulate': a.accumulate,
        'seed': a.seed, 'epochs': a.epochs, 'head_epochs': a.head_epochs, 'patience': a.patience,
        'head_lr': 1e-4, 'fine_lr': 1e-5, 'loss': 'sqrt_positive_weight_bce_logits', 'positive_weight': positive_weight, 'threshold': .5,
        'precision': 'fp32_cudnn'}
    a.output.mkdir(parents=True, exist_ok=True)
    latest, best = a.output / 'latest.pt', a.output / 'best_auc.pt'
    if not latest.exists() and any(a.output.iterdir()):
        raise ValueError('Output is nonempty without latest.pt. Preserve it and choose a new output.')
    model = initialized(a.init, binary=True).to(a.device)
    for p in model.backbone.features.parameters():
        p.requires_grad = False
    final_params = [p for block in list(model.backbone.features.children())[-2:] for p in block.parameters()]
    optimizer = torch.optim.AdamW([{'params': model.backbone.classifier.parameters(), 'lr': 1e-4},
                                   {'params': final_params, 'lr': 1e-5}], weight_decay=1e-4)
    cuda = a.device == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    epoch = seen = stale = 0
    loss_sum, best_auc, history = 0., -float('inf'), []
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            raise ValueError('Resume signature mismatch. Preserve this run and use a new output folder.')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        epoch, seen, stale = state['epoch'], state['seen'], state['stale']
        loss_sum, best_auc, history = state['loss_sum'], state['best_auc'], state['history']
        d1.restore_rng(state['rng'], cuda)
        del state

    def checkpoint():
        d1.save(latest, {'signature': signature, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scaler': scaler.state_dict(), 'epoch': epoch, 'seen': seen, 'stale': stale,
            'loss_sum': loss_sum, 'best_auc': best_auc, 'history': history, 'rng': d1.rng_state(cuda)})

    if not latest.exists():
        checkpoint()
    d1.write_json(a.output / 'run_config.json', signature)
    started = time.monotonic()
    effective = a.batch * a.accumulate
    print(f'Binary D7/weighted resume epoch={epoch+1}, seen={seen:,}; effective batch={effective}', flush=True)
    while epoch < a.epochs and stale < a.patience:
        if seen % effective and seen != len(train_rows):
            raise ValueError('Checkpoint not at an optimizer boundary.')
        fine = epoch >= a.head_epochs
        for p in final_params:
            p.requires_grad = fine
        stage_mode(model, fine)
        optimizer.zero_grad(set_to_none=True)
        accum = torch.tensor(loss_sum, device=a.device)
        if seen < len(train_rows):
            for x, y, _ in loader(train_rows, a, True, epoch, seen):
                group_start = (seen // effective) * effective
                group_size = min(effective, len(train_rows) - group_start)
                x, y = x.to(a.device, non_blocking=True), y.to(a.device, dtype=torch.float32, non_blocking=True)
                logits = model(x).reshape(-1)
                loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pos_weight)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite loss; last checkpoint retained.')
                scaler.scale(loss * len(y) / group_size).backward()
                accum += loss.detach() * len(y)
                seen += len(y)
                if seen % effective == 0 or seen == len(train_rows):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if seen % (effective * 100) == 0 or time.monotonic() - started >= a.session_hours * 3600:
                        loss_sum = float(accum)
                        checkpoint()
                        if time.monotonic() - started >= a.session_hours * 3600:
                            d1.write_json(a.output / 'status.json', {'status': 'paused', 'epoch': epoch, 'seen': seen})
                            return 3
                    if seen % (effective * 200) == 0:
                        print(f'epoch {epoch+1}/{a.epochs} {seen:,}/{len(train_rows):,} loss={float(accum)/seen:.4f}', flush=True)
        result = evaluate(model, val, a)
        epoch += 1
        auc = result['roc_auc']
        if auc is None:
            raise ValueError('Validation ROC-AUC unavailable.')
        row = {'epoch': epoch, 'stage': 'fine_tune' if fine else 'head_only',
               'train_loss': float(accum) / seen, 'val': result}
        if auc > best_auc + 1e-4:
            best_auc, stale = auc, 0
            d1.save(best, {'signature': signature, 'model': model.state_dict(), 'epoch': epoch, 'validation': result})
        else:
            stale += 1
        history.append(row)
        d1.write_json(a.output / f'validation_epoch_{epoch:03d}.json', result)
        seen, loss_sum = 0, 0.
        checkpoint()
        d1.write_json(a.output / 'history.json', history)
        print(f"epoch {epoch} val_accuracy={result['accuracy']:.4f} sensitivity={result['sensitivity']:.4f} "
              f"specificity={result['specificity']:.4f} AUC={auc:.4f} patience={stale}/{a.patience}", flush=True)
        if time.monotonic() - started >= a.session_hours * 3600:
            d1.write_json(a.output / 'status.json', {'status': 'paused', 'epoch': epoch, 'seen': 0})
            return 3
    d1.write_json(a.output / 'status.json', {'status': 'completed', 'epochs': epoch, 'best_val_auc': best_auc,
                                           'test_evaluated': False, 'best_sha256': d1.sha(best)})
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'cache', 'init', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--accumulate', type=int, default=4)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--size', type=int, default=384)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--head-epochs', type=int, default=1)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--session-hours', type=float, default=6)
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if not 2 <= a.batch <= 8 or a.accumulate < 1 or a.workers < 0:
        p.error('Invalid batch, accumulation or workers.')
    a.allow_cpu = False
    b.setup(a)
    record, train_rows, val = b.load_rows(a)
    if a.check_only:
        counts = Counter(int(r['label']) for r in train_rows)
        if set(counts) != {0, 1}:
            raise ValueError('Both training classes required.')
        weight = min(2.0, max(1.0, (counts[0] / counts[1]) ** .5))
        result = b.smoke(a, train_rows, val)
        z = torch.tensor([-.5, .5], device=a.device, requires_grad=True)
        loss = F.binary_cross_entropy_with_logits(z, torch.tensor([0., 1.], device=a.device),
            pos_weight=torch.tensor(weight, device=a.device))
        loss.backward()
        if not torch.isfinite(z.grad).all():
            raise ValueError('Non-finite weighted-loss gradient.')
        print(json.dumps({**result, 'positive_weight': weight, 'weighted_loss_check': 'passed'}, indent=2))
        return 0
    return train(a, record, train_rows, val)


if __name__ == '__main__':
    import sys
    sys.exit(main())
