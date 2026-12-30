"""Bounded, disposable train-only throughput probe. Never writes model weights."""
import argparse
import json
import time
from pathlib import Path

import retina_binary as b
import torch
from torch.nn import functional as F


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'cache', 'init', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--accumulate', type=int, default=4)
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    if a.batch not in range(2, 9) or a.accumulate < 1 or a.workers < 0:
        raise ValueError('Invalid benchmark settings.')
    if a.output.exists():
        raise FileExistsError('Preserve the previous benchmark; choose a new output.')
    a.allow_cpu, a.seed, a.size = False, 42, 384
    b.setup(a)
    _, train, val = b.load_rows(a)
    # Use training images only, including for the inference timing.
    n_batches = 4 * a.accumulate
    subset = train[:a.batch * n_batches]
    if len(subset) != a.batch * n_batches:
        raise ValueError('Insufficient benchmark rows.')
    model = b.initialized(a.init, binary=True).to(a.device)
    final = [p for block in list(model.backbone.features.children())[-2:] for p in block.parameters()]
    for p in model.backbone.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW([{'params': model.backbone.classifier.parameters(), 'lr': 1e-4},
                             {'params': final, 'lr': 1e-5}], weight_decay=1e-4)
    report = {'batch': a.batch, 'accumulate': a.accumulate, 'workers': a.workers,
              'precision': 'fp32_cudnn', 'test_evaluated': False, 'training_rows': len(train),
              'validation_rows': len(val), 'device': torch.cuda.get_device_name(0)}
    for fine in (False, True):
        for p in final:
            p.requires_grad = fine
        b.stage_mode(model, fine)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        count = 0
        opt.zero_grad(set_to_none=True)
        for x, y, _ in b.loader(subset, a, training=True):
            x, y = x.to(a.device), y.to(a.device, dtype=torch.float32)
            loss = F.binary_cross_entropy_with_logits(model(x).reshape(-1), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite benchmark loss.')
            (loss / a.accumulate).backward()
            count += 1
            if count % a.accumulate == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        rate = len(subset) / seconds
        report['fine_tune' if fine else 'head_only'] = {
            'images': len(subset), 'seconds_including_loader_startup': seconds,
            'images_per_second': rate, 'estimated_training_hours_per_epoch': len(train) / rate / 3600,
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20}
    report['limitations'] = 'Short train-only probe; includes loader startup, excludes validation and checkpoint I/O. Rates can vary.'
    a.output.parent.mkdir(parents=True, exist_ok=True)
    b.d1.write_json(a.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
