"""Bounded disposable GPU probes. No pilot or test inference is launched."""
import argparse
import time
from pathlib import Path

import torch
from torch.nn import functional as F

import retina_binary as b
from retina_boundary_common import validate, ordinal_model, ordinal_loss, grade_rows
from run_retina_d10 import atomic_json
from run_retina_d10a import model_optimizer, settings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'plan', 'cache', 'checkpoint', 'report'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.report.exists():
        raise FileExistsError('Preserve previous smoke reports.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required.')
    cfg, record, train, _ = validate(a)
    # Verify all selected training cache bytes before benchmarking.
    for r in train:
        if b.d1.sha(a.cache / r['relative_path']) != r['sha256']:
            raise ValueError('Training cache changed.')
    results = {}
    for name, size, ordinal in [('D11_384', 384, False), ('D11_512', 512, False), ('D12_384', 384, True)]:
        args = settings(a, size)
        b.setup(args)
        model, opt = (ordinal_model(a, record['train_val_sha256'], cfg) if ordinal
                      else model_optimizer(a, record['train_val_sha256']))
        rows = grade_rows(train[:32]) if ordinal else train[:32]
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.monotonic()
        timed = None
        opt.zero_grad(set_to_none=True)
        for step, (x, y, _) in enumerate(b.loader(rows, args, True), 1):
            out = model(x.cuda())
            loss = (ordinal_loss(out, y.cuda(), cfg) if ordinal else
                    F.binary_cross_entropy_with_logits(out.reshape(-1).float(), y.cuda().float()))
            if not torch.isfinite(loss):
                raise ValueError('Non-finite smoke loss.')
            (loss / cfg['accumulate']).backward()
            if step % cfg['accumulate'] == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
            if step == 4:
                torch.cuda.synchronize()
                timed = time.monotonic()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - timed
        rate = 24 / elapsed
        results[name] = {'batch': 2, 'warmup_images': 8, 'timed_images': 24,
            'images_per_second': rate, 'estimated_training_seconds': len(train) / rate,
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
            'probe_wall_seconds': time.monotonic() - started}
        del model, opt, x, y, out, loss
        torch.cuda.empty_cache()
    report = {'gpu': torch.cuda.get_device_name(0), 'precision': 'fp32',
        'manifest_sha256': record['train_val_sha256'], 'results': results,
        'scope': 'Disposable 32-image probes per arm. Estimates exclude validation and checkpoint I/O; short timings vary.',
        'test_evaluated': False}
    a.report.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.report, report)
    print('Smoke probes passed. Aggregate report saved.')


if __name__ == '__main__':
    main()
