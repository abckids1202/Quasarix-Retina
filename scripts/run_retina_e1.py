"""Manual E1 source-weighted binary pilot, matched to D11 fine384."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

import retina_binary as b
import retina_d10_common as c
from retina_boundary_common import validate, CONFIG
from run_retina_d10 import atomic_json
from run_retina_d10a import model_optimizer, settings

E_CONFIG = Path(__file__).resolve().parents[1] / 'configs/retina_e1.json'


def source_weights(rows, cfg):
    counts = Counter(r['source_dataset'] for r in rows)
    if set(counts) != {'APTOS_2019', 'EyePACS', 'MMRDR_CFP'}:
        raise ValueError('Unexpected E1 source population.')
    weights = {s: min(cfg['source_weight_max'], max(cfg['source_weight_min'],
        (len(rows) / (len(counts) * n)) ** cfg['source_weight_power'])) for s,n in counts.items()}
    mean = sum(counts[s] * w for s,w in weights.items()) / len(rows)
    return {s: w / mean for s,w in weights.items()}


def objective(logits, y, sources, weights):
    loss = F.binary_cross_entropy_with_logits(logits.reshape(-1).float(), y.float(), reduction='none')
    return (loss * loss.new_tensor([weights[s] for s in sources])).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'plan', 'cache', 'checkpoint'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--output', type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--confirm-pilot', action='store_true')
    a = p.parse_args()
    if a.confirm_pilot and a.output is None:
        p.error('--output is required for the pilot.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required.')
    cfg = json.loads(E_CONFIG.read_text(encoding='utf-8'))
    if cfg['size'] != 384 or cfg['objective'] != 'source_weighted_binary_cross_entropy':
        raise ValueError('Unsupported E1 recipe.')
    _, record, train, val = validate(a)
    for r in train + ([] if a.smoke else val):
        if b.d1.sha(a.cache / r['relative_path']) != r['sha256']:
            raise ValueError('Cache checksum mismatch.')
    weights = source_weights(train, cfg)
    args = settings(a, cfg['size'])
    b.setup(args)
    model, opt = model_optimizer(a, record['train_val_sha256'])
    signature = {'experiment': cfg['version'], 'runner': b.d1.sha(__file__),
        'config': b.d1.sha(E_CONFIG), 'boundary_config': b.d1.sha(CONFIG),
        'manifest': record['train_val_sha256'], 'plan': b.d1.sha(a.plan / 'plan.json'),
        'checkpoint': c.D6_SHA, 'source_weights': weights}
    seen = 0
    if a.confirm_pilot:
        a.output.mkdir(parents=True, exist_ok=True)
        latest = a.output / 'latest.pt'
        if not latest.exists() and any(a.output.iterdir()):
            raise ValueError('Preserve existing output.')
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

    if a.confirm_pilot and not latest.exists():
        save()
    rows = train[:8] if a.smoke else train
    start = time.monotonic()
    opt.zero_grad(set_to_none=True)
    if seen < len(rows):
        for x, y, sources in b.loader(rows, args, True, 0, seen):
            group_size = min(8, len(rows) - (seen // 8) * 8)
            loss = objective(model(x.cuda()), y.cuda(), sources, weights)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss.')
            (loss * len(y) / group_size).backward()
            seen += len(y)
            if seen % 8 == 0 or seen == len(rows):
                opt.step()
                opt.zero_grad(set_to_none=True)
                if a.confirm_pilot and (seen % 64 == 0 or seen == len(rows)):
                    save()
                if a.confirm_pilot and seen % 256 == 0:
                    print(f'E1 {seen:,}/{len(rows):,}', flush=True)
    if a.smoke:
        print('E1 disposable 8-image smoke passed. No model saved.')
        return
    result = b.evaluate(model, val, args, predictions=a.output / 'predictions.csv')
    atomic_json(a.output / 'metrics.json', {'signature': signature, 'validation': result,
                'seconds': time.monotonic() - start, 'test_evaluated': False})
    print('E1 development evaluation complete.', flush=True)


if __name__ == '__main__':
    main()
