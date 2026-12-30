"""Additive RetinaBench binary D5/B0 and D6/B1. No test inference entry point."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.audit_vendor'))
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F
import train_retina_d1 as d1

LINEAGE = ROOT / 'artifacts/audits/retina-phase2-retry-phash-20261216/phase2_split_manifest.parquet'
GATE = LINEAGE.with_name('gate2_validation.json')
MANIFEST_SHA = 'c7b74850517ce4685b4e2983c882ea26aca741e4edae3e5c2260b0e49a51f6a9'
LINEAGE_SHA = '7a0a94e9a6b1a6b75356caed4d8cd429eee4d53891f58e0bff39e05e1bad79f3'
GATE_SHA = '34d2fcc8e6b96e8335f1f8ce4689483f3f3d63e78014225802be8a65382e1a58'
INIT_SHA = 'f3c6d309a3c5e628e50e81fecab4422c3896c2b2bed9f92741a9e4be6c20152f'
FIELDS = ['relative_path', 'label', 'grade', 'split', 'source_dataset', 'sha256', 'group_id', 'mapping_rule']
EXTRA = {'DDR_official_train', 'DeepDRiD_regular_train'}


def digest_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def binary_grade(value):
    if str(value) not in {'0', '1', '2', '3', '4'}:
        raise ValueError(f'Incompatible grade: {value!r}')
    return int(int(value) >= 2)


def csv_write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def prepare(a):
    """Reuse the audited D1 membership. Export only train/val labels."""
    source = a.data / 'phase6_manifest.csv'
    if d1.sha(source) != MANIFEST_SHA:
        raise ValueError('D1 manifest checksum differs from the reviewed version.')
    gate = json.loads(GATE.read_text(encoding='utf-8'))
    if gate.get('status') != 'passed':
        raise ValueError('Prior group audit did not pass.')
    lineage_hash = d1.sha(LINEAGE)
    if lineage_hash != LINEAGE_SHA or d1.sha(GATE) != GATE_SHA:
        raise ValueError('Reviewed lineage or gate checksum changed.')
    signature = {'version': 'binary-v2', 'd1_sha256': MANIFEST_SHA,
                 'lineage_sha256': lineage_hash, 'gate_sha256': d1.sha(GATE),
                 'builder_sha256': d1.sha(__file__)}
    if a.manifests.exists():
        record = a.manifests / 'manifest_record.json'
        if not record.is_file():
            raise ValueError('Incomplete manifest folder; preserve it and choose a new path.')
        saved = json.loads(record.read_text(encoding='utf-8'))
        if saved['signature'] != signature or d1.sha(a.manifests / 'train_val.csv') != saved['train_val_sha256']:
            raise ValueError('Prepared manifest signature mismatch. Use a new versioned folder.')
        return saved
    rows = list(csv.DictReader(source.open(encoding='utf-8', newline='')))
    lineage = pq.read_table(LINEAGE, columns=['image_id', 'label', 'split', 'split_group_id',
        'patient_id', 'provenance_verified', 'mapping_rule']).to_pylist()
    lookup = {r['image_id']: r for r in lineage}
    if len(lookup) != len(lineage) or Counter(r['split'] for r in rows) != {'train': 56676, 'val': 6616, 'test': 6615}:
        raise ValueError('Unexpected source counts or duplicate lineage IDs.')
    groups, patients, hashes, paths = {}, {}, {}, set()
    accepted, locked, extra = [], 0, 0
    for r in rows:
        path, split = r['relative_path'], r['split']
        p = Path(path)
        if not path.startswith('images/') or p.is_absolute() or '..' in p.parts or path in paths:
            raise ValueError('Unsafe or repeated image path.')
        paths.add(path)
        if not (a.cache / p).is_file():
            raise FileNotFoundError('An image in the reviewed cache is missing.')
        target = binary_grade(r['label'])
        item = lookup.get(p.stem)
        if item:
            if not item['provenance_verified'] or str(item['label']) != r['label'] or item['split'] != split or not item['split_group_id']:
                raise ValueError('Lineage, grade or split mismatch.')
            group = digest_text('group|' + str(item['split_group_id']))
            rule = item['mapping_rule']
            patient = item['patient_id']
        else:
            if split != 'train' or r['source_dataset'] not in EXTRA:
                raise ValueError('Unreviewed source outside approved train-only additions.')
            extra += 1
            group, patient = digest_text('train-only|' + path), None
            rule = 'Prior D1 intake: official source grade 0-4; train only'
        for key, table in ((group, groups), (r['sha256'], hashes)):
            if key in table and table[key] != split:
                raise ValueError('Known group or exact cached image crosses splits.')
            table[key] = split
        if patient is not None and str(patient).strip():
            key = digest_text('patient|' + str(patient))
            if key in patients and patients[key] != split:
                raise ValueError('Known patient crosses splits.')
            patients[key] = split
        if split == 'test':
            locked += 1
            continue
        accepted.append(dict(relative_path=path, label=target, grade=r['label'], split=split,
            source_dataset=r['source_dataset'], sha256=r['sha256'], group_id=group, mapping_rule=rule))
    if extra != 3749 or locked != 6615:
        raise ValueError('Unexpected train-only additions or locked count.')
    tmp = a.manifests.with_name(a.manifests.name + '.building')
    if tmp.exists():
        raise ValueError('Incomplete previous build exists; inspect it before retrying.')
    tmp.mkdir(parents=True)
    csv_write(tmp / 'train_val.csv', accepted)
    summary = {'signature': signature, 'train_val_sha256': d1.sha(tmp / 'train_val.csv'),
        'counts': {s: dict(Counter(str(r['label']) for r in accepted if r['split'] == s)) for s in ('train', 'val')},
        'grade_counts': {s: dict(Counter(str(r['grade']) for r in accepted if r['split'] == s)) for s in ('train', 'val')},
        'locked_test_rows': locked, 'train_only_additions_without_phase2_groups': extra,
        'known_cross_split_groups': 0, 'test_evaluated': False,
        'limitations': 'Unknown patient IDs and heuristic duplicate screening limit independence; inherited source mappings retain prior audit limitations.'}
    d1.write_json(tmp / 'manifest_record.json', summary)
    tmp.rename(a.manifests)
    return summary


def load_rows(a):
    record = json.loads((a.manifests / 'manifest_record.json').read_text(encoding='utf-8'))
    path = a.manifests / 'train_val.csv'
    if d1.sha(path) != record['train_val_sha256']:
        raise ValueError('Binary manifest checksum mismatch.')
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if any(r['split'] not in ('train', 'val') or binary_grade(r['grade']) != int(r['label']) for r in rows):
        raise ValueError('Invalid binary manifest.')
    return record, [r for r in rows if r['split'] == 'train'], [r for r in rows if r['split'] == 'val']


class Model(nn.Module):
    def __init__(self, outputs=5):
        super().__init__()
        from torchvision.models import efficientnet_b0
        self.backbone = efficientnet_b0(weights=None)
        self.backbone.classifier[1] = nn.Linear(self.backbone.classifier[1].in_features, outputs)

    def forward(self, x):
        x = (x + 1) / 2
        mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
        std = x.new_tensor([.229, .224, .225])[None, :, None, None]
        return self.backbone((x - mean) / std)


def initialized(path, binary=False):
    if d1.sha(path) != INIT_SHA:
        raise ValueError('D2 initialization checksum mismatch.')
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = Model(5)
    model.load_state_dict(state['model'], strict=True)
    if binary:
        model.backbone.classifier[1] = nn.Linear(model.backbone.classifier[1].in_features, 1)
    return model


def metrics(y, scores, threshold=.5):
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    if len(y) == 0 or not np.isfinite(scores).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('Invalid evaluation inputs.')
    pred = scores >= threshold
    tp, tn = int(((y == 1) & pred).sum()), int(((y == 0) & ~pred).sum())
    fp, fn = int(((y == 0) & pred).sum()), int(((y == 1) & ~pred).sum())
    ratio = lambda a, b: a / b if b else None
    sens, spec = ratio(tp, tp + fn), ratio(tn, tn + fp)
    both = len(np.unique(y)) == 2
    return {'n': len(y), 'threshold': threshold, 'accuracy': (tp + tn) / len(y),
        'majority_baseline': float(max(np.mean(y), 1 - np.mean(y))), 'sensitivity': sens,
        'specificity': spec, 'balanced_accuracy': (sens + spec) / 2 if both else None,
        'precision': ratio(tp, tp + fp), 'f1': ratio(2 * tp, 2 * tp + fp + fn),
        'roc_auc': float(roc_auc_score(y, scores)) if both else None,
        'pr_auc': float(average_precision_score(y, scores)) if both else None,
        'confusion': {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}}


def loader(rows, a, training=False, epoch=0, seen=0):
    args = argparse.Namespace(cache=a.cache, size=a.size, seed=a.seed, batch=a.batch,
                              workers=a.workers, device=a.device)
    return d1.make_loader(rows, args, training, epoch, seen)


@torch.inference_mode()
def evaluate(model, rows, a, aggregate=False, predictions=None):
    model.eval()
    truth, scores, grades, sources = [], [], [], []
    for x, y, src in loader(rows, a):
        out = model(x.to(a.device, non_blocking=True)).float()
        prob = out.softmax(1)[:, 2:].sum(1) if aggregate else out.reshape(-1).sigmoid()
        if not torch.isfinite(prob).all():
            raise RuntimeError('Non-finite validation predictions.')
        truth.extend(y.tolist())
        scores.extend(prob.cpu().tolist())
        sources.extend(src)
    grades = [int(r['grade']) for r in rows]
    result = metrics(truth, scores)
    for key, values in [('by_source', sources), ('by_grade', grades)]:
        result[key] = {}
        for value in sorted(set(values)):
            ids = [i for i, v in enumerate(values) if v == value]
            result[key][str(value)] = metrics([truth[i] for i in ids], [scores[i] for i in ids])
    if predictions:
        with predictions.open('w', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            w.writerow(['image_id', 'source', 'grade', 'target', 'score', 'threshold', 'prediction'])
            for r, y, g, s, src in zip(rows, truth, grades, scores, sources):
                w.writerow([Path(r['relative_path']).stem, src, g, y, s, .5, int(s >= .5)])
    result.update(split='val', test_evaluated=False)
    return result


def setup(a):
    a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.device != 'cuda' and not a.allow_cpu:
        raise RuntimeError('CUDA required. Activate the GPU environment.')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.device == 'cuda':
        torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False


def stage_mode(model, fine):
    model.train()
    model.backbone.features.eval()  # Do not update frozen batch-normalization statistics.
    if fine:
        for block in list(model.backbone.features.children())[-2:]:
            block.train()


def train(a, record, train_rows, val):
    if not 1 <= a.batch <= 8 or a.accumulate < 1 or not 1 <= a.head_epochs < a.epochs or a.patience < 1 or not 0 < a.session_hours <= 10:
        raise ValueError('Invalid batch, stage, epoch, patience or session settings.')
    counts = Counter(int(r['label']) for r in train_rows)
    if set(counts) != {0, 1} or {int(r['label']) for r in val} != {0, 1}:
        raise ValueError('Both classes required in train and validation.')
    signature = {'experiment': 'binary-d6-b1-v1', 'runner_sha256': d1.sha(__file__),
        'data_code_sha256': d1.sha(d1.__file__), 'manifest_sha256': record['train_val_sha256'],
        'init_sha256': INIT_SHA, 'size': a.size, 'batch': a.batch, 'accumulate': a.accumulate,
        'seed': a.seed, 'epochs': a.epochs, 'head_epochs': a.head_epochs, 'patience': a.patience,
        'head_lr': 1e-4, 'fine_lr': 1e-5, 'loss': 'unweighted_bce_logits', 'threshold': .5,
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
    print(f'Binary D6/B1 resume epoch={epoch+1}, seen={seen:,}; effective batch={effective}', flush=True)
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
                loss = F.binary_cross_entropy_with_logits(logits.float(), y)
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


def smoke(a, train_rows, val):
    """Bounded forward/backward and checkpoint round trip; no dataset training."""
    marker = json.loads((a.cache / 'prepared.json').read_text(encoding='utf-8'))
    if marker.get('manifest') != MANIFEST_SHA:
        raise ValueError('Cache marker differs from the reviewed manifest.')
    for row in train_rows + val:
        if d1.sha(a.cache / row['relative_path']) != row['sha256']:
            raise ValueError('Cached image checksum mismatch.')
    if a.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    model = initialized(a.init, binary=True).to(a.device)
    x, y, _ = next(iter(loader(train_rows[:a.batch], a)))
    x, y = x.to(a.device), y.to(a.device, dtype=torch.float32)
    for p in model.backbone.features.parameters():
        p.requires_grad = False
    for block in list(model.backbone.features.children())[-2:]:
        for p in block.parameters():
            p.requires_grad = True
    stage_mode(model, True)
    if a.device == 'cuda':
        torch.cuda.synchronize()
    start = time.monotonic()
    z = model(x).reshape(-1)
    loss = F.binary_cross_entropy_with_logits(z.float(), y)
    loss.backward()
    if a.device == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise RuntimeError('Non-finite smoke-test loss or gradient.')
    measured = torch.cuda.max_memory_allocated() / 2**20 if a.device == 'cuda' else None
    import io
    buf = io.BytesIO()
    torch.save({'model': model.state_dict(), 'epoch': 0}, buf)
    buf.seek(0)
    model.load_state_dict(torch.load(buf, map_location=a.device, weights_only=True)['model'], strict=True)
    test = metrics([0, 0, 1, 1], [.1, .7, .4, .9])
    assert test['confusion'] == {'tp': 1, 'tn': 1, 'fp': 1, 'fn': 1}
    return {'status': 'passed', 'device': a.device, 'batch': len(y), 'input_shape': list(x.shape),
            'target_dtype': str(y.dtype), 'loss': float(loss.detach()), 'peak_allocated_mib': measured,
            'precision': 'fp32_cudnn', 'single_batch_compute_seconds': elapsed,
            'checkpoint_roundtrip': True, 'metric_test': True, 'train_rows': len(train_rows),
            'validation_rows': len(val), 'test_evaluated': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'check', 'd5', 'd6', 'evaluate'])
    for name in ['data', 'cache', 'manifests', 'init', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--accumulate', type=int, default=4)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--size', type=int, default=384)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--head-epochs', type=int, default=1)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--session-hours', type=float, default=6)
    p.add_argument('--allow-cpu', action='store_true')
    a = p.parse_args()
    if a.batch < 2 or a.batch > 8 or a.workers < 0:
        p.error('Use batch 2–8 and nonnegative workers.')
    if a.mode == 'prepare':
        print(json.dumps(prepare(a), indent=2))
        return 0
    setup(a)
    record, train_rows, val = load_rows(a)
    if a.mode == 'check':
        print(json.dumps(smoke(a, train_rows, val), indent=2))
        return 0
    if a.mode == 'd6':
        return train(a, record, train_rows, val)
    if a.mode == 'd5':
        model, aggregate = initialized(a.init).to(a.device), True
        signature = {'experiment': 'binary-d5-b0-v1', 'init_sha256': INIT_SHA}
    else:
        if not a.checkpoint:
            p.error('evaluate requires --checkpoint (binary best_auc.pt).')
        state = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
        if state['signature']['manifest_sha256'] != record['train_val_sha256'] or state['signature']['init_sha256'] != INIT_SHA:
            raise ValueError('Checkpoint manifest or initialization mismatch.')
        model, aggregate = Model(1).to(a.device), False
        model.load_state_dict(state['model'], strict=True)
        signature = state['signature']
    a.output.mkdir(parents=True, exist_ok=True)
    if any(a.output.iterdir()):
        raise ValueError('Evaluation output must be empty; preserve previous results.')
    result = evaluate(model, val, a, aggregate, a.output / 'predictions.csv')
    result.update(signature=signature, manifest_sha256=record['train_val_sha256'],
                  checkpoint_sha256=d1.sha(a.init if aggregate else a.checkpoint))
    d1.write_json(a.output / 'metrics.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('by_source', 'by_grade')}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
