"""Development-only D5/D6 ensemble, flip TTA and error analysis. No training."""
import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import retina_binary as b


class QualityDataset(b.d1.FundusDataset):
    def __getitem__(self, i):
        x, y, source = super().__getitem__(i)
        # Low-cost, nonclinical proxies on the standardized model input.
        rgb = (x[:, ::4, ::4].numpy() + 1) * 127.5
        gray = .299 * rgb[0] + .587 * rgb[1] + .114 * rgb[2]
        lap = (4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
               - gray[1:-1, :-2] - gray[1:-1, 2:])
        with Image.open(self.cache / self.rows[i]['relative_path']) as image:
            width, height = image.size
        return x, y, source, float(gray.mean()), float(gray.std()), float(lap.var()), width, height


def read_scores(path, val):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    lookup = {r['image_id']: r for r in rows}
    ids = [Path(r['relative_path']).stem for r in val]
    if len(rows) != len(ids) or set(lookup) != set(ids):
        raise ValueError('Saved prediction membership differs from manifest.')
    ordered = [lookup[i] for i in ids]
    if any(int(p['target']) != int(r['label']) for p, r in zip(ordered, val)):
        raise ValueError('Saved prediction targets differ.')
    s = np.array([float(r['score']) for r in ordered])
    if not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
        raise ValueError('Invalid saved scores.')
    return s


def split_groups(val):
    return np.array([int(hashlib.sha256(('binary-cheap-cal-v1|42|' + r['group_id']).encode()).hexdigest(), 16) % 2 == 0
                     for r in val])


def best_accuracy_threshold(y, s):
    order = np.argsort(-s, kind='stable')
    sorted_s, sorted_y = s[order], y[order]
    ends = np.r_[np.flatnonzero(sorted_s[:-1] != sorted_s[1:]), len(s)-1]
    tp = np.cumsum(sorted_y)[ends]
    fp = (ends+1) - tp
    correct = tp + (int((y == 0).sum()) - fp)
    candidates = np.r_[np.nextafter(sorted_s[0], np.inf), sorted_s[ends], .5]
    correct = np.r_[int((y == 0).sum()), correct, int(((s >= .5) == y).sum())]
    best = np.flatnonzero(correct == correct.max())
    # Prefer the threshold nearest 0.5 when calibration accuracy ties.
    return float(candidates[best[np.argmin(abs(candidates[best] - .5))]])


def sensitivity_threshold(y, s, target):
    positive = np.sort(s[y == 1])[::-1]
    return float(positive[math.ceil(target * len(positive)) - 1])


def measure(y, s, threshold):
    result = b.metrics(y, s, threshold)
    result['brier'] = float(np.mean((s - y) ** 2))
    return result


def paired_intervals(y, baseline, candidate, groups, thresholds, draws=1000):
    _, inv = np.unique(groups, return_inverse=True)
    n = int(inv.max()) + 1
    tables = []
    for score, threshold in zip((baseline, candidate), thresholds):
        pred = score >= threshold
        idx = np.where(y == 1, np.where(pred, 0, 1), np.where(pred, 2, 3))
        tables.append(np.bincount(inv * 4 + idx, minlength=n*4).reshape(n, 4))
    rng, values = np.random.default_rng(42), []
    def rates(c):
        tp, fn, fp, tn = c
        if not (tp+fn and tn+fp):
            return None
        return np.array([(tp+tn)/sum(c), tp/(tp+fn), tn/(tn+fp)])
    for _ in range(draws):
        weight = np.bincount(rng.integers(n, size=n), minlength=n)
        a, c = (rates(weight @ table) for table in tables)
        if a is not None and c is not None:
            values.append(c-a)
    ci = np.quantile(values, [.025, .975], axis=0)
    return {key: ci[:, i].tolist() for i, key in enumerate(('accuracy', 'sensitivity', 'specificity'))}


@torch.inference_mode()
def infer(a, val):
    model5 = b.initialized(a.init).to(a.device).eval()
    state = torch.load(a.candidate, map_location='cpu', weights_only=True)
    if (state['signature']['manifest_sha256'] != a.manifest_sha or state['signature']['init_sha256'] != b.INIT_SHA):
        raise ValueError('D6 checkpoint signature differs.')
    model6 = b.Model(1).to(a.device).eval()
    model6.load_state_dict(state['model'], strict=True)
    data = QualityDataset(val, a.cache, a.size, False, a.seed, 0)
    loader = DataLoader(data, batch_size=a.batch, num_workers=a.workers, shuffle=False,
                        pin_memory=True, timeout=120 if a.workers else 0)
    values = [[] for _ in range(8)]
    for x, _, _, mean, std, sharp, width, height in loader:
        x = x.to(a.device, non_blocking=True)
        flip = torch.flip(x, dims=[3])
        original5 = model5(x).float().softmax(1)[:, 2:].sum(1)
        original6 = model6(x).float().reshape(-1).sigmoid()
        flipped5 = model5(flip).float().softmax(1)[:, 2:].sum(1)
        flipped6 = model6(flip).float().reshape(-1).sigmoid()
        for dest, tensor in zip(values, (original5, original6, flipped5, flipped6, mean, std, sharp, torch.stack([width, height], 1))):
            dest.extend(tensor.cpu().tolist())
    return [np.array(v) for v in values]


def analyze(a, record, val, saved5, saved6, inferred):
    orig5, orig6, flip5, flip6, mean, std, sharp, dimensions = inferred
    for saved, new in ((saved5, orig5), (saved6, orig6)):
        if not np.isfinite(new).all() or np.max(np.abs(saved-new)) > 2e-5:
            raise ValueError('Recomputed original scores differ from saved predictions.')
    scores = {'D5': saved5, 'D6': saved6, 'ensemble': (saved5+saved6)/2,
              'D5_TTA': (saved5+flip5)/2, 'D6_TTA': (saved6+flip6)/2,
              'ensemble_TTA': (saved5+flip5+saved6+flip6)/4}
    if not all(np.isfinite(s).all() for s in scores.values()):
        raise ValueError('Non-finite TTA predictions.')
    y = np.array([int(r['label']) for r in val])
    grade = np.array([int(r['grade']) for r in val])
    source = np.array([r['source_dataset'] for r in val])
    groups = np.array([r['group_id'] for r in val])
    cal = split_groups(val)
    check = ~cal
    if set(y[cal]) != {0, 1} or set(y[check]) != {0, 1} or set(groups[cal]) & set(groups[check]):
        raise ValueError('Invalid group-separated calibration/check partition.')
    results = {}
    for name, s in scores.items():
        thresholds = {'fixed_0.5': .5, 'cal_accuracy': best_accuracy_threshold(y[cal], s[cal]),
                      'cal_sensitivity_85': sensitivity_threshold(y[cal], s[cal], .85),
                      'cal_sensitivity_90': sensitivity_threshold(y[cal], s[cal], .90)}
        results[name] = {key: {'threshold': t, 'calibration': measure(y[cal], s[cal], t),
                              'check': measure(y[check], s[check], t)} for key, t in thresholds.items()}
    comparisons = {}
    for name, s in scores.items():
        if name == 'D6':
            continue
        for policy in ('fixed_0.5', 'cal_accuracy'):
            t0 = results['D6'][policy]['threshold']
            t1 = results[name][policy]['threshold']
            comparisons[name + ' vs D6 ' + policy] = paired_intervals(
                y[check], saved6[check], s[check], groups[check], (t0, t1))
    # Descriptive error analysis on the full reused development set at the original threshold.
    pred = saved6 >= .5
    errors = pred != y
    def breakdown(values):
        out = {}
        for value in sorted(set(values)):
            ix = values == value
            out[str(value)] = {'n': int(ix.sum()), 'errors': int((ix & errors).sum()),
                'fn': int((ix & (y == 1) & ~pred).sum()), 'fp': int((ix & (y == 0) & pred).sum())}
        return out
    def quartiles(values):
        cut = np.quantile(values[cal], [.25, .5, .75])
        return np.searchsorted(cut, values, side='right'), cut.tolist()
    brightness_bin, brightness_cut = quartiles(mean)
    contrast_bin, contrast_cut = quartiles(std)
    sharp_bin, sharp_cut = quartiles(sharp)
    confidence = np.maximum(saved6, 1-saved6)
    confidence_bin = np.minimum(4, np.floor((confidence-.5)*10 + 1e-8).astype(int))
    d5pred = saved5 >= .5
    error_report = {'grade': breakdown(grade), 'source': breakdown(source),
        'confidence_bins_0.1_from_0.5': breakdown(confidence_bin),
        'brightness_quartiles': breakdown(brightness_bin), 'contrast_quartiles': breakdown(contrast_bin),
        'sharpness_quartiles': breakdown(sharp_bin), 'quartile_cuts_calibration_only': {
            'brightness': brightness_cut, 'contrast': contrast_cut, 'sharpness': sharp_cut},
        'cached_dimensions': {str(k): int(v) for k, v in Counter(map(tuple, dimensions.tolist())).items()},
        'original_resolution': 'Not inferred from standardized cache.',
        'D5_D6_disagreement': {'different_predictions': int((d5pred != pred).sum()),
            'D5_only_correct': int(((d5pred == y) & errors).sum()),
            'D6_only_correct': int(((pred == y) & (d5pred != y)).sum()),
            'both_wrong': int(((d5pred != y) & errors).sum())}}
    return scores, {'manifest_sha256': record['train_val_sha256'], 'seed': 42,
        'partition': 'Known-group hash split, approximately 50/50 calibration/check',
        'calibration_rows': int(cal.sum()), 'check_rows': int(check.sum()),
        'calibration_class_counts': dict(Counter(map(str, y[cal]))),
        'check_class_counts': dict(Counter(map(str, y[check]))),
        'results': results, 'paired_check_delta_intervals_95_vs_D6': comparisons,
        'D6_error_analysis_full_development': error_report,
        'limitations': ['Both partitions were previously used in model selection and analysis.',
            'Thresholds are selected on calibration only; check is exploratory and not independent.',
            'Quality features are automated proxies, not clinical gradability judgments.',
            'Bootstrap uses known groups and cannot account for unknown patient links.'],
        'test_evaluated': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'cache', 'init', 'candidate', 'baseline-predictions', 'candidate-predictions', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a new output directory.')
    if not 2 <= a.batch <= 8 or not 0 <= a.workers <= 4:
        raise ValueError('Invalid batch or worker settings.')
    a.seed, a.size, a.allow_cpu = 42, 384, False
    b.setup(a)
    record, _, val = b.load_rows(a)
    a.manifest_sha = record['train_val_sha256']
    saved5, saved6 = read_scores(a.baseline_predictions, val), read_scores(a.candidate_predictions, val)
    start = time.monotonic()
    inferred = infer(a, val)
    scores, report = analyze(a, record, val, saved5, saved6, inferred)
    report.update(checkpoint_sha256=b.d1.sha(a.candidate), init_sha256=b.INIT_SHA,
                  inference_and_analysis_seconds=time.monotonic()-start,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  runner_sha256=b.d1.sha(__file__))
    a.output.mkdir(parents=True)
    with (a.output / 'private_predictions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_id', 'split', 'grade', 'target', *scores])
        for i, r in enumerate(val):
            writer.writerow([Path(r['relative_path']).stem, 'calibration' if split_groups([r])[0] else 'check',
                             r['grade'], r['label'], *[s[i] for s in scores.values()]])
    b.d1.write_json(a.output / 'report.json', report)
    print(json.dumps({name: {policy: {k: point['check'][k] for k in
        ('threshold', 'accuracy', 'sensitivity', 'specificity', 'f1', 'roc_auc')}
        for policy, point in policies.items() if policy in ('fixed_0.5', 'cal_accuracy')}
        for name, policies in report['results'].items()}, indent=2))


if __name__ == '__main__':
    main()
