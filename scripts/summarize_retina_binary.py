"""Development-only calibration and known-group bootstrap for saved predictions."""
import argparse
import csv
import json
from pathlib import Path

import retina_binary as b
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'predictions', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve the existing report.')
    record, _, val = b.load_rows(a)
    groups = {Path(r['relative_path']).stem: r for r in val}
    with a.predictions.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(val) or len({r['image_id'] for r in rows}) != len(val):
        raise ValueError('Prediction coverage differs from the development manifest.')
    totals, bins, ys, scores = {}, [[] for _ in range(10)], [], []
    for r in rows:
        ref = groups[r['image_id']]
        y, s = int(r['target']), float(r['score'])
        if y != int(ref['label']) or not np.isfinite(s) or not 0 <= s <= 1 or float(r['threshold']) != .5:
            raise ValueError('Prediction contract mismatch.')
        pred = s >= .5
        if int(r['prediction']) != int(pred):
            raise ValueError('Prediction threshold mismatch.')
        # Each known patient/duplicate component is sampled as one unit.
        counts = totals.setdefault(ref['group_id'], np.zeros(4, dtype=np.int64))
        counts[(0 if y else 2) + (0 if pred else 1)] += 1  # TP, FN, FP, TN reordered below
        bins[min(9, int(s * 10))].append((s, y))
        ys.append(y)
        scores.append(s)
    # Above indices are TP, FN, FP, TN.
    matrix = np.stack(list(totals.values()))
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(1000):
        tp, fn, fp, tn = matrix[rng.integers(len(matrix), size=len(matrix))].sum(0)
        if tp + fn and tn + fp:
            sens, spec = tp / (tp + fn), tn / (tn + fp)
            draws.append([(tp + tn) / (tp + fn + fp + tn), sens, spec, (sens + spec) / 2])
    intervals = np.quantile(draws, [.025, .975], axis=0)
    reliability = [{'lower': i / 10, 'upper': (i+1) / 10, 'n': len(v),
                    'mean_score': float(np.mean([s for s, y in v])) if v else None,
                    'positive_fraction': float(np.mean([y for s, y in v])) if v else None}
                   for i, v in enumerate(bins)]
    report = {'split': 'val', 'manifest_sha256': record['train_val_sha256'],
              'predictions_sha256': b.d1.sha(a.predictions), 'coverage_of_eligible': 1.0,
              'n': len(rows), 'brier': float(np.mean((np.array(scores) - np.array(ys)) ** 2)),
              'reliability_bins': reliability, 'bootstrap': {'unit': 'known split group', 'draws': len(draws),
                'seed': 42, 'intervals_95': {k: intervals[:, i].tolist() for i, k in enumerate(
                    ['accuracy', 'sensitivity', 'specificity', 'balanced_accuracy'])}},
              'limitations': 'Reused development data; groups cannot account for unknown patient links. Coverage applies to eligible rows only. No input rejection policy evaluated.',
              'test_evaluated': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    b.d1.write_json(a.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'reliability_bins'}, indent=2))


if __name__ == '__main__':
    main()
