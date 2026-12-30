"""Paired development comparison using known-group bootstrap resampling."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import retina_binary as b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'baseline', 'candidate', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve the previous comparison.')
    record, _, val = b.load_rows(a)
    ids = [Path(r['relative_path']).stem for r in val]
    y = np.array([int(r['label']) for r in val])
    _, group = np.unique([r['group_id'] for r in val], return_inverse=True)

    def read(path):
        with path.open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        lookup = {r['image_id']: r for r in rows}
        if len(rows) != len(ids) or set(lookup) != set(ids):
            raise ValueError('Prediction membership differs.')
        aligned = [lookup[i] for i in ids]
        if any(int(r['target']) != t or float(r['threshold']) != .5 for r, t in zip(aligned, y)):
            raise ValueError('Target or threshold differs.')
        s = np.array([float(r['score']) for r in aligned])
        if not np.isfinite(s).all() or np.any((s < 0) | (s > 1)):
            raise ValueError('Invalid scores.')
        return s

    scores = [read(a.baseline), read(a.candidate)]

    def measure(s, w):
        pred = s >= .5
        tp, tn = w[(y == 1) & pred].sum(), w[(y == 0) & ~pred].sum()
        fp, fn = w[(y == 0) & pred].sum(), w[(y == 1) & ~pred].sum()
        if not (tp + fn and tn + fp):
            return None
        sens, spec = tp / (tp + fn), tn / (tn + fp)
        return np.array([(tp+tn)/w.sum(), sens, spec, (sens+spec)/2,
            2*tp/(2*tp+fp+fn), roc_auc_score(y, s, sample_weight=w),
            np.average((s-y)**2, weights=w)])

    names = ['accuracy', 'sensitivity', 'specificity', 'balanced_accuracy', 'f1', 'roc_auc', 'brier']
    base = [measure(s, np.ones(len(y))) for s in scores]
    rng = np.random.default_rng(42)
    draws = []
    n_groups = int(group.max()) + 1
    for _ in range(1000):
        multiplicity = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
        w = multiplicity[group]
        m = [measure(s, w) for s in scores]
        if all(x is not None for x in m):
            draws.append(m[1] - m[0])
    ci = np.quantile(draws, [.025, .975], axis=0)
    report = {'split': 'val', 'n': len(y), 'manifest_sha256': record['train_val_sha256'],
              'baseline_sha256': b.d1.sha(a.baseline), 'candidate_sha256': b.d1.sha(a.candidate),
              'bootstrap': {'unit': 'known split group', 'draws': len(draws), 'seed': 42},
              'metrics': {k: {'baseline': float(base[0][i]), 'candidate': float(base[1][i]),
                              'delta': float(base[1][i]-base[0][i]), 'delta_interval_95': ci[:, i].tolist()}
                          for i, k in enumerate(names)},
              'limitations': 'Exploratory paired intervals on reused development data. Unknown patient links and model selection are not accounted for.',
              'test_evaluated': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    b.d1.write_json(a.output, report)
    print(json.dumps(report['metrics'], indent=2))


if __name__ == '__main__':
    main()
