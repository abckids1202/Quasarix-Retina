"""Explore sensitivity/specificity tradeoffs on saved development scores only."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import retina_binary as b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'predictions', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve the previous report.')
    record, _, val = b.load_rows(a)
    truth = {Path(r['relative_path']).stem: int(r['label']) for r in val}
    with a.predictions.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(truth) or {r['image_id'] for r in rows} != set(truth):
        raise ValueError('Prediction membership differs.')
    y = np.array([truth[r['image_id']] for r in rows])
    s = np.array([float(r['score']) for r in rows])
    if not np.isfinite(s).all() or np.any((s < 0) | (s > 1)) or any(int(r['target']) != t for r, t in zip(rows, y)):
        raise ValueError('Invalid scores or targets.')
    positive = np.sort(s[y == 1])[::-1]
    if not len(positive):
        raise ValueError('No positive development examples.')
    points = {}
    for target in (.85, .90, .95):
        threshold = float(positive[math.ceil(target * len(positive)) - 1])
        points[str(target)] = b.metrics(y, s, threshold)
    report = {'split': 'val', 'manifest_sha256': record['train_val_sha256'],
              'predictions_sha256': b.d1.sha(a.predictions), 'exploratory_target_sensitivity': points,
              'limitations': 'Thresholds were chosen and assessed on the same reused development scores. They are exploratory, uncalibrated and not clinical operating points.',
              'test_evaluated': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    b.d1.write_json(a.output, report)
    print(json.dumps({k: {m: v[m] for m in ('threshold', 'accuracy', 'sensitivity', 'specificity', 'confusion')}
                      for k, v in points.items()}, indent=2))


if __name__ == '__main__':
    main()
