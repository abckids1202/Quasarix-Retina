"""Export aggregate-only D11 full-development results from saved predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

import retina_binary as b
import retina_d10_common as c
from experiment_retina_binary_cheap import read_scores, split_groups
from run_retina_d10 import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'plan', 'd6', 'run384', 'run512', 'comparison', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve the existing aggregate report.')
    record, _, val = b.load_rows(a)
    plan = json.loads((a.plan / 'plan.json').read_text())
    if plan['manifest_sha256'] != record['train_val_sha256']:
        raise ValueError('Manifest changed.')
    comparison = json.loads(a.comparison.read_text())
    if comparison['test_evaluated']:
        raise ValueError('Unexpected test exposure.')
    y = np.array([int(r['label']) for r in val])
    grade = np.array([int(r['grade']) for r in val])
    cal = split_groups(val)
    paths = {'D6': a.d6, 'fine384': a.run384 / 'predictions.csv',
             'fine512': a.run512 / 'predictions.csv'}
    scores = {k: read_scores(p, val) for k, p in paths.items()}
    thresholds = {k: c.specificity_threshold(y[cal], s[cal]) for k, s in scores.items()}
    if any(abs(t - comparison['thresholds_calibration_only'][k]) > 1e-12
           for k, t in thresholds.items()):
        raise ValueError('Calibration thresholds differ from the saved comparison.')
    checkpoints = {k: b.d1.sha(p / 'latest.pt') for k, p in
                   [('fine384', a.run384), ('fine512', a.run512)]}
    report = {'scope': 'All development rows, including calibration and check; descriptive only.',
              'manifest_sha256': record['train_val_sha256'], 'plan_sha256': b.d1.sha(a.plan / 'plan.json'),
              'train_n': plan['train_n'], 'calibration_n': int(cal.sum()),
              'check_n': int((~cal).sum()), 'source_grade_counts_train': plan['source_grade_counts'],
              'checkpoint_sha256': checkpoints,
              'prediction_sha256': {k: b.d1.sha(p) for k, p in paths.items()},
              'metrics_at_calibration_thresholds': {k: c.metrics(y, grade, s, thresholds[k]) for k, s in scores.items()},
              'test_evaluated': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.output, report)
    print('Wrote aggregate development report.')


if __name__ == '__main__':
    main()
