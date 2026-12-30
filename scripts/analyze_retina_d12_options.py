"""Compare saved D6/D11/D12 scores on development only. No training."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import retina_binary as b
import retina_d10_common as c
from experiment_retina_binary_cheap import read_scores, split_groups, best_accuracy_threshold
from run_retina_d10 import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'd6', 'fine384', 'd12', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve existing reports.')
    record, _, rows = b.load_rows(a)
    paths = {'D6': a.d6, 'fine384': a.fine384, 'D12': a.d12}
    scores = {k: read_scores(v, rows) for k, v in paths.items()}
    y = np.array([int(r['label']) for r in rows])
    grade = np.array([int(r['grade']) for r in rows])
    source = np.array([r['source_dataset'] for r in rows])
    cal = split_groups(rows)
    check = ~cal
    groups = np.array([r['group_id'] for r in rows])
    if set(groups[cal]) & set(groups[check]):
        raise ValueError('Group overlap.')
    operating = {}
    slices = []
    for name, s in scores.items():
        thresholds = {'fixed_0.5': .5, 'cal_accuracy': best_accuracy_threshold(y[cal], s[cal])}
        for specificity in (.90, .95, .97):
            thresholds[f'cal_specificity_{specificity:.2f}'] = c.specificity_threshold(y[cal], s[cal], specificity)
        for sensitivity in (.85, .90):
            positives = np.sort(s[cal & (y == 1)])[::-1]
            thresholds[f'cal_sensitivity_{sensitivity:.2f}'] = float(positives[int(np.ceil(sensitivity * len(positives))) - 1])
        operating[name] = {k: c.metrics(y[check], grade[check], s[check], t) for k, t in thresholds.items()}
        t = thresholds['cal_specificity_0.95']
        for src in sorted(set(source[check])):
            for g in range(5):
                mask = check & (source == src) & (grade == g)
                n = int(mask.sum())
                if not n:
                    continue
                pred = s[mask] >= t
                slices.append({'model': name, 'source': src, 'grade': g, 'n': n,
                               'errors': int((pred != y[mask]).sum())})
    paired = []
    for name in ('D6', 'fine384'):
        tb = operating[name]['cal_specificity_0.95']['threshold']
        tc = operating['D12']['cal_specificity_0.95']['threshold']
        cb = (scores[name] >= tb) == y
        cc = (scores['D12'] >= tc) == y
        for src in sorted(set(source[check])):
            for g in range(5):
                mask = check & (source == src) & (grade == g)
                if mask.any():
                    paired.append({'baseline': name, 'source': src, 'grade': g, 'n': int(mask.sum()),
                                   'corrected': int((mask & ~cb & cc).sum()),
                                   'introduced': int((mask & cb & ~cc).sum())})
    report = {'manifest_sha256': record['train_val_sha256'],
        'prediction_sha256': {k: b.d1.sha(v) for k, v in paths.items()},
        'calibration_n': int(cal.sum()), 'check_n': int(check.sum()),
        'operating_points_on_check': operating, 'source_grade_errors_at_cal95': slices,
        'paired_source_grade_changes_at_cal95': paired, 'test_evaluated': False,
        'limitations': ['Thresholds are selected on calibration only. Check is reused development.',
            'Source slices are exploratory and can be small or correlated. No labels were changed.',
            'Threshold changes trade sensitivity for specificity and cannot improve ranking AUC.']}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.output, report)
    print('Saved aggregate development options report.')


if __name__ == '__main__':
    main()
