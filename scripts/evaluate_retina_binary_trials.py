"""Compare saved binary trials on reused, group-separated development data."""
import argparse
import json
from pathlib import Path

import numpy as np

import retina_binary as b
from experiment_retina_binary_cheap import (read_scores, split_groups, best_accuracy_threshold,
    sensitivity_threshold, measure, paired_intervals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'baseline', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--candidate', action='append', required=True, help='NAME=prediction.csv')
    p.add_argument('--average', action='append', default=[], help='NAME=baseline,D8 (equal-weight score average)')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve the previous report.')
    record, _, val = b.load_rows(a)
    y = np.array([int(r['label']) for r in val])
    grade = np.array([int(r['grade']) for r in val])
    source = np.array([r['source_dataset'] for r in val])
    groups = np.array([r['group_id'] for r in val])
    cal = split_groups(val)
    check = ~cal
    if set(groups[cal]) & set(groups[check]) or set(y[cal]) != {0, 1} or set(y[check]) != {0, 1}:
        raise ValueError('Invalid development group split.')
    paths = {'baseline': a.baseline}
    for candidate in a.candidate:
        name, path = candidate.split('=', 1)
        if not name or name in paths:
            raise ValueError('Repeated trial name.')
        paths[name] = Path(path)
    scores = {name: read_scores(path, val) for name, path in paths.items()}
    averages = {}
    for spec in a.average:
        name, members = spec.split('=', 1)
        members = members.split(',')
        if not name or name in scores or len(members) < 2 or len(set(members)) != len(members) or any(m not in scores for m in members):
            raise ValueError('Invalid average definition.')
        scores[name] = np.mean([scores[m] for m in members], axis=0)
        averages[name] = members
    result = {}
    for name, score in scores.items():
        thresholds = {'fixed': .5, 'cal_accuracy': best_accuracy_threshold(y[cal], score[cal]),
                      'cal_sensitivity_90': sensitivity_threshold(y[cal], score[cal], .9)}
        result[name] = {'full_fixed': measure(y, score, .5), 'check': {}}
        for policy, t in thresholds.items():
            entry = measure(y[check], score[check], t)
            entry['by_grade'] = {str(g): measure(y[check & (grade == g)], score[check & (grade == g)], t)
                                  for g in np.unique(grade[check])}
            entry['by_source'] = {str(s): measure(y[check & (source == s)], score[check & (source == s)], t)
                                   for s in np.unique(source[check])}
            result[name]['check'][policy] = entry
    intervals = {}
    for name, score in scores.items():
        if name == 'baseline':
            continue
        intervals[name] = {}
        for policy in ('fixed', 'cal_accuracy', 'cal_sensitivity_90'):
            t0 = result['baseline']['check'][policy]['threshold']
            t1 = result[name]['check'][policy]['threshold']
            intervals[name][policy] = paired_intervals(y[check], scores['baseline'][check], score[check],
                groups[check], (t0, t1))
    report = {'manifest_sha256': record['train_val_sha256'], 'calibration_rows': int(cal.sum()),
        'check_rows': int(check.sum()), 'prediction_hashes': {k: b.d1.sha(v) for k, v in paths.items()},
        'equal_weight_averages': averages,
        'results': result, 'paired_check_delta_intervals_95': intervals, 'test_evaluated': False,
        'limitations': 'Reused development data. Calibration/check groups were exposed during previous model selection. Intervals omit selection bias and unknown patient links.'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    b.d1.write_json(a.output, report)
    print(json.dumps({name: {policy: {k: value[k] for k in ('threshold', 'accuracy', 'sensitivity', 'specificity', 'roc_auc')}
                            for policy, value in r['check'].items()} for name, r in result.items()}, indent=2))


if __name__ == '__main__':
    main()
