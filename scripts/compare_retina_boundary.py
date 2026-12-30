"""Paired, development-only promotion review for saved D11/D12 scores."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import retina_binary as b
import retina_d10_common as c
from retina_boundary_common import load_config
from experiment_retina_binary_cheap import read_scores, split_groups
from run_retina_d10 import atomic_json


def paired_review(y, g, groups, base, candidate, tb, tc, cfg):
    target = cfg['calibration_specificity']
    bm, cm = c.metrics(y, g, base, tb), c.metrics(y, g, candidate, tc)
    mb = c.metrics(y, g, base, c.specificity_threshold(y, base, target))
    mc = c.metrics(y, g, candidate, c.specificity_threshold(y, candidate, target))
    correct_b, correct_c = (base >= tb) == y, (candidate >= tc) == y
    _, inv = np.unique(groups, return_inverse=True)
    n = int(inv.max()) + 1
    rng = np.random.default_rng(cfg['seed'])
    draws = []
    for _ in range(cfg['bootstrap_draws']):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[inv]
        ids = np.repeat(np.arange(len(y)), weights)
        yy, gg, sb, sc = y[ids], g[ids], base[ids], candidate[ids]
        if len(np.unique(yy)) < 2 or not np.any(gg == 2) or not np.any(gg == 1):
            continue
        # Re-estimate descriptive matched-specificity cutoffs within each paired draw.
        pb = sb >= c.specificity_threshold(yy, sb, target)
        pc = sc >= c.specificity_threshold(yy, sc, target)
        fb, fc = sb >= tb, sc >= tc
        draws.append([float(pc[gg == 2].mean() - pb[gg == 2].mean()),
            float(roc_auc_score(yy, sc) - roc_auc_score(yy, sb)),
            float((fc == yy).mean() - (fb == yy).mean()),
            float((~fc[yy == 0]).mean() - (~fb[yy == 0]).mean()),
            float(fc[gg == 1].mean() - fb[gg == 1].mean())])
    if len(draws) < cfg['bootstrap_draws'] * .95:
        raise ValueError('Insufficient valid bootstrap draws.')
    names = ('matched_grade2_recall', 'roc_auc', 'accuracy', 'specificity', 'grade1_fpr')
    ci = {k: np.quantile(np.asarray(draws)[:, j], [.025, .975]).tolist()
          for j, k in enumerate(names)}
    delta = {'matched_grade2_recall': mc['grade2_recall'] - mb['grade2_recall'],
             'roc_auc': cm['roc_auc'] - bm['roc_auc'],
             'specificity': cm['specificity'] - bm['specificity'],
             'grade1_fpr': cm['grade1_fpr'] - bm['grade1_fpr'],
             'errors': int((~correct_c).sum() - (~correct_b).sum())}
    rule = cfg['promotion']
    gates = {'matched_grade2_gain': delta['matched_grade2_recall'] >= rule['matched_grade2_gain_min'],
             'matched_grade2_ci': ci['matched_grade2_recall'][0] > rule['matched_grade2_ci_lower_strictly_above'],
             'auc_point': delta['roc_auc'] >= rule['auc_delta_min'],
             'auc_ci': ci['roc_auc'][0] >= rule['auc_ci_lower_min'],
             'specificity': delta['specificity'] >= -rule['specificity_drop_max'],
             'grade1_fpr': delta['grade1_fpr'] <= rule['grade1_fpr_increase_max'],
             'errors': delta['errors'] <= rule['overall_error_increase_max']}
    return {'decision': 'GO_FOR_REVIEW' if all(gates.values()) else 'NO_GO', 'gates': gates,
            'baseline': bm, 'candidate': cm, 'descriptive_matched': {'baseline': mb, 'candidate': mc},
            'delta': delta, 'paired_group_bootstrap_95': ci, 'valid_draws': len(draws),
            'errors_corrected': int((~correct_b & correct_c).sum()),
            'errors_introduced': int((correct_b & ~correct_c).sum()),
            'baseline_errors': int((~correct_b).sum()), 'candidate_errors': int((~correct_c).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'baseline', 'candidate', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve prior reports.')
    cfg = load_config()
    record, _, val = b.load_rows(a)
    if record['train_val_sha256'] != cfg['manifest_sha256']:
        raise ValueError('Manifest differs from pinned experiment.')
    base, cand = read_scores(a.baseline, val), read_scores(a.candidate, val)
    y = np.array([int(r['label']) for r in val])
    grade = np.array([int(r['grade']) for r in val])
    groups = np.array([r['group_id'] for r in val])
    cal = split_groups(val)
    check = ~cal
    if set(groups[cal]) & set(groups[check]):
        raise ValueError('Calibration/check group overlap.')
    tb = c.specificity_threshold(y[cal], base[cal], cfg['calibration_specificity'])
    tc = c.specificity_threshold(y[cal], cand[cal], cfg['calibration_specificity'])
    result = paired_review(y[check], grade[check], groups[check], base[check], cand[check], tb, tc, cfg)
    result.update(calibration_n=int(cal.sum()), check_n=int(check.sum()),
        manifest_sha256=record['train_val_sha256'], baseline_sha256=b.d1.sha(a.baseline),
        candidate_sha256=b.d1.sha(a.candidate), test_evaluated=False,
        limitations=['Retrospective development check and fixed calibration thresholds.',
            'Matched-specificity thresholds use check labels for analysis only; bootstrap re-estimates them.',
            'Known-group bootstrap omits unknown patient links, model selection and external shift.'])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.output, result)
    print(result['decision'])


if __name__ == '__main__':
    main()
