"""Aggregate train/development boundary audit. Never opens locked-test data."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import retina_binary as b
import retina_d10_common as c
from experiment_retina_binary_cheap import read_scores
from run_retina_d10 import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'index', 'cache', 'predictions', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve earlier audits.')
    reviewed = json.loads((Path(__file__).resolve().parents[1] /
        'artifacts/audits/binary-d10-20261226/primary-plan-summary.json').read_text())
    if b.d1.sha(a.index) != reviewed['index_sha256']:
        raise ValueError('Native index differs from the reviewed audit.')
    record, train, val = b.load_rows(a)
    scores = read_scores(a.predictions, val)
    index = c.read_csv(a.index)
    lookup = {r['relative_path']: r for r in index}
    if len(lookup) != len(index) or set(lookup) - {r['relative_path'] for r in train + val}:
        raise ValueError('Index is not a unique train/development subset.')
    for r in train + val:
        i = lookup.get(r['relative_path'])
        if i and any(i[k] != r[k] for k in ('split', 'grade', 'label', 'source_dataset', 'group_id')):
            raise ValueError('Native index membership mismatch.')
    # Only identical bytes establish a byte-level conflict. Patient/group grades can differ.
    hash_tables = {'cache': defaultdict(list), 'raw': defaultdict(list)}
    for r in train + val:
        hash_tables['cache'][r['sha256']].append(r)
        i = lookup.get(r['relative_path'])
        if i and i['raw_sha256']:
            hash_tables['raw'][i['raw_sha256']].append(r)
    conflicts = {}
    for kind, table in hash_tables.items():
        duplicate = [rs for rs in table.values() if len(rs) > 1]
        conflicts[kind] = {
            'indexed_rows': sum(map(len, table.values())),
            'repeated_hash_groups': len(duplicate),
            'grade_conflict_groups': sum(len({r['grade'] for r in rs}) > 1 for rs in duplicate),
            'binary_conflict_groups': sum(len({r['label'] for r in rs}) > 1 for rs in duplicate),
            'cross_split_groups': sum(len({r['split'] for r in rs}) > 1 for rs in duplicate)}
    if any(v['cross_split_groups'] for v in conflicts.values()):
        raise ValueError('Exact train/development hash overlap.')
    groups = defaultdict(set)
    group_rows = defaultdict(list)
    for r in train + val:
        groups[r['group_id']].add(r['split'])
        group_rows[r['group_id']].append(r)
    if any(len(s) > 1 for s in groups.values()):
        raise ValueError('Known group overlap.')
    rows = []
    for r, score in zip(val, scores):
        if r['grade'] not in ('1', '2'):
            continue
        path = a.cache / r['relative_path']
        if b.d1.sha(path) != r['sha256']:
            raise ValueError('Development cache checksum mismatch.')
        with Image.open(path) as im:
            gray = np.asarray(im.convert('L').resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
        lap = 4*gray[1:-1, 1:-1]-gray[:-2, 1:-1]-gray[2:, 1:-1]-gray[1:-1, :-2]-gray[1:-1, 2:]
        i = lookup.get(r['relative_path'], {})
        w, h = int(i.get('width') or 0), int(i.get('height') or 0)
        edge = min(w, h)
        resolution = 'unknown' if edge <= 0 else '<512' if edge < 512 else '512-767' if edge < 768 else '>=768'
        rows.append((r, float(score), resolution, float(lap.var()), float(gray.mean())))
    sharp_cuts = np.quantile([x[3] for x in rows], [1/3, 2/3])
    brightness_cuts = np.quantile([x[4] for x in rows], [1/3, 2/3])
    tables = defaultdict(lambda: {'n': 0, 'errors': 0, 'score_sum': 0.0})
    joint = defaultdict(lambda: {'n': 0, 'errors': 0})
    for r, score, res, sharp, bright in rows:
        dims = {'source': r['source_dataset'], 'resolution': res, 'provenance': r['mapping_rule'],
                'sharpness_tertile': str(int(np.searchsorted(sharp_cuts, sharp, side='right'))),
                'brightness_tertile': str(int(np.searchsorted(brightness_cuts, bright, side='right')))}
        for dimension, value in dims.items():
            cell = tables[(r['grade'], dimension, value)]
            cell['n'] += 1
            cell['errors'] += int((score >= .5) != bool(int(r['label'])))
            cell['score_sum'] += score
        key = (r['source_dataset'], r['grade'], res, dims['sharpness_tertile'])
        joint[key]['n'] += 1
        joint[key]['errors'] += int((score >= .5) != bool(int(r['label'])))
    report = {'manifest_sha256': record['train_val_sha256'], 'index_sha256': b.d1.sha(a.index),
        'prediction_sha256': b.d1.sha(a.predictions), 'train_n': len(train), 'development_n': len(val),
        'source_grade_counts': [
            {'split': s, 'source': src, 'grade': g, 'n': n}
            for (s,src,g),n in sorted(Counter((r['split'],r['source_dataset'],r['grade'])
                                            for r in train + val).items())],
        'mapping_rule_counts': [
            {'split': s, 'rule': rule, 'n': n}
            for (s,rule),n in sorted(Counter((r['split'],r['mapping_rule'])
                                            for r in train + val).items())],
        'native_index_missing_rows': sum(r['relative_path'] not in lookup for r in train + val),
        'threshold': .5, 'boundary_n': len(rows), 'exact_hash_audit': conflicts,
        'known_group_cross_split': 0, 'sharpness_tertile_cuts': sharp_cuts.tolist(),
        'mixed_label_groups': {
            'grade': sum(len({r['grade'] for r in rs}) > 1 for rs in group_rows.values()),
            'binary': sum(len({r['label'] for r in rs}) > 1 for rs in group_rows.values()),
            'interpretation': 'Groups can contain different eyes or visits; mixed labels are not verified conflicts.'},
        'source_grade_resolution_sharpness': [
            {'source': s, 'grade': g, 'resolution': res, 'sharpness_tertile': q, **v}
            for (s,g,res,q),v in sorted(joint.items())],
        'brightness_tertile_cuts': brightness_cuts.tolist(),
        'boundary_slices': [{'grade': g, 'dimension': d, 'value': v, 'n': x['n'],
            'errors': x['errors'], 'error_rate': x['errors']/x['n'],
            'mean_score': x['score_sum']/x['n']} for (g,d,v),x in sorted(tables.items())],
        'test_evaluated': False, 'limitations': [
            'Quality proxies use standardized cached images and pooled grade 1/2 tertiles, not clinical grading.',
            'Native headers do not establish original optical detail. Missing lineage is unknown.',
            'Exact hash conflicts do not detect re-encodes or adjudicate medical labels.',
            'Source and quality slices are confounded by grade, acquisition and case mix.']}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.output, report)
    print('Wrote aggregate boundary audit for', len(rows), 'development rows.')


if __name__ == '__main__':
    main()
