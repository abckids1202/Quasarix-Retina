"""Audit native headers and D6 development errors. Never opens locked-test images."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import numpy as np
import retina_binary as b
from experiment_retina_binary_cheap import read_scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'predictions', 'private-index', 'report'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.private_index.exists() or a.report.exists():
        raise FileExistsError('Preserve previous audits; choose new output paths.')
    record, train, val = b.load_rows(a)
    scores = read_scores(a.predictions, val)
    lineage = b.pq.read_table(b.LINEAGE, columns=['image_id', 'raw_path', 'sha256'],
                              filters=[('split', 'in', ['train','val'])]).to_pylist()
    lookup = {r['image_id']: r for r in lineage}
    if len(lookup) != len(lineage):
        raise ValueError('Duplicate lineage identifiers.')
    val_scores = {r['relative_path']: float(s) for r, s in zip(val, scores)}
    fields = ['relative_path', 'raw_path', 'raw_sha256', 'width', 'height', 'status',
              'split', 'grade', 'source_dataset', 'group_id', 'label']
    private_rows, counts, errors, sizes = [], Counter(), defaultdict(Counter), defaultdict(list)
    for n, r in enumerate(train + val, 1):
        entry = lookup.get(Path(r['relative_path']).stem)
        status, w, h, raw, sha = 'no_lineage', 0, 0, '', ''
        if entry:
            raw, sha = entry['raw_path'] or '', entry['sha256'] or ''
            if not raw or not sha:
                status = 'missing_metadata'
            else:
                try:
                    with Image.open(raw) as im:
                        w, h = im.size
                    status = 'native_ge_768' if min(w, h) >= 768 else 'native_lt_768'
                except (OSError, ValueError, Image.DecompressionBombError):
                    status = 'header_unavailable'
        key = (r['split'], r['source_dataset'], r['grade'])
        counts[(r['split'], status)] += 1
        if w and h:
            sizes[(r['split'], r['source_dataset'])].append(min(w, h))
        cell = errors[key]
        cell['n'] += 1
        cell[status] += 1
        if r['split'] == 'val':
            pred = val_scores[r['relative_path']] >= .5
            target = int(r['label'])
            cell['tp' if pred and target else 'fp' if pred else 'fn' if target else 'tn'] += 1
        private_rows.append(dict(relative_path=r['relative_path'], raw_path=raw, raw_sha256=sha,
            width=w, height=h, status=status, split=r['split'], grade=r['grade'],
            source_dataset=r['source_dataset'], group_id=r['group_id'], label=r['label']))
        if n % 10000 == 0:
            print(f'Checked {n:,}/{len(train)+len(val):,} native headers', flush=True)
    report = {'manifest_sha256': record['train_val_sha256'], 'prediction_sha256': b.d1.sha(a.predictions),
        'header_counts': [{'split': s, 'status': t, 'n': n} for (s,t),n in sorted(counts.items())],
        'source_grade': [{'split': s, 'source': src, 'grade': g, **dict(v)}
                         for (s,src,g),v in sorted(errors.items())],
        'native_short_edge_median': [{'split': s, 'source': src, 'median': float(np.median(v)), 'n': len(v)}
                                     for (s,src),v in sorted(sizes.items())],
        'test_evaluated': False, 'limitations': ['Headers only; original byte checksums and crop size are checked during extraction.',
          'Native dimensions do not prove optical detail or absence of prior upscaling.',
          'Source-grade errors use reused development data and D6 threshold 0.5.',
          'Unknown patient links and inherited lineage limitations remain.']}
    a.private_index.parent.mkdir(parents=True, exist_ok=True)
    with a.private_index.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(private_rows)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    with a.report.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2); f.write('\n')
    print(json.dumps(report['header_counts'], indent=2))


if __name__ == '__main__':
    main()
