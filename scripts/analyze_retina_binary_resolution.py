"""Inspect original image header sizes for development errors only."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import retina_binary as b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'predictions', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve the previous report.')
    record, _, val = b.load_rows(a)
    with a.predictions.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    scores = {r['image_id']: float(r['D6']) for r in rows}
    if len(rows) != len(val) or set(scores) != {Path(r['relative_path']).stem for r in val}:
        raise ValueError('Prediction membership differs.')
    lineage = b.pq.read_table(b.LINEAGE, columns=['image_id', 'raw_path']).to_pylist()
    paths = {r['image_id']: r['raw_path'] for r in lineage}
    sizes, missing, bins, sources = [], Counter(), defaultdict(Counter), defaultdict(list)
    for r in val:
        image_id = Path(r['relative_path']).stem
        path = paths.get(image_id)
        try:
            if not path:
                raise FileNotFoundError()
            with Image.open(path) as im:
                width, height = im.size
        except (OSError, ValueError):
            missing[r['source_dataset']] += 1
            continue
        edge = max(width, height)
        label, pred = int(r['label']), int(scores[image_id] >= .5)
        key = '<512' if edge < 512 else '512-1023' if edge < 1024 else '1024-2047' if edge < 2048 else '>=2048'
        bins[key]['n'] += 1
        bins[key]['positive'] += label
        bins[key]['fn'] += int(label == 1 and pred == 0)
        bins[key]['fp'] += int(label == 0 and pred == 1)
        sizes.append(edge)
        sources[r['source_dataset']].append(edge)
    report = {'split': 'val', 'manifest_sha256': record['train_val_sha256'], 'header_count': len(sizes),
        'unavailable_by_source': dict(missing), 'long_edge_bins': dict(bins),
        'long_edge_median_by_source': {s: float(np.median(v)) for s, v in sources.items()},
        'limitations': 'Header sizes describe available raw files; bins are confounded by source and grade. No images were regraded.',
        'test_evaluated': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    b.d1.write_json(a.output, report)
    print(report)

if __name__ == '__main__':
    main()
