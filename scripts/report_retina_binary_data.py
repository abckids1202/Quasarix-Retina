"""Write aggregate source accounting without exporting test labels or IDs."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import retina_binary as b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'manifests', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Preserve the existing report.')
    record, train, val = b.load_rows(a)
    original = a.data / 'phase6_manifest.csv'
    if b.d1.sha(original) != b.MANIFEST_SHA:
        raise ValueError('Original manifest changed.')
    locked = Counter()
    with original.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            if row['split'] == 'test':
                locked[row['source_dataset']] += 1
    result = defaultdict(lambda: {'train': Counter(), 'val': Counter(), 'locked_test_rows': 0, 'mapping_rules': set()})
    for row in train + val:
        item = result[row['source_dataset']]
        item[row['split']][row['label']] += 1
        item['mapping_rules'].add(row['mapping_rule'])
    for source, count in locked.items():
        result[source]['locked_test_rows'] = count
    for item in result.values():
        item['mapping_rules'] = sorted(item['mapping_rules'])
    report = {'manifest_sha256': record['train_val_sha256'], 'sources': dict(sorted(result.items())),
              'scope': 'Reviewed D1 membership only; prior exclusions remain in earlier audits.',
              'test_labels_exported': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    b.d1.write_json(a.output, report)
    print('Wrote aggregate source accounting.')


if __name__ == '__main__':
    main()
