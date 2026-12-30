"""Build aggregate-only research charts from saved development artifacts. Never reads test data."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2'
RUNS = [
    ('D6', 'EfficientNet-B0 · unweighted BCE', 'binary-d6-b1-e6-h1-m4-a4-p3-seed42', 'history'),
    ('D7', 'Weighted binary loss', 'binary-d7-weighted-e2-h1-m4-a4-p3-seed42', 'history'),
    ('D8', 'Boundary sampling', 'binary-d8-boundary-full-e1-v1', 'metrics'),
    ('D9b', 'Frozen DINOv2 probe', 'binary-d9b-dino-pilot-v1', 'metrics'),
    ('D9c', 'Full-frame DINOv2 probe', 'binary-d9c-full-frame-v1', 'metrics'),
    ('D12', 'Ordinal boundary head', 'd12-ordinal-384-pilot-v1', 'metrics'),
    ('E2', 'Boundary ranking', 'e2-boundary-rank-pilot-v1', 'metrics'),
]

def read(path):
    raw = path.read_bytes()
    return json.loads(raw.decode('utf-8-sig')), hashlib.sha256(raw).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, default=Path(os.environ['LOCALAPPDATA'])/'RetinaBench')
    p.add_argument('--output', type=Path, default=ROOT/'docs/evidence/quasarix-research-rebuilt.json')
    args = p.parse_args()
    rows, history = [], []
    for name, description, folder, kind in RUNS:
        directory = args.base/folder
        if kind == 'history':
            config, config_hash = read(directory/'run_config.json')
            data, file_hash = read(directory/'history.json')
            if config.get('manifest_sha256') != MANIFEST:
                raise ValueError(f'{name}: unexpected manifest')
            # Select by the recorded validation ROC-AUC, matching the saved selection rule.
            best = max(data, key=lambda x: x['val']['roc_auc'])
            val = best['val']
            if name == 'D6':
                history = [{'epoch': r['epoch'], 'train_loss': r['train_loss'],
                            'val_auc': r['val']['roc_auc'], 'val_accuracy': r['val']['accuracy']}
                           for r in data]
        else:
            data, file_hash = read(directory/'metrics.json')
            config_hash = None
            if data.get('test_evaluated') is True:
                raise ValueError(f'{name}: test evidence is not allowed')
            signature = data.get('signature', {})
            manifest = data.get('manifest_sha256') or signature.get('manifest') or signature.get('manifest_sha256')
            if manifest != MANIFEST:
                raise ValueError(f'{name}: unexpected manifest {manifest}')
            val = data.get('validation', data)
        if val.get('n') != 6616:
            raise ValueError(f'{name}: unexpected validation count')
        rows.append({'id': name, 'description': description, 'n': val['n'], 'threshold': val['threshold'],
                     'accuracy': val['accuracy'], 'sensitivity': val['sensitivity'],
                     'specificity': val['specificity'], 'roc_auc': val['roc_auc'],
                     'balanced_accuracy': val['balanced_accuracy'], 'artifact': folder,
                     'artifact_sha256': file_hash, 'config_sha256': config_hash})
    result = {'scope': 'Reused development; same manifest and threshold, differing training budgets',
              'manifest_sha256': MANIFEST, 'test_evaluated': False, 'experiments': rows, 'd6_history': history}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the pinned snapshot and make its byte representation platform-independent.
    raw=(json.dumps(result, indent=2)+'\n').replace('\n','\r\n').encode('utf-8')
    with args.output.open('xb') as f:
        f.write(raw)
    print(f'Wrote {len(rows)} aggregate experiment rows and {len(history)} D6 epochs to {args.output}')

if __name__ == '__main__':
    main()
