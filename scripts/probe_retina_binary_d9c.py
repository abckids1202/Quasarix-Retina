"""Frozen DINOv3 feature probe using an already authorized local snapshot.

No network requests or license acceptance are performed by this program.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import retina_binary as b
from pilot_retina_binary_d8 import select

MODEL_ID = 'facebook/dinov3-vits16-pretrain-lvd1689m'
REVISION = '114c1379950215c8b35dfcd4e90a5c251dde0d32'


def snapshot_hash(root):
    files = sorted(p for p in root.iterdir() if p.is_file() and
                   (p.suffix in ('.safetensors', '.bin') or p.name in ('config.json', 'preprocessor_config.json', 'processor_config.json')))
    if not any(p.suffix in ('.safetensors', '.bin') for p in files) or not (root/'config.json').is_file():
        raise ValueError('An authorized local model snapshot with config and weights is required.')
    return hashlib.sha256('\n'.join(p.name + ':' + b.d1.sha(p) for p in files).encode()).hexdigest()


@torch.inference_mode()
def extract(rows, a, processor, model):
    features = []
    for start in range(0, len(rows), a.batch):
        images = []
        for row in rows[start:start+a.batch]:
            with Image.open(a.cache / row['relative_path']) as image:
                images.append(image.convert('RGB'))
        inputs = processor(images=images, return_tensors='pt').to(a.device)
        output = model(**inputs)
        z = output.last_hidden_state[:, 0].float().cpu().numpy()
        if not np.isfinite(z).all():
            raise RuntimeError('Non-finite frozen features.')
        features.append(z)
        if (start + a.batch) % 512 == 0 or start + a.batch >= len(rows):
            print(f'Frozen features {min(start + a.batch, len(rows)):,}/{len(rows):,}', flush=True)
    return np.concatenate(features)


def main(model_id='facebook/dinov2-small', revision='ed25f3a31f01632728cabb09d1542f84ab7b0056', experiment='binary-d9c-dinov2-full-frame-v1'):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifests', 'cache', 'model-dir', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--train-count', type=int, default=4096)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if not 2 <= a.batch <= 8:
        p.error('Use batch 2–8.')
    try:
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as e:
        raise RuntimeError('Install a compatible transformers version after obtaining DINOv3 access.') from e
    fingerprint = snapshot_hash(a.model_dir)
    a.allow_cpu = False
    b.setup(a)
    record, train, val = b.load_rows(a)
    selected = select(train, a.train_count, a.seed, 'uniform')
    if a.output.exists():
        raise FileExistsError('Preserve the previous probe output.')
    processor = AutoImageProcessor.from_pretrained(str(a.model_dir), local_files_only=True, trust_remote_code=False)
    # Preserve the complete square fundus frame for the controlled D9c trial.
    processor.do_center_crop = False
    processor.size = {'height': 224, 'width': 224}
    model = AutoModel.from_pretrained(str(a.model_dir), local_files_only=True, trust_remote_code=False).to(a.device).eval()
    model.requires_grad_(False)
    if a.check_only:
        z = extract(selected[:a.batch], a, processor, model)
        print(json.dumps({'status': 'passed', 'feature_shape': list(z.shape), 'snapshot_sha256': fingerprint,
                          'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20}))
        return
    # Feature extraction is train/development only. Scaling is fitted on train.
    x_train = extract(selected, a, processor, model)
    x_val = extract(val, a, processor, model)
    y_train = np.array([int(r['label']) for r in selected])
    y_val = np.array([int(r['label']) for r in val])
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000, random_state=a.seed))
    classifier.fit(x_train, y_train)
    score = classifier.predict_proba(x_val)[:, 1]
    a.output.mkdir(parents=True)
    np.save(a.output/'train_features.npy', x_train)
    np.save(a.output/'val_features.npy', x_val)
    joblib.dump(classifier, a.output/'classifier.joblib')
    with (a.output/'predictions.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_id', 'source', 'grade', 'target', 'score', 'threshold', 'prediction'])
        for r, s in zip(val, score):
            w.writerow([Path(r['relative_path']).stem, r['source_dataset'], r['grade'], r['label'], s, .5, int(s >= .5)])
    b.d1.write_json(a.output/'metrics.json', {'experiment': experiment,
        'model_id': model_id, 'expected_revision': revision, 'snapshot_sha256': fingerprint,
        'preprocessing': 'full_frame_resize_224',
        'manifest_sha256': record['train_val_sha256'], 'train_count': len(selected),
        'selection_sha256': hashlib.sha256('\n'.join(r['relative_path'] for r in selected).encode()).hexdigest(),
        'validation': b.metrics(y_val, score), 'test_evaluated': False,
        'limitations': 'Local snapshot identity and license acceptance must be verified by the operator. Reused development data.'})

if __name__ == '__main__':
    main()
