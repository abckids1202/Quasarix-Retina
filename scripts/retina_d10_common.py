"""Shared D10 data, frozen encoder, and evaluation utilities."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.nn import functional as F

import retina_binary as b

D6_SHA = '996305c63ebd57baa35dcb78c42e639f4241b8912301d3a54651c7b788992431'


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    b.d1.write_json(Path(path), obj)


def grouped_sample(rows, target, seed):
    """Approximate source/grade stratification; retain every eligible member of a group."""
    groups = defaultdict(list)
    for r in rows:
        groups[r['group_id']].append(r)
    buckets = defaultdict(list)
    for key, members in groups.items():
        stratum = sorted(Counter((r['source_dataset'], r['grade']) for r in members).items(),
                         key=lambda x: (-x[1], x[0]))[0][0]
        buckets[stratum].append(key)
    if target > len(rows) or target < len(buckets):
        raise ValueError('Requested sample is incompatible with eligible strata.')
    result = []
    for stratum in sorted(buckets):
        keys = sorted(buckets[stratum], key=lambda k: hashlib.sha256(f'{seed}|{k}'.encode()).digest())
        population = sum(len(groups[k]) for k in keys)
        quota = max(1, round(target * population / len(rows)))
        n = 0
        for k in keys:
            if n >= quota:
                break
            result.extend(groups[k]); n += len(groups[k])
    return sorted(result, key=lambda r: (r['group_id'], r['relative_path']))


def native_frame(row):
    """Verify original bytes, crop fundus using Phase 3's rule, preserve >=768 native pixels."""
    data = Path(row['raw_path']).read_bytes()
    if hashlib.sha256(data).hexdigest() != row['raw_sha256']:
        raise ValueError('Original SHA-256 mismatch')
    import io
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    small = image.convert('L'); small.thumbnail((512, 512), Image.Resampling.BILINEAR)
    mask = np.asarray(small) > 12
    ys = np.flatnonzero(mask.sum(axis=1) >= max(2, int(mask.shape[1] * .01)))
    xs = np.flatnonzero(mask.sum(axis=0) >= max(2, int(mask.shape[0] * .01)))
    if not len(xs) or not len(ys):
        return None
    w, h = image.size; sw, sh = small.size
    box = (int(xs[0]*w/sw), int(ys[0]*h/sh), min(w, int(np.ceil((xs[-1]+1)*w/sw))),
           min(h, int(np.ceil((ys[-1]+1)*h/sh))))
    if min(box[2]-box[0], box[3]-box[1]) < 768:
        return None
    image = ImageOps.pad(image.crop(box), (768, 768), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
    blur = image.filter(ImageFilter.GaussianBlur(radius=18))
    rgb = np.asarray(image, dtype=np.float32); low = np.asarray(blur, dtype=np.float32)
    foreground = np.asarray(image.convert('L')) > 10
    adjusted = np.clip(1.5 * rgb - .5 * low + 64, 0, 255).astype(np.uint8)
    adjusted[~foreground] = 0
    return Image.fromarray(adjusted)


def image_tensor(image, size):
    image = image.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1).float() / 255.
    mean = x.new_tensor([.485, .456, .406])[:, None, None]
    std = x.new_tensor([.229, .224, .225])[:, None, None]
    return ((x - mean) / std).unsqueeze(0)


def encoder(checkpoint, manifest_sha, device):
    if b.d1.sha(checkpoint) != D6_SHA:
        raise ValueError('D6 checkpoint checksum differs from the reviewed checkpoint.')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['signature']['manifest_sha256'] != manifest_sha or state['signature']['init_sha256'] != b.INIT_SHA:
        raise ValueError('D6 checkpoint provenance mismatch.')
    model = b.Model(1); model.load_state_dict(state['model'], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model.backbone.features


@torch.inference_mode()
def feature(features, image, size, device):
    x = image_tensor(image, size).to(device)
    return F.adaptive_avg_pool2d(features(x), 1).flatten(1)[0].float().cpu().numpy()


def specificity_threshold(y, score, target=.95):
    neg = np.sort(np.asarray(score, dtype=np.float64)[np.asarray(y) == 0])[::-1]
    if not len(neg):
        raise ValueError('Calibration requires negatives.')
    allowed = int(np.floor((1-target) * len(neg) + 1e-9))
    return float(np.nextafter(neg[allowed], np.inf))


def metrics(y, grade, score, threshold):
    from sklearn.metrics import roc_auc_score
    y, grade, score = np.asarray(y), np.asarray(grade), np.asarray(score, dtype=np.float64)
    pred = score >= threshold
    tp = int(((y == 1) & pred).sum()); fn = int(((y == 1) & ~pred).sum())
    fp = int(((y == 0) & pred).sum()); tn = int(((y == 0) & ~pred).sum())
    sens, spec = tp/(tp+fn), tn/(tn+fp)
    g1, g2 = grade == 1, grade == 2
    return {'n': len(y), 'threshold': float(threshold), 'accuracy': (tp+tn)/len(y),
        'sensitivity': sens, 'specificity': spec, 'balanced_accuracy': (sens+spec)/2,
        'roc_auc': float(roc_auc_score(y, score)), 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'grade1_n': int(g1.sum()), 'grade1_fp': int((g1 & pred).sum()),
        'grade1_fpr': float(pred[g1].mean()) if g1.any() else None,
        'grade2_n': int(g2.sum()), 'grade2_tp': int((g2 & pred).sum()),
        'grade2_recall': float(pred[g2].mean()) if g2.any() else None}
