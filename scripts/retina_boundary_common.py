"""Shared pinned configuration and monotonic ordinal head for D11/D12."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import retina_binary as b
import retina_d10_common as c
import run_retina_d11 as d11

CONFIG = Path(__file__).resolve().parents[1] / 'configs/retina_d11_d12.json'


def load_config():
    return json.loads(CONFIG.read_text(encoding='utf-8'))


def validate(a):
    cfg = load_config()
    record, train, val = d11.load(a)
    if (record['train_val_sha256'] != cfg['manifest_sha256'] or
        b.d1.sha(a.plan / 'plan.json') != cfg['plan_sha256'] or
        b.d1.sha(a.checkpoint) != cfg['d6_checkpoint_sha256'] or
        cfg['d6_checkpoint_sha256'] != c.D6_SHA or
        len(train) != cfg['train_rows'] or len(val) != cfg['development_rows']):
        raise ValueError('Pinned boundary experiment inputs changed.')
    if (cfg['batch'], cfg['accumulate'], cfg['workers'], cfg['seed'],
        cfg['head_lr'], cfg['fine_lr']) != (2, 4, 1, 42, 1e-4, 1e-5):
        raise ValueError('Configuration differs from the matched D11 recipe.')
    return cfg, record, train, val


class MonotonicHead(nn.Module):
    """Ordered cumulative logits, with the D6 binary logit anchored at >=2."""
    def __init__(self, binary_linear):
        super().__init__()
        self.at_least_two = binary_linear
        self.gaps = nn.Linear(binary_linear.in_features, 3)
        nn.init.zeros_(self.gaps.weight)
        nn.init.constant_(self.gaps.bias, 1.2475175)  # softplus ~= 1.5

    def forward(self, features):
        z2 = self.at_least_two(features).squeeze(-1)
        gaps = F.softplus(self.gaps(features))
        z1 = z2 + gaps[:, 0]
        z3 = z2 - gaps[:, 1]
        z4 = z3 - gaps[:, 2]
        return torch.stack((z1, z2, z3, z4), dim=1)


def ordinal_loss(logits, grades, cfg):
    targets = (grades[:, None] >= torch.arange(1, 5, device=grades.device)).float()
    weights = logits.new_tensor(cfg['d12_threshold_weights'])
    return (F.binary_cross_entropy_with_logits(logits.float(), targets, reduction='none')
            * weights).sum(1).mean() / weights.sum()


def ordinal_model(a, manifest_sha, cfg):
    model, _ = d11.model_optimizer(a, manifest_sha)
    model.backbone.classifier[1] = MonotonicHead(model.backbone.classifier[1]).cuda()
    last = [p for block in list(model.backbone.features.children())[-2:] for p in block.parameters()]
    opt = torch.optim.AdamW([
        {'params': model.backbone.classifier.parameters(), 'lr': cfg['head_lr']},
        {'params': last, 'lr': cfg['fine_lr']}], weight_decay=cfg['weight_decay'])
    return model, opt


def grade_rows(rows):
    return [{**r, 'label': r['grade']} for r in rows]
