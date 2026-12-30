"""Build a separate D1 fine-tuner without modifying D's runner."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = (root / "scripts/train_retina_d.py").read_text(encoding="utf-8")
changes = [
    ('parser.add_argument("--size"', 'parser.add_argument("--init-checkpoint", type=Path, required=True)\n    parser.add_argument("--size"'),
    ('"objective": "weighted_smoothed_ce_plus_ordinal_v1"}',
     '"objective": "weighted_smoothed_ce_plus_ordinal_v1", "init_sha256": sha(args.init_checkpoint), "recipe": "d1_diff_lr_v1"}'),
    ('model = ScratchCNN().to(args.device)',
     'model = ScratchCNN().to(args.device)\n    initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)\n    model.load_state_dict(initial["model"], strict=True)\n    del initial'),
    ('optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)',
     'optimizer = torch.optim.AdamW([{"params": unwrap(model).backbone.features.parameters(), "lr": args.lr * .1},\n                                   {"params": unwrap(model).backbone.classifier.parameters(), "lr": args.lr}], weight_decay=1e-4)'),
    ('optimizer.param_groups[0]["lr"] = args.lr * factor',
     'optimizer.param_groups[0]["lr"] = args.lr * .1 * factor\n                optimizer.param_groups[1]["lr"] = args.lr * factor'),
    ("EfficientNet-B0, size=", "EfficientNet-B0 D1, size=")
]
for old, new in changes:
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected runner structure: {old}")
    source = source.replace(old, new)
compile(source, "train_retina_d1.py", "exec")
(root / "scripts/train_retina_d1.py").write_text(source, encoding="utf-8")
