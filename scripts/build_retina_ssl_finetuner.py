"""Generate a separate fine-tuner. Never modify the frozen A/B runner."""
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = (root / "kaggle/retina_scratch_runner_frozen.py").read_text(encoding="utf-8")
changes = [
    ('parser.add_argument("--size"', 'parser.add_argument("--encoder-init", type=Path, required=True)\n    parser.add_argument("--size"'),
    ('"objective": "weighted_smoothed_ce_plus_ordinal_v1"}',
     '"objective": "weighted_smoothed_ce_plus_ordinal_v1", "encoder_init_sha256": sha(args.encoder_init)}'),
    ('model = ScratchCNN().to(args.device)',
     'model = ScratchCNN().to(args.device)\n    model.features.load_state_dict(torch.load(args.encoder_init, map_location="cpu", weights_only=True), strict=True)')
]
for old, new in changes:
    if source.count(old) != 1:
        raise RuntimeError(f"Runner structure changed: {old}")
    source = source.replace(old, new)
compile(source, "train_retina_ssl_finetune.py", "exec")
(root / "scripts/train_retina_ssl_finetune.py").write_text(source, encoding="utf-8")
