"""Build the separate EfficientNet-B0 transfer-learning runner."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = (root / "kaggle/retina_scratch_runner_frozen.py").read_text(encoding="utf-8")
start = source.index("class ScratchCNN(nn.Module):")
end = source.index("class FundusDataset", start)
model = '''class ScratchCNN(nn.Module):
    """ImageNet-pretrained EfficientNet-B0 with a new five-grade head."""
    def __init__(self):
        super().__init__()
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.backbone.classifier[1] = nn.Linear(self.backbone.classifier[1].in_features, 5)

    def forward(self, x):
        # Match the ImageNet normalization used by the pretrained weights.
        x = (x + 1) / 2
        mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return self.backbone((x - mean) / std)


'''
source = source[:start] + model + source[end:]
source = source.replace('"model": "scratch_plain_cnn_v1"', '"model": "efficientnet_b0_imagenet1k_v1"')
source = source.replace("Scratch CNN, size=", "EfficientNet-B0, size=")
compile(source, "train_retina_d.py", "exec")
(root / "scripts/train_retina_d.py").write_text(source, encoding="utf-8")
