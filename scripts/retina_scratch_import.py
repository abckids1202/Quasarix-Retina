"""Import the original scratch architecture without changing its checkpoint hash."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("retina_frozen", Path(__file__).resolve().parents[1] / "kaggle/retina_scratch_runner_frozen.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
ScratchCNN = module.ScratchCNN
