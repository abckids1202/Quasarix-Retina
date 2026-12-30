"""Build self-contained Kaggle notebooks for two scratch CNN experiments."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".audit_vendor"))
import nbformat as nb


def main():
    source = (ROOT / "kaggle/retina_scratch_runner.py").read_text(encoding="utf-8")
    if "'''" in source:
        raise ValueError("Runner contains the notebook string delimiter.")
    for name, size in (("A", 384), ("B", 512)):
        folder = ROOT / "kaggle" / f"scratch_{name.lower()}"
        folder.mkdir(parents=True, exist_ok=True)
        markdown, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
        notebook = nb.v4.new_notebook()
        notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        notebook.cells = [
            markdown(f"# Scratch CNN · Experiment {name} · {size}×{size}\n\nTrain a custom five-grade CNN from random initialization. This experiment uses no pretrained weights. Attach the private Phase 6 image bundle and select GPU T4 ×2. The previous test split has already been evaluated and is never scored here."),
            markdown("## Configure\n\nKeep both experiments identical except for resolution. A session guard returns after eight training hours. To resume, attach the previous committed output for this experiment."),
            code(f"""import json, subprocess, sys
from pathlib import Path

EXPERIMENT = '{name}'
SIZE = {size}
BATCH = 16
WORKERS = 4
EPOCHS = 30
PATIENCE = 7
SEED = 42
SESSION_HOURS = 8
INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/scratch_{name}_{size}')
CACHE = Path('/tmp/retina_scratch_data')
RUNNER = Path('/kaggle/working/retina_scratch_runner.py')

indices = list(INPUT.rglob('dataset_index.json'))
assert len(indices) == 1, f'Attach exactly one Phase 6 data bundle; found {{len(indices)}}'
DATA = indices[0].parent
index = json.loads(indices[0].read_text(encoding='utf-8-sig'))
assert index['split_rows'] == {{'train': 52927, 'val': 6616, 'test': 6615}}
import torch
assert torch.cuda.device_count() >= 2, 'Select GPU T4 ×2'
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print('Manifest:', index['portable_manifest_sha256'])"""),
            markdown("## Experiment code\n\nThe embedded runner is also available as `kaggle/retina_scratch_runner.py` in the project. It verifies the portable manifest and image hashes, initializes the CNN randomly, and saves resumable checkpoints."),
            code("RUNNER_SOURCE = r'''\n" + source + "\n'''\nRUNNER.write_text(RUNNER_SOURCE.lstrip('\\n'), encoding='utf-8')\nprint('Runner written:', RUNNER)"),
            markdown("## Train and validate\n\nThe runner uses train and validation only. It saves the best validation QWK checkpoint and per-source validation metrics. The test split is never evaluated."),
            code("""command = [sys.executable, '-u', str(RUNNER), '--data', str(DATA),
           '--cache', str(CACHE), '--output', str(OUTPUT), '--inputs', str(INPUT),
           '--size', str(SIZE), '--batch', str(BATCH), '--workers', str(WORKERS),
           '--epochs', str(EPOCHS), '--patience', str(PATIENCE), '--seed', str(SEED),
           '--session-hours', str(SESSION_HOURS), '--require-two-gpus']
log = Path(f'/kaggle/working/scratch_{EXPERIMENT}_{SIZE}.log')
with log.open('w', encoding='utf-8') as stream:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    for line in process.stdout:
        print(line, end='', flush=True)
        stream.write(line)
        stream.flush()
    if process.wait() != 0:
        raise RuntimeError('Training failed. Inspect the log and latest checkpoint.')"""),
            markdown("## Results\n\nA paused run can resume from an attached committed output with the same experiment folder and settings. Compare validation metrics across A and B after both finish."),
            code("""for name in ('status.json', 'history.json', 'best_validation.json'):
    path = OUTPUT / name
    if path.exists():
        print(name, path.read_text(encoding='utf-8'))"""),
        ]
        nb.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(folder), "exec")
        destination = folder / f"retina_scratch_{name}_{size}.ipynb"
        nb.write(notebook, destination)
        print(f"Validated {destination}")


if __name__ == "__main__":
    main()
