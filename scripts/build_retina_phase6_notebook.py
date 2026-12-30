"""Build the Kaggle notebook using nbformat."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".audit_vendor"))
import nbformat as nb


def main():
    notebook = nb.v4.new_notebook()
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    markdown = nb.v4.new_markdown_cell
    code = nb.v4.new_code_cell
    notebook.cells = [
        markdown("# Retina grading · Phase 6\n\nResume the local five-grade experiment on Kaggle, verify both GPUs, and evaluate the held-out test split once training finishes. The input bundle contains private research images and checkpoints."),
        markdown("## Setup\n\nAttach the private dataset. Select **GPU T4 ×2** in notebook settings. For a resumed session, also attach the previous notebook version's output. The runner uses `/kaggle/working/retina_phase6` for persistent version outputs and `/tmp` for extracted images. Internet is needed only for a fresh ImageNet initialization without a checkpoint."),
        code("import hashlib, json, os, subprocess, sys\nfrom pathlib import Path\n\nINPUT = Path('/kaggle/input')\nOUTPUT = Path('/kaggle/working/retina_phase6')\nCACHE = Path('/tmp/retina_phase6_data')\nBATCH = 32\nWORKERS = 4\nSESSION_HOURS = 8  # return before Kaggle's session limit\n\nindices = list(INPUT.rglob('dataset_index.json'))\nassert len(indices) == 1, f'Attach exactly one Phase 6 data bundle. Found {len(indices)}'\nDATA = indices[0].parent\nRUNNER = DATA / 'retina_phase6_runner.py'\nindex = json.loads(indices[0].read_text(encoding='utf-8-sig'))\nfor name, expected in index['code_sha256'].items():\n    assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == expected, f'Code checksum mismatch: {name}'\nprint('Dataset rows:', index['rows'], 'splits:', index['split_rows'])\nprint('Local checkpoint:', index['completed_epochs'], 'completed epochs')"),
        markdown("## Run helper\n\nThe runner validates checksums while extracting the image shards. It stops if two GPUs are unavailable or the checkpoint and manifest do not match."),
        code("def run_phase6(mode):\n    command = [sys.executable, '-u', str(RUNNER), '--mode', mode, '--data', str(DATA),\n               '--cache', str(CACHE), '--output', str(OUTPUT), '--batch', str(BATCH),\n               '--workers', str(WORKERS), '--session-hours', str(SESSION_HOURS), '--require-two-gpus']\n    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n                               text=True, bufsize=1)\n    for line in process.stdout:\n        print(line, end='', flush=True)\n    if process.wait() != 0:\n        raise RuntimeError(f'{mode} failed. Inspect the output above.')"),
        markdown("## Throughput benchmark\n\nCompare 2 and 4 loader workers on training images and synthetic GPU batches of 32, 64 and 128. The resumed run keeps batch 32 to preserve its optimizer schedule. The fastest measured loader setting is used below."),
        code("run_phase6('benchmark')\nbenchmark = json.loads((OUTPUT / 'benchmark_report.json').read_text())\nWORKERS = benchmark['recommended_workers']\nprint('Selected workers:', WORKERS)"),
        markdown("## One-epoch dry run\n\nTrain one pass over a 512-image training sample, validate on 128 images in FP32, confirm GPU use and reload a checkpoint. This check uses a separate model and never scores test images."),
        code("run_phase6('dry-run')"),
        markdown("## Resume or train\n\nThe runner prefers a checkpoint already in working, then one attached from a previous notebook output, then the bundled local Phase 5 snapshot. Training stops at 20 epochs or after five non-improving combined validation scores. The time guard returns normally so a saved version can preserve checkpoints."),
        code("run_phase6('train')"),
        markdown("## Results and next session\n\nIf the run paused at the time guard, save this version, attach its output to the next notebook version, and run again. If training completed, the final test report is present. The runner blocks a second test evaluation."),
        code("for name in ['session_status.json', 'training_complete.json', 'final_test_report.json']:\n    path = OUTPUT / name\n    if path.exists():\n        print(name, path.read_text(encoding='utf-8')[:12000])"),
    ]
    nb.validate(notebook)
    destination = Path(__file__).resolve().parents[1] / "kaggle" / "retina_phase6.ipynb"
    nb.write(notebook, destination)
    print(f"Validated {destination}")


if __name__ == "__main__":
    main()
