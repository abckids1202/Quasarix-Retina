"""Build short-session Kaggle notebooks using the exact saved runner."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".audit_vendor"))
import nbformat as nb

FROZEN_SHA = "5f3dbe2c3c2f4ac5f319fd89fe71d75a7afe6bb1a64950c4d7ad167d20b5242c"


def main():
    runner = (ROOT / "kaggle/retina_scratch_runner_frozen.py").read_bytes()
    if hashlib.sha256(runner).hexdigest() != FROZEN_SHA:
        raise ValueError("Frozen runner differs from the checkpoint signature.")
    source = runner.decode("utf-8")
    cache_source = (ROOT / "kaggle/retina_scratch_cache.py").read_text(encoding="utf-8")
    if "'''" in source or "'''" in cache_source:
        raise ValueError("Unexpected notebook string delimiter.")
    prior = json.loads((ROOT / "kaggle/scratch_a/kernel-metadata.json").read_text(encoding="utf-8"))
    for name, size in (("A", 384), ("B", 512)):
        folder = ROOT / "kaggle" / f"scratch_{name.lower()}_guarded"
        folder.mkdir(parents=True, exist_ok=True)
        md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
        book = nb.v4.new_notebook()
        book.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        book.cells = [
            md(f"# Scratch CNN · {name} · {size}×{size} · short sessions\n\nUses the original random-initialized CNN and checkpoint-compatible runner. Attach the private Phase 6 dataset. For A, attach the previous notebook output containing `scratch_A_384/latest.pt` and `best_qwk.pt`."),
            code(f"""import hashlib, json, subprocess, sys, shutil
from pathlib import Path

EXPERIMENT = '{name}'
SIZE = {size}
BATCH = 16
WORKERS = 2
EPOCHS = 30
PATIENCE = 7
SEED = 42
SESSION_HOURS = 0.75
INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/scratch_{name}_{size}')
CACHE = Path('/tmp/retina_scratch_data')
RUNNER = Path('/kaggle/working/retina_scratch_runner.py')
indices = list(INPUT.rglob('dataset_index.json'))
assert len(indices) == 1, 'Attach exactly one Phase 6 data bundle'
DATA = indices[0].parent
index = json.loads(indices[0].read_text(encoding='utf-8-sig'))
assert index['split_rows'] == {{'train': 52927, 'val': 6616, 'test': 6615}}
import torch
assert torch.cuda.device_count() >= 2, 'Select GPU T4 x2'
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print('Manifest:', index['portable_manifest_sha256'])

if EXPERIMENT == 'A' and not (OUTPUT / 'latest.pt').exists():
    attached = [p for p in INPUT.rglob('latest.pt') if p.parent.name == OUTPUT.name]
    packs = list(INPUT.rglob('checkpoint_index.json'))
    if len(attached) > 1 or len(packs) > 1 or (attached and packs):
        raise RuntimeError('Attach exactly one checkpoint source.')
    if packs:
        pack = packs[0].parent
        info = json.loads(packs[0].read_text(encoding='utf-8'))
        assert info['manifest_sha256'] == index['portable_manifest_sha256']
        for filename, key in [('best_qwk.pt', 'best_sha256'), ('latest.pt', 'latest_sha256')]:
            assert hashlib.sha256((pack / filename).read_bytes()).hexdigest() == info[key], filename
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for filename in ('best_qwk.pt', 'latest.pt'):
            shutil.copy2(pack / filename, OUTPUT / filename)
        print('Restored private checkpoint bundle.')
    elif not attached:
        raise RuntimeError('Attach the previous A output or private checkpoint dataset. Refusing to start over.')
    else:
        assert attached[0].with_name('best_qwk.pt').exists()
        print('Attached checkpoint:', attached[0])"""),
            md("## Stage verified images\n\nParallel staging checks image hashes and writes the cache used by the frozen runner. This can take several minutes."),
            code("CACHE_SOURCE = r'''\n" + cache_source + "'''\ncache_namespace = {'__name__': 'retina_scratch_cache'}\nexec(compile(CACHE_SOURCE, 'retina_scratch_cache.py', 'exec'), cache_namespace)\ncache_namespace['stage'](DATA, CACHE, workers=8)"),
            md("## Restore compatible runner\n\nThe exact original bytes preserve the saved checkpoint signature."),
            code("RUNNER_SOURCE = r'''\n" + source + "'''\nRUNNER.write_bytes(RUNNER_SOURCE.lstrip('\\n').encode('utf-8'))\nassert hashlib.sha256(RUNNER.read_bytes()).hexdigest() == '" + FROZEN_SHA + "'"),
            md("## Resume or train\n\nThe runner resumes an attached checkpoint when present. A short training guard returns normally so Kaggle can save output. Check the printed resume epoch before continuing."),
            code("""import signal, threading

command = [sys.executable, '-u', str(RUNNER), '--data', str(DATA), '--cache', str(CACHE),
           '--output', str(OUTPUT), '--inputs', str(INPUT), '--size', str(SIZE),
           '--batch', str(BATCH), '--workers', str(WORKERS), '--epochs', str(EPOCHS),
           '--patience', str(PATIENCE), '--seed', str(SEED), '--session-hours', str(SESSION_HOURS),
           '--require-two-gpus']
log = Path(f'/kaggle/working/scratch_{EXPERIMENT}_{SIZE}.log')
resources = Path(f'/kaggle/working/scratch_{EXPERIMENT}_{SIZE}_resources.jsonl')
stop = threading.Event()
with log.open('w', encoding='utf-8') as stream:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1)
    monitor = threading.Thread(target=cache_namespace['monitor_resources'],
                               args=(process.pid, resources, stop), daemon=True)
    monitor.start()
    try:
        for line in process.stdout:
            print(line, end='', flush=True)
            stream.write(line)
            stream.flush()
        code = process.wait()
    finally:
        stop.set()
        monitor.join(timeout=5)
reason = signal.Signals(-code).name if code < 0 else None
print('Training process exit code:', code, 'signal:', reason)
if code:
    raise RuntimeError(f'Training exited with code {code} ({reason}). Inspect resource log and checkpoints.')
print((OUTPUT / 'status.json').read_text(encoding='utf-8'))"""),
            md("## Next session\n\nIf status is paused, save the committed output and attach it to a new private notebook version. Keep the same runner and training settings. If completed, compare validation metrics. The old test split stays unscored."),
        ]
        nb.validate(book)
        for cell in book.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(folder), "exec")
        filename = f"retina_scratch_{name}_{size}_guarded.ipynb"
        nb.write(book, folder / filename)
        original = json.loads((ROOT / f"kaggle/scratch_{name.lower()}/kernel-metadata.json").read_text(encoding="utf-8-sig"))
        slug = f"retina-scratch-{name.lower()}-{size}-guarded-2"
        info = dict(original, id=original["id"].split("/")[0] + "/" + slug,
                    title=f"Retina Scratch {name} {size} Guarded 2", code_file=filename)
        if name == "A":
            info["kernel_sources"] = [original["id"]]
        (folder / "kernel-metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"Prepared {folder / filename}")


if __name__ == "__main__":
    main()
