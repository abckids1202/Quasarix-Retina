"""Read-only local storage inventory and pinned train/dev lineage summary."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

PIN = "e6368b68cbd2f88b89ef783a1a18c098af2595efa81f61f97d1581b97f6a2fc2"
INDEX_PIN = "3ba6c75349057e2cb58ecf8ceb19cbf2e1e53159223557374bd98fd9fdb1ce00"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","manifests","native-index","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError("Preserve earlier reports.")
    root=a.root.resolve()
    manifest=a.manifests/"train_val.csv"
    if sha(manifest)!=PIN:
        raise ValueError("Unexpected train/development manifest.")
    if sha(a.native_index)!=INDEX_PIN:
        raise ValueError("Unexpected native index.")
    with manifest.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    if any(r["split"] not in ("train","val") for r in rows):
        raise ValueError("Unexpected split.")
    lookup={r["relative_path"]:r for r in rows}
    if len(lookup)!=len(rows):
        raise ValueError("Duplicate manifest keys.")
    refs=Counter()
    present=Counter()
    sources=defaultdict(Counter)
    outside=0
    with a.native_index.open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            match=lookup.get(r["relative_path"])
            if not match:
                continue
            if r["split"]!=match["split"] or r["source_dataset"]!=match["source_dataset"]:
                raise ValueError("Index membership mismatch.")
            if not r["raw_path"]:
                continue
            path=Path(os.path.abspath(r["raw_path"]))
            try:
                rel=path.relative_to(root)
            except ValueError:
                outside+=1
                continue
            if not rel.parts:
                continue
            refs[rel.parts[0]]+=1
            present[rel.parts[0]]+=int(path.is_file())
            sources[rel.parts[0]][match["source_dataset"]]+=1
    inventory={}
    errors=Counter()
    def walk(path,top):
        try:
            with os.scandir(path) as it:
                for entry in it:
                    try:
                        if entry.is_symlink() or (getattr(entry.stat(follow_symlinks=False),"st_file_attributes",0)&0x400):
                            inventory[top]["reparse_entries_skipped"]+=1
                        elif entry.is_dir(follow_symlinks=False):
                            walk(entry.path,top)
                        elif entry.is_file(follow_symlinks=False):
                            inventory[top]["files"]+=1
                            inventory[top]["bytes"]+=entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        errors[top]+=1
        except OSError:
            errors[top]+=1
    with os.scandir(root) as it:
        for entry in it:
            top=entry.name
            inventory[top]=Counter()
            try:
                if entry.is_symlink() or (getattr(entry.stat(follow_symlinks=False),"st_file_attributes",0)&0x400):
                    inventory[top]["reparse_entries_skipped"]+=1
                elif entry.is_dir(follow_symlinks=False):
                    walk(entry.path,top)
                elif entry.is_file(follow_symlinks=False):
                    inventory[top]["files"]+=1
                    inventory[top]["bytes"]+=entry.stat(follow_symlinks=False).st_size
            except OSError:
                errors[top]+=1
    report={"manifest_sha256":PIN,"native_index_sha256":sha(a.native_index),
        "scope":"Metadata-only inventory; native index references for train/development only.",
        "indexed_outside_download_root":outside,"folders":[
            {"name":k,"logical_bytes":v["bytes"],"files":v["files"],
             "reparse_entries_skipped":v["reparse_entries_skipped"],"scan_errors":errors[k],
             "indexed_train_dev_raw_references":refs[k],
             "indexed_paths_present":present[k],"indexed_paths_missing":refs[k]-present[k],
             "sources":dict(sources[k])}
            for k,v in sorted(inventory.items())],
        "limitations":["Logical size does not equal reclaimable space; hardlinks, cloud files and compression affect allocation.",
            "Zero indexed references does not establish that a folder is unused by older runs or missing-lineage rows.",
            "No image contents were opened or deleted. DDR and DeepDRiD lack complete native-index lineage."]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Inventoried {len(inventory)} entries; {sum(v['files'] for v in inventory.values()):,} files.")

if __name__=="__main__":
    main()
