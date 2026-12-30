"""Compare image bytes in a ZIP with an extracted directory without extracting."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

def digest(stream):
    return hashlib.file_digest(stream,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError("Preserve prior reports.")
    counts={"matched":0,"missing":0,"different":0}
    with zipfile.ZipFile(a.zip) as z:
        entries=[i for i in z.infolist() if not i.is_dir() and PurePosixPath(i.filename).suffix.lower()==".jpg"]
        names=[PurePosixPath(i.filename).name for i in entries]
        if not entries or len(set(names))!=len(names):
            raise ValueError("Empty or ambiguous image archive.")
        for i,name in zip(entries,names):
            local=a.images/name
            if not local.is_file():
                counts["missing"]+=1
            elif local.stat().st_size!=i.file_size:
                counts["different"]+=1
            else:
                with z.open(i) as src, local.open("rb") as dst:
                    counts["matched" if digest(src)==digest(dst) else "different"]+=1
    local_names={p.name for p in a.images.iterdir() if p.is_file() and p.suffix.lower()==".jpg"}
    report={"archive_sha256":None,"image_entries":len(entries),"local_jpg_count":len(local_names),
            "extra_local_jpg":len(local_names-set(names)),**counts}
    with a.zip.open("rb") as f:
        report["archive_sha256"]=digest(f)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report))

if __name__=="__main__":
    main()
