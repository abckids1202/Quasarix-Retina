"""Inspect or extract a split byte-stream ZIP without creating a joined copy."""
import argparse
import bisect
import io
import os
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath


class Parts(io.RawIOBase):
    def __init__(self, paths):
        self.files = [p.open("rb") for p in paths]
        self.ends = [0]
        for f in self.files:
            self.ends.append(self.ends[-1] + os.fstat(f.fileno()).st_size)
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.ends[-1] + offset
        if pos < 0:
            raise ValueError("Negative seek.")
        self.pos = pos
        return pos

    def read(self, size=-1):
        size = min(self.ends[-1] - self.pos, size if size >= 0 else self.ends[-1])
        chunks = []
        while size > 0:
            i = bisect.bisect_right(self.ends, self.pos) - 1
            f = self.files[i]
            f.seek(self.pos - self.ends[i])
            block = f.read(min(size, self.ends[i + 1] - self.pos))
            if not block:
                raise IOError("Unexpected end of part.")
            chunks.append(block)
            self.pos += len(block)
            size -= len(block)
        return b"".join(chunks)

    def close(self):
        for f in self.files:
            f.close()
        super().close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--grading-only", action="store_true")
    p.add_argument("--labels-only", action="store_true")
    a = p.parse_args()
    paths = [a.parts / f"DDR-dataset.zip.{i:03}" for i in range(1, 11)]
    if not all(p.is_file() for p in paths):
        raise ValueError("All ten matching parts are required.")
    with Parts(paths) as stream, zipfile.ZipFile(stream) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        if a.grading_only:
            members = [m for m in members if "dr_grading" in m.filename.lower()
                       or "drgrading" in m.filename.lower()]
        if a.labels_only:
            members = [m for m in members if "dr_grading" in m.filename.lower()
                       and PurePosixPath(m.filename).suffix.lower() == ".txt"]
        size = sum(m.file_size for m in members)
        print(f"Files: {len(members):,}; extracted size: {size / 2**30:.2f} GiB", flush=True)
        print("Top folders:", Counter(PurePosixPath(m.filename).parts[0] for m in members).most_common(8), flush=True)
        if not a.output:
            return
        if not members or a.output.exists():
            raise ValueError("Choose a new output folder with nonempty selection.")
        a.output.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(a.output.parent).free
        if free < size + 256 * 1024**2:
            raise ValueError(f"Insufficient disk space. Need {(size + 256 * 1024**2) / 2**30:.2f} GiB free.")
        for m in members:
            name = PurePosixPath(m.filename.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts or any(":" in part for part in name.parts):
                raise ValueError("Unsafe archive path.")
        a.output.mkdir()
        for n, m in enumerate(members, 1):
            dst = a.output.joinpath(*PurePosixPath(m.filename.replace("\\", "/")).parts)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(m) as src, dst.open("xb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            if n % 1000 == 0:
                print(f"Extracted {n:,}/{len(members):,}", flush=True)
        print("Extraction completed with ZIP CRC verification.", flush=True)


if __name__ == "__main__":
    main()
