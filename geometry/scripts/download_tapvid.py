"""Fetch TAP-Vid-DAVIS into data/tapvid/ and extract it.

    python scripts/download_tapvid.py

The URL is the one given in the google-deepmind/tapnet TAP-Vid README
(tapnet/tapvid/README.md). The archive holds ``tapvid_davis/tapvid_davis.pkl``.
An existing complete zip is not downloaded again.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "tapvid"


def _remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as r:
        n = r.headers.get("Content-Length")
    return int(n) if n is not None else None


def download(url: str, dest: Path) -> None:
    size = _remote_size(url)
    if dest.exists() and size is not None and dest.stat().st_size == size:
        print(f"{dest} already complete ({size} bytes)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url} ({size} bytes) -> {dest}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        done, step = 0, 1 << 20
        next_report = 100 << 20
        while chunk := r.read(step):
            f.write(chunk)
            done += len(chunk)
            if done >= next_report:
                print(f"  {done >> 20} MiB" + (f" / {size >> 20} MiB" if size else ""), flush=True)
                next_report += 100 << 20
    if size is not None and tmp.stat().st_size != size:
        raise SystemExit(f"incomplete download: {tmp.stat().st_size} of {size} bytes")
    tmp.replace(dest)


def extract(zip_path: Path, out: Path) -> None:
    out_resolved = out.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            target = (out / info.filename).resolve()
            if not target.is_relative_to(out_resolved):
                raise SystemExit(f"refusing to extract {info.filename!r} outside {out}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"  extracted {info.filename} ({info.file_size} bytes)")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    zip_path = args.out / "tapvid_davis.zip"
    download(URL, zip_path)
    extract(zip_path, args.out)
    print(f"sha256 {zip_path.name} {sha256(zip_path)}")


if __name__ == "__main__":
    main()
