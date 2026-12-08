"""Fetch the TMT clips and the POT-280 Poster-1 (V06) pack, then extract them safely.

    python scripts/download_tmt_pot.py            # everything
    python scripts/download_tmt_pot.py tmt        # or: pot

TMT (University of Alberta trackDB): for each of ``dl_bookI_s1``, ``dl_mugIII_s1``,
``dl_bookIII_s1`` the raw-frame zip (``dl_images/<clip>.zip``) goes to
``data/tmt/zips/`` and is extracted to ``data/tmt/<clip>/``, and the corner file
(``dl_tdata/<clip>.txt``) goes to ``data/tmt/gt/``.

POT-280 (liangp.github.io/data/pot280): ``annotation.zip`` (all objects) and the Poster-1 pack
``V06.zip`` from Google Drive, extracted to ``data/pot280/``. The Drive link is fetched with
the ``confirm=t`` form value, which skips the large-file virus-scan page (same request as
``curl -L 'https://drive.usercontent.google.com/download?id=...&export=download&confirm=t'``).

Plain urllib, no gdown. Each download is checked against its expected size and a complete
file is not fetched again. Zip members that would land outside the target are refused.
Sizes and dates are recorded in the README "Data" table.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
TMT_BASE = "https://sites.ualberta.ca/~vis/trackDB"
TMT_CLIPS = {            # clip -> (frames zip bytes, corner file bytes)
    "dl_bookI_s1": (114_722_210, 92_267),
    "dl_mugIII_s1": (82_604_270, 74_375),
    "dl_bookIII_s1": (119_513_651, 102_704),
}
POT_ANNOTATION = ("https://liangp.github.io/data/pot280/annotation.zip", 4_070_406)
POT_V06 = ("https://drive.usercontent.google.com/download"
           "?id=1f2cue3bkqElYo3M6-frgq2-jG_u7fg5U&export=download&confirm=t", 178_008_019)


def download(url: str, dest: Path, size: int) -> None:
    """Fetch ``url`` to ``dest`` unless it is already ``size`` bytes; fail on a size mismatch."""
    if dest.exists() and dest.stat().st_size == size:
        print(f"{dest.name} already complete ({size} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url} ({size} bytes) -> {dest}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = tmp.stat().st_size
    if got != size:
        tmp.unlink()
        raise SystemExit(f"{dest.name}: got {got} bytes, expected {size} (a Drive HTML page "
                         f"means the confirm step failed)")
    tmp.replace(dest)


def extract(zip_path: Path, out: Path) -> None:
    """Extract ``zip_path`` into ``out``, refusing members that escape it; skip macOS metadata."""
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.filename.startswith("__MACOSX/") or Path(info.filename).name == ".DS_Store":
                continue
            target = (out / info.filename).resolve()
            if not target.is_relative_to(out):
                raise SystemExit(f"refusing to extract {info.filename!r} outside {out}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"extracted {zip_path.name} -> {out}")


def fetch_tmt(root: Path = DATA / "tmt") -> None:
    for clip, (zip_size, gt_size) in TMT_CLIPS.items():
        zip_path = root / "zips" / f"{clip}.zip"
        download(f"{TMT_BASE}/dl_images/{clip}.zip", zip_path, zip_size)
        download(f"{TMT_BASE}/dl_tdata/{clip}.txt", root / "gt" / f"{clip}.txt", gt_size)
        if not (root / clip / clip).is_dir():
            extract(zip_path, root / clip)     # the zip's top-level folder is <clip>/


def fetch_pot(root: Path = DATA / "pot280") -> None:
    for (url, size), name in ((POT_ANNOTATION, "annotation.zip"), (POT_V06, "V06.zip")):
        download(url, root / name, size)
    extract(root / "annotation.zip", root)     # -> root/annotation/V*_k_{gt_points,gt_homography,flag}.txt
    extract(root / "V06.zip", root)            # -> root/V06/V06_k.avi


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=["all", "tmt", "pot"], default="all")
    args = ap.parse_args(argv)
    if args.what in ("all", "tmt"):
        fetch_tmt()
    if args.what in ("all", "pot"):
        fetch_pot()


if __name__ == "__main__":
    sys.exit(main())
