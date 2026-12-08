"""Fetch the YCB-Video (BOP format) subset used by wrap3d into data/ycbv/.

    python scripts/download_ycbv.py --list              # repo files and sizes, nothing downloaded
    python scripts/download_ycbv.py --base              # ycbv_base.zip + ycbv_models.zip, in full
    python scripts/download_ycbv.py --meta              # scene_{gt,camera,gt_info}.json of all test scenes
    python scripts/download_ycbv.py --scenes 48:1 55:21 # rgb/, depth/, mask_visib/ of chosen (scene, obj)

Source: the Hugging Face dataset repo ``bop-benchmark/ycbv``. ``ycbv_test_all.zip``
(about 15 GB, every frame of the 12 test scenes) is never downloaded whole: ``--meta``
and ``--scenes`` read its central directory and fetch only the members they need with
HTTP range requests. A scene's members sit together in the zip (per frame: rgb, depth,
then mask/mask_visib per object), so the wanted members are grouped into a few large
contiguous ranges (at most ``CHUNK_BYTES`` each) rather than one request per file;
the small ``mask/`` files between them are skipped while extracting.

Layout, mirroring the zips (the readers' ``root`` is ``data/ycbv``)::

    data/ycbv/camera_uw.json ...               from ycbv_base.zip
    data/ycbv/models/obj_000001.ply ...        from ycbv_models.zip (also models_eval/, models_fine/)
    data/ycbv/test/000048/scene_gt.json ...    from ycbv_test_all.zip
    data/ycbv/test/000048/{rgb,depth,mask_visib}/...
    data/ycbv/zips/ycbv_base.zip, ycbv_models.zip

Resumable: a full zip already at its expected size is not fetched again, and an
extracted member whose size and CRC-32 match is skipped. Each member is checked
against its CRC-32 before it is renamed into place. After ``--scenes`` the extracted
file counts are checked against ``scene_gt.json``. Members that would land outside
``data/ycbv`` are refused. The token from ``huggingface_hub.get_token()`` is sent when present.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import requests
from huggingface_hub import HfApi, get_token

REPO = "bop-benchmark/ycbv"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/{{name}}"
ROOT = Path(__file__).resolve().parents[1] / "data" / "ycbv"
FULL_ZIPS = {          # name -> (bytes, extract into); ycbv_base.zip has a top-level ycbv/ folder
    "ycbv_base.zip": (15_805, ".."),
    "ycbv_models.zip": (524_634_729, "."),
}
TEST_ZIP = "ycbv_test_all.zip"
META_FILES = ("scene_gt.json", "scene_camera.json", "scene_gt_info.json")
CHUNK_BYTES = 256 << 20     # largest single range request
MERGE_GAP = 4 << 20         # wanted members closer than this share one request


def _headers() -> dict:
    token = get_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def list_files() -> None:
    files = [f for f in HfApi().list_repo_tree(REPO, repo_type="dataset", expand=True)
             if getattr(f, "size", None) is not None]
    for f in files:
        print(f"{f.size:>16,}  {f.path}")
    print(f"{sum(f.size for f in files):>16,}  total ({REPO})")


# --- full zips -------------------------------------------------------------------------

def download(name: str, size: int, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size == size:
        print(f"{dest.name} already complete ({size:,} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {URL.format(name=name)} ({size:,} bytes) -> {dest}")
    with requests.get(URL.format(name=name), headers=_headers(), stream=True, timeout=60) as r:
        r.raise_for_status()
        length = r.headers.get("Content-Length")
        if length is not None and int(length) != size:
            raise SystemExit(f"{name}: server reports {int(length):,} bytes, expected {size:,}; "
                             f"aborted without reading the body")
        with open(tmp, "wb") as f:
            shutil.copyfileobj(r.raw, f, 1 << 20)
    if tmp.stat().st_size != size:
        got = tmp.stat().st_size
        tmp.unlink()
        raise SystemExit(f"{name}: got {got:,} bytes, expected {size:,}")
    tmp.replace(dest)


def extract_all(zip_path: Path, out: Path) -> None:
    """Extract every file member, refusing paths outside ``out``; return the count."""
    out = out.resolve()
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            target = _safe_target(out, info.filename)
            if target.exists() and target.stat().st_size == info.file_size:
                n += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
        expected = sum(not i.is_dir() for i in z.infolist())
    if n != expected:
        raise SystemExit(f"{zip_path.name}: {n} files extracted, expected {expected}")
    print(f"extracted {zip_path.name} -> {out} ({n} files)")


def fetch_base(root: Path = ROOT) -> None:
    for name, (size, into) in FULL_ZIPS.items():
        zip_path = root / "zips" / name
        download(name, size, zip_path)
        extract_all(zip_path, root / into)
    n_models = len(list((root / "models").glob("obj_*.ply")))
    if n_models != 21:
        raise SystemExit(f"expected 21 models/obj_*.ply, found {n_models}")


# --- range requests into ycbv_test_all.zip ------------------------------------------------

def _safe_target(root: Path, name: str) -> Path:
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()):
        raise SystemExit(f"refusing to extract {name!r} outside {root}")
    return target


def _done(target: Path, info: zipfile.ZipInfo) -> bool:
    if not target.exists() or target.stat().st_size != info.file_size:
        return False
    return zlib.crc32(target.read_bytes()) == info.CRC


@dataclass(frozen=True)
class Member:
    info: zipfile.ZipInfo
    end: int        # first byte after this member's local entry (the next entry's offset)

    @property
    def start(self) -> int:
        return self.info.header_offset


def test_index() -> dict[str, Member]:
    """Central directory of ``ycbv_test_all.zip`` (fetched with range requests)."""
    from remotezip import RemoteZip
    with RemoteZip(URL.format(name=TEST_ZIP), headers=_headers()) as z:
        infos, central_dir = z.infolist(), z.start_dir
    starts = sorted(i.header_offset for i in infos)
    nxt = dict(zip(starts, starts[1:] + [central_dir]))
    return {i.filename: Member(i, nxt[i.header_offset]) for i in infos}


def _member_bytes(blob: bytes, base: int, info: zipfile.ZipInfo) -> bytes:
    off = info.header_offset - base
    head = blob[off:off + 30]
    if head[:4] != b"PK\x03\x04":
        raise SystemExit(f"{info.filename}: bad local header at {info.header_offset}")
    n_name = int.from_bytes(head[26:28], "little")
    n_extra = int.from_bytes(head[28:30], "little")
    start = off + 30 + n_name + n_extra
    data = blob[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        out = data
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        out = zlib.decompressobj(-15).decompress(data)
    else:
        raise SystemExit(f"{info.filename}: unsupported compression {info.compress_type}")
    if len(out) != info.file_size or zlib.crc32(out) != info.CRC:
        raise SystemExit(f"{info.filename}: size or CRC-32 mismatch after extraction")
    return out


def fetch_range(url: str, lo: int, hi: int) -> bytes:
    """Bytes [lo, hi) of ``url``. The response must be 206 with exactly that Content-Range,
    checked before any of the body is read, so a server that ignores Range (200, the whole
    15 GB zip) is aborted instead of downloaded."""
    headers = {**_headers(), "Range": f"bytes={lo}-{hi - 1}"}
    with requests.get(url, headers=headers, stream=True, timeout=300) as r:
        r.raise_for_status()
        cr = r.headers.get("Content-Range", "")
        if r.status_code != 206 or not cr.startswith(f"bytes {lo}-{hi - 1}/"):
            raise SystemExit(f"range {lo}-{hi - 1}: expected 206 with Content-Range "
                             f"'bytes {lo}-{hi - 1}/...', got {r.status_code} {cr!r}; aborted "
                             f"without reading the body")
        blob = b"".join(r.iter_content(1 << 20))
    if len(blob) != hi - lo:
        raise SystemExit(f"range {lo}-{hi - 1}: got {len(blob)} of {hi - lo} bytes")
    return blob


def fetch_members(members: list[Member], root: Path = ROOT) -> int:
    """Extract ``members`` of the test zip under ``root``; return how many were fetched."""
    todo = sorted((m for m in members if not _done(_safe_target(root, m.info.filename), m.info)),
                  key=lambda m: m.start)
    groups: list[list[Member]] = []
    for m in todo:
        g = groups[-1] if groups else None
        if g and m.start - g[-1].end <= MERGE_GAP and m.end - g[0].start <= CHUNK_BYTES:
            g.append(m)
        else:
            groups.append([m])
    total = sum(g[-1].end - g[0].start for g in groups)
    print(f"{len(members) - len(todo)} of {len(members)} members already present; "
          f"fetching {len(todo)} in {len(groups)} range requests ({total / 1e9:.2f} GB)")
    url, done = URL.format(name=TEST_ZIP), 0
    for k, g in enumerate(groups):
        lo, hi = g[0].start, g[-1].end
        blob = fetch_range(url, lo, hi)
        for m in g:
            target = _safe_target(root, m.info.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            tmp.write_bytes(_member_bytes(blob, lo, m.info))
            tmp.replace(target)
        done += hi - lo
        print(f"  range {k + 1}/{len(groups)}: {len(g)} members, {done / 1e9:.2f} of "
              f"{total / 1e9:.2f} GB", flush=True)
    return len(todo)


def test_scene_ids(index: dict) -> list[int]:
    return sorted({int(n.split("/")[1]) for n in index if n.count("/") >= 2 and n.endswith(".json")})


def fetch_meta(root: Path = ROOT, index: dict | None = None) -> None:
    index = index or test_index()
    scenes = test_scene_ids(index)
    fetch_members([index[f"test/{s:06d}/{f}"] for s in scenes for f in META_FILES], root)
    print(f"meta for {len(scenes)} test scenes: {scenes}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from wrap3d.data.ycbv import rotation_table
    print(f"{'scene':>5} {'obj':>4} {'frames':>6} {'visib':>6} {'max_rot_deg':>11} "
          f"{'path_deg':>8}")
    for row in rotation_table(root, scenes):
        print(f"{row['scene']:>5} {row['obj']:>4} {row['n_frames']:>6} "
              f"{row['mean_visib_fract']:>6.2f} {row['max_rot_deg']:>11.1f} {row['path_deg']:>8.1f}")


def _scene_names(scene: int, objs: set[int], root: Path) -> tuple[list[str], list[str]]:
    """Member names ``(rgb and depth of every frame, mask_visib of objs)`` from scene_gt.json."""
    gt = json.loads((root / "test" / f"{scene:06d}" / "scene_gt.json").read_text())
    d = f"test/{scene:06d}"
    frames, masks = [], []
    for im, anns in gt.items():
        im = int(im)
        frames += [f"{d}/rgb/{im:06d}.png", f"{d}/depth/{im:06d}.png"]
        masks += [f"{d}/mask_visib/{im:06d}_{k:06d}.png"
                  for k, a in enumerate(anns) if a["obj_id"] in objs]
    missing = objs - {a["obj_id"] for anns in gt.values() for a in anns}
    if missing:
        raise SystemExit(f"objects {sorted(missing)} do not appear in scene {scene}")
    return frames, masks


def scene_members(index: dict, scene: int, objs: set[int], root: Path = ROOT) -> list[Member]:
    """rgb/ and depth/ of every frame, plus mask_visib/ of the ``objs`` instances."""
    frames, masks = _scene_names(scene, objs, root)
    missing = [n for n in frames + masks if n not in index]
    if missing:
        raise SystemExit(f"scene {scene}: {len(missing)} expected members not in the zip, "
                         f"e.g. {missing[:3]}")
    return [index[n] for n in frames + masks]


def verify_scene(scene: int, objs: set[int], root: Path = ROOT) -> None:
    """Exactly one rgb and one depth per scene_gt image, and every wanted mask_visib present."""
    frames, masks = _scene_names(scene, objs, root)
    sdir = root / "test" / f"{scene:06d}"
    counts = {sub: len(list((sdir / sub).glob("*.png"))) for sub in ("rgb", "depth")}
    absent = [n for n in masks if not (root / n).exists()]
    if counts["rgb"] != len(frames) // 2 or counts["depth"] != len(frames) // 2 or absent:
        raise SystemExit(f"scene {scene}: {counts} for {len(frames) // 2} images; "
                         f"{len(absent)} of {len(masks)} mask_visib files missing")
    print(f"scene {scene} objects {sorted(objs)}: {counts['rgb']} rgb, {counts['depth']} depth, "
          f"{len(masks)} mask_visib OK")


def fetch_scenes(pairs: list[tuple[int, int]], root: Path = ROOT) -> None:
    by_scene: dict[int, set[int]] = {}
    for s, o in pairs:
        by_scene.setdefault(s, set()).add(o)
    for s in by_scene:
        if not (root / "test" / f"{s:06d}" / "scene_gt.json").exists():
            raise SystemExit(f"no scene_gt.json for scene {s}; run --meta first")
    index = test_index()
    for s, objs in by_scene.items():       # one pass per scene: its members are interleaved
        print(f"scene {s}, objects {sorted(objs)}")
        fetch_members(scene_members(index, s, objs, root), root)
        verify_scene(s, objs, root)


def _pair(text: str) -> tuple[int, int]:
    s, o = text.split(":")
    return int(s), int(o)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print repo files and sizes")
    ap.add_argument("--base", action="store_true", help="fetch ycbv_base.zip and ycbv_models.zip")
    ap.add_argument("--meta", action="store_true", help="fetch every test scene's json files")
    ap.add_argument("--scenes", nargs="+", type=_pair, metavar="S:O",
                    help="fetch rgb, depth and mask_visib of scene S for object O")
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args(argv)
    if not (args.list or args.base or args.meta or args.scenes):
        ap.error("nothing to do; pass --list, --base, --meta or --scenes")
    if args.list:
        list_files()
    if args.base:
        fetch_base(args.root)
    if args.meta:
        fetch_meta(args.root)
    if args.scenes:
        fetch_scenes(args.scenes, args.root)


if __name__ == "__main__":
    sys.exit(main())
