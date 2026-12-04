"""Export Experiment 9 model inputs for the isolated feed-forward 3D pre-passes (spec 8.9, Task G1).

Run from ``geometry/`` in the MAIN environment (the isolated CUT3R/VGGT environments cannot
import ``wrap3d``)::

    python scripts/ff3d/export_exp9.py                 # every EVAL_MATRIX["exp9"] clip
    python scripts/ff3d/export_exp9.py --clips kubric/movi_e_2343
    python scripts/ff3d/export_exp9.py --force         # re-export even if present

For each clip and each of its run mask sources, ``wrap3d.prepass.export_inputs`` writes
``data/exports/<mask source>/<clip id "/" -> "__">/`` (``full/``, ``masked/``, ``masked_blur/``,
``mask/``, ``manifest.json``). The mask source is part of the path because one clip can run with
several (DAVIS ``car-roundabout``: ``gt`` and ``edgetam_cached``); ``export_inputs`` alone would
write both into the same directory.

It then writes the job list ``data/exports/ff3d_exp9_jobs.json`` that the pre-pass scripts read
(``scripts/ff3d/prepass_cut3r.py --exp9``): one job per (clip, cache variant), see ``plan_jobs``.
Cache variants (``data/cache/ff3d/<model>/<clip>/<variant>/``) are named by ``variant_name``:
``full`` once per clip (it uses no mask), and ``<mode>@<mask source>`` for the masked modes,
so the two sources of one clip never share a cache. ``meta.json`` in each cache also records
``input_mode`` and ``mask_source``, which is what ``wrap3d.prepass.prepass_run_info`` reads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

GEOMETRY = Path(__file__).resolve().parents[2]
EXPORT_ROOT = GEOMETRY / "data" / "exports"
JOBS_NAME = "ff3d_exp9_jobs.json"
MODES = ("full", "masked", "masked_blur")     # == wrap3d.prepass.MODES (checked in tests)


def variant_name(mode: str, mask_source: str | None) -> str:
    """Cache variant for an input mode: ``full``, or ``<mode>@<mask source>`` for masked modes."""
    if mode not in MODES:
        raise ValueError(f"unknown input mode {mode!r}; expected {MODES}")
    if mode == "full":
        return "full"
    if not mask_source:
        raise ValueError(f"input mode {mode!r} needs a mask source")
    return f"{mode}@{mask_source}"


def export_dir(clip_id: str, mask_source: str, root: Path = EXPORT_ROOT) -> Path:
    """Where ``export_inputs`` writes ``clip_id``'s inputs for ``mask_source``."""
    return Path(root) / mask_source / clip_id.replace("/", "__")


def plan_jobs(clip_id: str, n_frames: int, mask_sources: list[str], root: Path = EXPORT_ROOT,
              modes=MODES) -> list[dict]:
    """Pre-pass jobs for one clip: ``full`` once (read from the first source's export, whose
    ``full/`` frames do not depend on the mask), then every masked mode for every source.
    ``export_dir`` is relative to ``root`` (the jobs file's directory)."""
    if not mask_sources:
        raise ValueError(f"{clip_id}: no mask sources")
    jobs = []
    for i, src in enumerate(mask_sources):
        for mode in modes:
            if mode == "full" and i > 0:
                continue
            jobs.append({"clip_id": clip_id, "n_frames": int(n_frames), "input_mode": mode,
                         "mask_source": None if mode == "full" else src,
                         "variant": variant_name(mode, src),
                         "export_dir": str(export_dir(clip_id, src, root).relative_to(root))})
    variants = [j["variant"] for j in jobs]
    assert len(set(variants)) == len(variants), variants
    return jobs


def export_is_current(out: Path, clip_id: str, n_frames: int, mask_source: str,
                      modes=MODES) -> bool:
    """True when ``out`` already holds a complete export of this clip for this mask source."""
    man_path = Path(out) / "manifest.json"
    if not man_path.is_file():
        return False
    man = json.loads(man_path.read_text())
    if (man.get("clip_id") != clip_id or man.get("n_frames") != n_frames
            or man.get("mask_source") != mask_source or list(man.get("modes", [])) != list(modes)):
        return False
    subs = [*modes, "mask"]
    return all(len(list((Path(out) / s).glob("*.png"))) == n_frames for s in subs)


def export_clip(clip, mask_sources: list[str], root: Path = EXPORT_ROOT, force: bool = False,
                log=print) -> list[dict]:
    """Export ``clip`` once per mask source (skipping current exports) and return its jobs."""
    from wrap3d.prepass import export_inputs
    for src in mask_sources:
        out = export_dir(clip.id, src, root)
        if not force and export_is_current(out, clip.id, clip.n_frames, src):
            log(f"export current: {out}")
            continue
        written = export_inputs(clip, Path(root) / src, mask_source=src)
        assert written == out, (written, out)
        log(f"exported {clip.id} [{src}] -> {out}")
    return plan_jobs(clip.id, clip.n_frames, mask_sources, root)


def write_jobs(jobs: list[dict], root: Path = EXPORT_ROOT) -> Path:
    path = Path(root) / JOBS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"experiment": "exp9", "modes": list(MODES), "jobs": jobs}, indent=2))
    tmp.replace(path)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clips", nargs="*", default=None,
                    help="only clip ids containing one of these substrings")
    ap.add_argument("--root", type=Path, default=EXPORT_ROOT)
    ap.add_argument("--force", action="store_true", help="re-export even if current")
    args = ap.parse_args(argv)

    from wrap3d.runner.matrix import EVAL_MATRIX, available_mask_sources, iter_clips
    specs = [s for s in EVAL_MATRIX["exp9"]
             if args.clips is None or any(c in s.clip_id for c in args.clips)]
    skipped: list = []
    jobs: list[dict] = []
    seen: set[str] = set()
    for clip, spec in iter_clips("exp9", specs, skipped):
        if clip.id in seen:            # one clip listed twice (another landmark source)
            continue
        seen.add(clip.id)
        sources = available_mask_sources(clip, spec)
        if not sources:
            print(f"skip {clip.id}: no run mask source available")
            skipped.append((spec, "no run mask source"))
            continue
        jobs += export_clip(clip, sources, args.root, args.force)
    # Keep jobs of clips not selected this time, so a filtered export never shrinks the list.
    path = Path(args.root) / JOBS_NAME
    if args.clips is not None and path.is_file():
        old = json.loads(path.read_text()).get("jobs", [])
        jobs = [j for j in old if j["clip_id"] not in seen] + jobs
    out = write_jobs(jobs, args.root)
    print(f"{len(jobs)} jobs over {len({j['clip_id'] for j in jobs})} clips -> {out}")
    for spec, reason in skipped:
        print(f"skipped {spec.clip_id}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
