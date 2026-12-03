"""Experiment 2 (geometry and mapping, tracking held out): every geometry x mapping x scale mode.

    python scripts/run_exp2.py --synthetic cylinder_turntable_seed1   # one synthetic clip
    python scripts/run_exp2.py --clip ycbv/000049_000003@159-559      # one EVAL_MATRIX clip
    python scripts/run_exp2.py --all                                  # EVAL_MATRIX["exp2"]
    python scripts/run_exp2.py --dev                                  # its development clips

Writes ``runs/exp2/<clip>/<option>__<mapping>__<aligned|raw>/<run_id>/`` (run.json,
metrics.json, panel.jpg) and per-clip contact sheets; DAVIS clips (no true pose) get
novel-view panels only, with K estimated by Depth Pro. Depth is predicted on frame 0 only
and cached (``data/cache/depth``). Skipped clips are listed in ``runs/exp2/skipped.json``.
"""
from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

from wrap3d.data.synthetic import load_synthetic
from wrap3d.exp2.harness import (EXPERIMENT, GEOMETRY_OPTIONS, MAPPINGS, run_exp2,
                                 select_eval_frames)
from wrap3d.runner.runlog import RUNS_DIR, write_json

SYNTHETIC_ROOT = Path(__file__).resolve().parents[1] / "data" / "synthetic"


def matrix_specs(dev_only: bool = False, clip_ids: list[str] | None = None):
    """``EVAL_MATRIX["exp2"]`` (Task 24's matrix), imported only when it is needed."""
    from wrap3d.runner.matrix import EVAL_MATRIX

    if "exp2" not in EVAL_MATRIX:
        raise SystemExit("wrap3d.runner.matrix.EVAL_MATRIX has no 'exp2' entry yet; pass "
                         "--synthetic NAME to run a synthetic clip directly")
    specs = list(EVAL_MATRIX["exp2"])
    if dev_only:
        specs = [s for s in specs if s.dev]
    if clip_ids:
        specs = [s for s in specs if s.clip_id in clip_ids]
        missing = set(clip_ids) - {s.clip_id for s in specs}
        if missing:
            raise SystemExit(f"not in EVAL_MATRIX['exp2']: {sorted(missing)}")
    # one entry per clip: Exp 2 does not score landmarks
    seen, out = set(), []
    for s in specs:
        if s.clip_id not in seen:
            seen.add(s.clip_id)
            out.append(s)
    return out


def iter_targets(args, skipped: list):
    for name in args.synthetic:
        yield load_synthetic(SYNTHETIC_ROOT / name)
    if args.all or args.dev or args.clip:
        from wrap3d.runner.matrix import iter_clips

        bad: list = []
        for clip, _spec in iter_clips("exp2", matrix_specs(args.dev, args.clip), skipped=bad):
            yield clip
        skipped += [{"clip": s.clip_id, "reason": r} for s, r in bad]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", nargs="*", default=[], help="synthetic scene names")
    ap.add_argument("--clip", nargs="*", default=[], help="EVAL_MATRIX['exp2'] clip ids")
    ap.add_argument("--all", action="store_true", help="every clip in EVAL_MATRIX['exp2']")
    ap.add_argument("--dev", action="store_true", help="development clips only")
    ap.add_argument("--options", nargs="*", default=GEOMETRY_OPTIONS, choices=GEOMETRY_OPTIONS)
    ap.add_argument("--mappings", nargs="*", default=MAPPINGS, choices=MAPPINGS)
    ap.add_argument("--out", type=Path, default=RUNS_DIR, help="runs directory")
    ap.add_argument("--no-panels", action="store_true")
    args = ap.parse_args()
    if not (args.synthetic or args.clip or args.all or args.dev):
        ap.error("name clips with --synthetic/--clip, or pass --all/--dev")

    skipped: list[dict] = []
    for clip in iter_targets(args, skipped):
        t0 = time.perf_counter()
        mask_source = "gt" if "gt" in clip.masks else next(iter(clip.masks))
        try:
            frames = select_eval_frames(clip) if clip.dense_gt is not None else []
            runs = run_exp2(clip, frames, args.out, options=args.options, mappings=args.mappings,
                            mask_source=mask_source, panels=not args.no_panels)
        except Exception as e:  # noqa: BLE001 - one bad clip must not stop the matrix
            traceback.print_exc()
            skipped.append({"clip": clip.id, "reason": f"{type(e).__name__}: {e}"})
            continue
        what = f"{len(runs)} runs at frames {frames}" if frames else "novel-view panels"
        print(f"{clip.id}: {what} in {time.perf_counter() - t0:.1f} s")
    if skipped:
        out = args.out / EXPERIMENT
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "skipped.json", skipped)
        print(f"{len(skipped)} skipped -> {out / 'skipped.json'}")


if __name__ == "__main__":
    main()
