"""Experiment 8: tune and freeze ``pnp_maskless`` thresholds (rulings Q31, Q33, Q35).

``tune_thresholds(occlude_clip, moving_clip)`` grid-searches ``tau_occ`` on the static
``asymmetric_occlude_return_long_seed0`` (card occluder) under false-occlusion
constraints on it and on the turning ``asymmetric_turntable_seed0``, and sets
``tau_edge`` from both clips' healthy frames. ``freeze_thresholds`` writes the record
to ``data/cache/exp8_thresholds.json`` (``maskless.THRESHOLDS_PATH``), which
``PnPMasklessMethod`` loads by default; it accepts only a record tuned on those two
seed-0 dev clips with Depth Pro depth. Run once by ``scripts/tune_exp8.py``.
"""
from __future__ import annotations

import datetime
import math
from pathlib import Path

import numpy as np

from ..methods.maskless import CLEANUP_PX, THRESHOLDS_PATH, PnPMasklessMethod, mask_iou
from ..metrics.occlusion import occlusion_frame, occlusion_summary
from .offline import RunConfig, build_init
from .runlog import git_info, write_json

DEV_CLIP = "asymmetric_occlude_return_long_seed0"          # static object, card occluder
MOVING_DEV_CLIP = "asymmetric_turntable_seed0"             # turning object, no occluder
FROZEN_DEPTH_SOURCE = "depthpro"
TAU_OCC_GRID = (4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0,
                80.0, 100.0)
MAX_FALSE_MOVING = 0.05   # Q33 constraints on the mean false-occluded fraction
MAX_FALSE_STATIC = 0.01
EDGE_IOU_MIN = 0.8
EDGE_PERCENTILE = 95


def _maskless_pass(clip, method: PnPMasklessMethod, cfg) -> list[dict]:
    """Run ``method`` maskless after frame 0; per frame the values tuning scores.

    ``false_frac``: occluded and GT-visible pixels over silhouette and GT-mask pixels
    (Q33). The occlusion error flags need the clip's ``silhouette_gt``/``occluder_gt``.
    """
    method.initialize(build_init(clip, method, cfg))
    gt = clip.masks["gt"]
    sil_gt, occluder = clip.masks.get("silhouette_gt"), clip.masks.get("occluder_gt")
    rows = []
    for t in range(clip.n_frames):
        mask = np.asarray(gt[0], bool) if t == 0 else None
        out = method.update(clip.frame(t), mask, float(clip.timestamps[t]))
        g = np.asarray(gt[t], bool)
        row = {"t": t, "lost": out.lost, "has_occluded": False, "in_error": False,
               "false_frac": float("nan"), "iou_gt": 0.0,
               "edge_chamfer_px": out.diagnostics["edge_chamfer_px"]}
        if sil_gt is not None and occluder is not None:
            cov_valid = np.zeros_like(out.valid) if out.lost else out.valid
            row["has_occluded"], row["in_error"] = occlusion_frame(
                cov_valid, np.asarray(occluder[t], bool), np.asarray(sil_gt[t], bool))
        if not out.lost:
            sil = out.silhouette
            visible = sil & g
            if visible.any():
                row["false_frac"] = float((out.aux["occluded"] & g).sum() / visible.sum())
            row["iou_gt"] = mask_iou(sil, g)
        rows.append(row)
    return rows


def _mean_false(rows, *, occluder_free_only: bool = False) -> tuple[float, int]:
    vals = [r["false_frac"] for r in rows[1:]
            if not r["lost"] and np.isfinite(r["false_frac"])
            and not (occluder_free_only and r["has_occluded"])]
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def _healthy_chamfers(rows) -> list[float]:
    return [r["edge_chamfer_px"] for r in rows[1:]
            if not r["lost"] and r["iou_gt"] >= EDGE_IOU_MIN and np.isfinite(r["edge_chamfer_px"])]


def tune_thresholds(occlude_clip, moving_clip, *, grid=TAU_OCC_GRID, depth_source: str = "depthpro",
                    controls=None, mapping: str = "projection") -> dict:
    """Tune ``tau_occ`` and ``tau_edge`` on two development clips (rulings Q31, Q33).

    ``occlude_clip`` (``asymmetric_occlude_return_long_seed0``: static object, card) and
    ``moving_clip`` (``asymmetric_turntable_seed0``: turning object, no occluder) each run
    maskless after frame 0 for every ``tau_occ`` in ``grid``. A candidate is feasible when
    the moving clip's mean false-occluded fraction is <= ``MAX_FALSE_MOVING`` (5%) and the
    occlude clip's, over its occluder-free frames, is <= ``MAX_FALSE_STATIC`` (1%); false =
    occluded and GT-visible over silhouette and GT mask, per non-lost frame >= 1, averaged.
    Among feasible candidates the winner minimises the occlusion error duration (longest
    run, the runner's ``occlusion_frame`` rule, lost frames counting as empty) on the
    occlude clip; ties go to the lower moving-clip false fraction, then the lower tau_occ.
    With no feasible candidate, the lowest moving-clip false fraction wins and the record
    says ``constraint_unmet: true``. ``tau_edge``: p95 of ``edge_chamfer_px`` over both
    clips' healthy frames (non-lost, >= 1, silhouette IoU with the GT mask >= 0.8) at the
    winner. GT masks are used only here (development clips). ``controls``: None or a
    callable ``clip -> dict`` (e.g. GT depth for tests). Returns the record
    ``freeze_thresholds`` writes.
    """
    def cfg(clip):
        return RunConfig(experiment="exp8_tune", mask_source="gt", landmark_source=None,
                         write_videos=False, controls=dict(controls(clip) if controls else {}),
                         depth_source=None if depth_source in ("gt_depth", "gt_mesh") else depth_source)

    def run(clip, tau):
        method = PnPMasklessMethod(tau_occ=tau, tau_edge=math.inf, depth_source=depth_source,
                                   mapping=mapping)
        return _maskless_pass(clip, method, cfg(clip))

    candidates, runs = [], {}
    for tau in grid:
        occ_rows, mov_rows = run(occlude_clip, tau), run(moving_clip, tau)
        occ = occlusion_summary([r["has_occluded"] for r in occ_rows],
                                [r["in_error"] for r in occ_rows])
        static_false, n_static = _mean_false(occ_rows, occluder_free_only=True)
        moving_false, n_moving = _mean_false(mov_rows)
        feasible = bool(moving_false <= MAX_FALSE_MOVING and static_false <= MAX_FALSE_STATIC)
        candidates.append({
            "tau_occ": float(tau), **occ,
            "occlude_lost_frames": int(sum(r["lost"] for r in occ_rows)),
            "occlude_false_frac_free": static_false, "occlude_n_free_frames": n_static,
            "moving_false_frac": moving_false, "moving_n_frames": n_moving,
            "moving_lost_frames": int(sum(r["lost"] for r in mov_rows)),
            "feasible": feasible})
        runs[float(tau)] = (occ_rows, mov_rows)

    def nan_last(x):
        return x if np.isfinite(x) else math.inf

    feasible = [c for c in candidates if c["feasible"]]
    if feasible:
        best = min(feasible, key=lambda c: (c["max_run"], nan_last(c["moving_false_frac"]),
                                            c["tau_occ"]))
    else:
        best = min(candidates, key=lambda c: (nan_last(c["moving_false_frac"]), c["tau_occ"]))
    occ_rows, mov_rows = runs[best["tau_occ"]]
    chamfers = _healthy_chamfers(occ_rows) + _healthy_chamfers(mov_rows)
    if not chamfers:
        raise ValueError(f"no frame with silhouette IoU >= {EDGE_IOU_MIN} to set tau_edge")
    return {
        "tau_occ": best["tau_occ"],
        "tau_edge": float(np.percentile(chamfers, EDGE_PERCENTILE)),
        "constraint_unmet": not feasible,
        "clips": {"occlude": occlude_clip.id, "moving": moving_clip.id},
        "depth_source": depth_source,
        "mapping": mapping,
        "grid": [float(g) for g in grid],
        "constraints": {"max_false_moving": MAX_FALSE_MOVING,
                        "max_false_occlude_free": MAX_FALSE_STATIC},
        "candidates": candidates,
        "tau_edge_n_frames": {"occlude": len(_healthy_chamfers(occ_rows)),
                              "moving": len(_healthy_chamfers(mov_rows))},
        "occlusion_check": ("|gray - [3x3 min, 3x3 max] of gain-field * frame-0 prediction| > "
                            f"tau_occ, then close and open with a {CLEANUP_PX} px-radius disc"),
        "selection_rule": (
            "feasible: moving-clip mean false-occluded fraction <= "
            f"{MAX_FALSE_MOVING} and occlude-clip mean over occluder-free frames <= "
            f"{MAX_FALSE_STATIC} (false = occluded & GT-visible over silhouette & GT mask, per "
            "non-lost frame >= 1); among feasible, min occlusion error max_run on the occlude "
            "clip, tie-break lowest moving false fraction, then lower tau_occ; if none feasible, "
            "lowest moving false fraction (constraint_unmet). tau_edge: p"
            f"{EDGE_PERCENTILE} edge_chamfer_px pooled over both clips' non-lost frames >= 1 "
            f"with silhouette IoU vs GT >= {EDGE_IOU_MIN}, at the chosen tau_occ"),
        **git_info(),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def freeze_thresholds(record: dict, path: Path | None = None) -> Path:
    """Write a ``tune_thresholds`` record to ``data/cache/exp8_thresholds.json``.

    Only a record tuned on the two seed-0 dev clips with Depth Pro depth is accepted
    (a test or a GT-depth tuning cannot become the frozen thresholds).
    """
    expected = {"occlude": f"synthetic/{DEV_CLIP}", "moving": f"synthetic/{MOVING_DEV_CLIP}"}
    if record.get("clips") != expected:
        raise ValueError(f"refusing to freeze thresholds tuned on {record.get('clips')}; "
                         f"expected the dev clips {expected}")
    if record.get("depth_source") != FROZEN_DEPTH_SOURCE:
        raise ValueError(f"refusing to freeze thresholds tuned with depth "
                         f"{record.get('depth_source')!r}; expected {FROZEN_DEPTH_SOURCE!r}")
    path = Path(path) if path is not None else THRESHOLDS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    return path
