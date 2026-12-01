"""Offline runner: the one place methods are run, textured, composited and scored.

Every method goes through the same placement, texture lookup, shading and metric
suite. Per frame, the runner calls ``update``, checks the output with
``validate_output``, shades and composites it, and computes that frame's metrics
as it goes (uv maps are never all held in memory; landmark samples are).

Scoring rules decided here (plan, Metric definitions):

- Metrics read ``uv`` only where ``valid`` (NaN elsewhere).
- Coverage of a ``lost`` frame is 0: coverage is given an all-false ``valid``.
  Other metrics still read whatever valid uv a lost frame returns.
- An empty mask, or an empty ``valid``, skips shading and compositing: the
  output frame is the original frame and ``render_ms``/``composite_ms`` are null.
- Landmarks are sampled only where their state is ``visible``.
- Texture jumps use the per-frame median ``|uv - uv_ref|`` (dense GT), else the
  per-frame median landmark slip.
- Pose errors exclude frame 0 (the reference, error 0 by construction). The
  translation scale ``s`` is ``depth_scale`` of GT depth over the method's depth
  (``Z`` of ``pose @ obj_xyz``) on frame 0's valid mask pixels. With no method
  depth, or a non-finite ``depth_scale``, ``s`` falls back to 1 and ``s_source``
  says so. Both are logged as ``pose.s`` / ``pose.s_source``.
- ``device`` is what the method declares (``method.device`` or
  ``diagnostics["device"]``); ``None`` when it declares nothing.
- Videos: ``grid.mp4`` (numbered-grid diagnostic) and ``material.mp4``
  (``cfg.texture`` presentation).
- ``failures/`` holds the diagnostic composites of the 5 frames with the highest
  per-frame median slip (dense uv error when there are no landmarks).
"""
from __future__ import annotations

import heapq
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np

from ..camera import Intrinsics, transform
from ..data.clip import Clip
from ..data.masks import EDGETAM_SOURCE, load_mask_meta
from ..depth import DepthResult, cached_depth, resolve_depth_model
from ..groundtruth.schema import LandmarkSet
from ..intrinsics import resolve_intrinsics
from ..methods.base import InitData, WrapMethod, validate_output
from ..metrics import (changed_outside, coverage_frame, coverage_summary, depth_scale,
                       distortion_frame, distortion_summary, image_slip_frame, jump_count,
                       pose_errors, sample_uv, slip_from_samples)
from ..texture import Placement, checkerboard, composite, lookup, numbered_grid, shade
from .runlog import RUNS_DIR, JsonlWriter, git_info, make_run_dir, package_versions, write_json
from .video import VideoWriter, hatch, save_png

ORANGE_PEEL_PNG = Path(__file__).parents[3] / "data" / "textures" / "procedural_orange_peel.png"
INTRINSICS_MODES = ("dataset", "estimated", "guess")
N_FAILURES = 5


@dataclass
class RunConfig:
    experiment: str
    mask_source: str
    landmark_source: str | None
    texture: str = "orange_peel"
    controls: dict = field(default_factory=dict)
    seed: int = 0
    write_videos: bool = True
    label: str = ""
    intrinsics_mode: str = "dataset"
    focal_perturb: float | None = None
    depth_source: str | None = None
    mask_control: bool = False

    def to_log(self) -> dict:
        """All fields; ``controls`` is logged as its sorted keys only, plus ``control_values``:
        the string-valued controls (labels such as ``gt_depth_kind``) by value."""
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "controls"}
        d["controls"] = sorted(self.controls)
        d["control_values"] = {k: v for k, v in sorted(self.controls.items()) if isinstance(v, str)}
        return d


def load_texture(name: str) -> np.ndarray:
    """Presentation texture by name, RGB uint8."""
    if name == "orange_peel":
        img = cv2.imread(str(ORANGE_PEEL_PNG), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"cannot read texture {ORANGE_PEEL_PNG}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if name == "numbered_grid":
        return numbered_grid()
    if name == "checkerboard":
        return checkerboard()
    raise ValueError(f"unknown texture {name!r}; expected orange_peel, numbered_grid or checkerboard")


# --- run inputs: intrinsics and depth ---------------------------------------------

def resolve_K(clip: Clip, cfg: RunConfig, needs_K: bool) -> Intrinsics | None:
    """``resolve_intrinsics(clip, cfg.intrinsics_mode, cfg.focal_perturb)``; None if unneeded."""
    if cfg.intrinsics_mode not in INTRINSICS_MODES:
        raise ValueError(f"intrinsics_mode {cfg.intrinsics_mode!r} not in {INTRINSICS_MODES}")
    if not needs_K:
        return None
    return resolve_intrinsics(clip, cfg.intrinsics_mode, cfg.focal_perturb)


def resolve_depth(clip: Clip, cfg: RunConfig) -> DepthResult | None:
    """Frame-0 depth from ``cfg.depth_source`` (cached), RAW as the model produced it.

    Not rescaled to the run's ``K`` (ruling R13): a method that unprojects it
    rescales by ``K.fx / depth.focal_px`` itself (``rescale_depth_to_focal`` or
    ``match_depth_to_K`` in ``wrap3d.depth``).
    """
    if cfg.depth_source is None:
        return None
    return cached_depth(clip, resolve_depth_model(clip, cfg.depth_source))


def build_init(clip: Clip, method: WrapMethod, cfg: RunConfig) -> InitData:
    """Frame-0 ``InitData`` for ``method``; shared by the offline and replay runners."""
    masks = clip.masks[cfg.mask_source]
    mask0 = np.asarray(masks[0], bool)
    dense = clip.dense_gt
    placement = dense.placement if dense is not None else Placement.from_mask(mask0)
    return InitData(frame=clip.frame(0), mask=mask0, timestamp=float(clip.timestamps[0]),
                    K=resolve_K(clip, cfg, method.needs_K), placement=placement,
                    controls=dict(cfg.controls), depth=resolve_depth(clip, cfg))


# --- shared texture stage ---------------------------------------------------------

def shade_and_composite(texture, frame, mask, uv, valid):
    """Shade ``lookup(texture, uv)`` by the frame and composite into ``valid``.

    Returns ``(image, render_ms, composite_ms)``; with an empty mask or empty
    ``valid`` the image is the original frame and both times are ``None``.
    """
    if not mask.any() or not valid.any():
        return frame.copy(), None, None
    t0 = time.perf_counter()
    shaded = shade(lookup(texture, uv), frame, mask)
    t1 = time.perf_counter()
    out = composite(frame, shaded, valid)
    t2 = time.perf_counter()
    return out, (t1 - t0) * 1e3, (t2 - t1) * 1e3


def diagnostic_frame(grid, frame, mask, uv, valid):
    """Numbered grid composited into ``valid``; invalid in-mask pixels hatched."""
    out, _, _ = shade_and_composite(grid, frame, mask, uv, valid)
    return hatch(out, mask & ~valid)


# --- per-frame scorers ------------------------------------------------------------

class LandmarkScorer:
    """Collects ``sample_uv`` samples and per-frame slip (and image slip) as frames arrive."""

    def __init__(self, landmarks: LandmarkSet, with_image_slip: bool):
        self.landmarks = landmarks
        n = len(landmarks.landmarks)
        self.samples: dict[int, np.ndarray] = {}
        self.c = np.full((n, 2), np.nan)
        self.image_slip: list[float] | None = [] if with_image_slip else None

    def observe(self, t: int, uv: np.ndarray) -> float:
        """Record frame t's samples; return its median slip (NaN if nothing scored)."""
        lms = self.landmarks.landmarks
        pts = np.full((len(lms), 2), np.nan)
        for i, lm in enumerate(lms):
            entry = lm.track.get(t)
            if entry is not None and entry[2] == "visible":
                pts[i] = entry[:2]
        s = sample_uv(uv, pts)
        self.samples[t] = s
        for i, lm in enumerate(lms):
            if lm.first_frame == t:
                self.c[i] = s[i]
        scored = [i for i, lm in enumerate(lms) if t > lm.first_frame and np.isfinite(pts[i]).all()]
        if not scored:
            return float("nan")
        if self.image_slip is not None:
            px = image_slip_frame(uv, self.c[scored], pts[scored])
            self.image_slip.extend(px[np.isfinite(px)].tolist())
        err = np.linalg.norm(s[scored] - self.c[scored], axis=1)
        err = err[np.isfinite(err)]
        return float(np.median(err)) if err.size else float("nan")


def _finite(values) -> np.ndarray:
    v = np.asarray([x for x in values if x is not None], float)
    return v[np.isfinite(v)]


def _pct(values, q: float) -> float | None:
    v = _finite(values)
    return float(np.percentile(v, q)) if v.size else None


def _method_depth(out, mask: np.ndarray) -> np.ndarray | None:
    """Z of the method's points in the current camera, NaN outside valid; None if unavailable."""
    if out.obj_xyz is None or out.pose is None:
        return None
    P = transform(np.asarray(out.pose, float), np.asarray(out.obj_xyz, float).reshape(-1, 3))
    Z = P[:, 2].reshape(mask.shape)
    return np.where(out.valid, Z, np.nan)


def loggable_meta(meta: dict) -> dict:
    """``clip.meta`` for run.json: lazy per-frame sequences (e.g. YCB-V's ``sensor_depth``)
    are logged as a description, not their data; everything else is logged as is."""
    def one(v):
        if isinstance(v, Sequence) and not isinstance(v, (str, bytes, list, tuple)):
            return f"<{type(v).__name__}: {len(v)} frames, not logged>"
        return v
    return {k: one(v) for k, v in meta.items()}


def input_provenance(clip: Clip, cfg: RunConfig) -> dict:
    """Landmark notes / pseudo-label error / exclusions, and the EdgeTAM pick for cached masks."""
    lms = clip.landmarks.get(cfg.landmark_source) if cfg.landmark_source is not None else None
    return {
        "landmark_notes": lms.notes if lms is not None else None,
        "landmark_error_px": lms.pseudo_label_error_px if lms is not None else None,
        "landmark_exclusions": lms.exclusions if lms is not None else None,
        "mask_meta": load_mask_meta(clip.id) if cfg.mask_source == EDGETAM_SOURCE else None,
    }


# --- runner -----------------------------------------------------------------------

def run_offline(clip: Clip, method: WrapMethod, cfg: RunConfig, out_root: Path = RUNS_DIR) -> Path:
    """Run ``method`` over ``clip`` and write a run directory; returns its path.

    Writes ``run.json`` (config and provenance), ``per_frame.jsonl``,
    ``metrics.json``, ``failures/`` and, if ``cfg.write_videos``,
    ``grid.mp4`` (diagnostic) and ``material.mp4`` (presentation).
    """
    clip.validate()
    if cfg.mask_source not in clip.masks:
        raise ValueError(f"{clip.id}: no mask source {cfg.mask_source!r}; have {sorted(clip.masks)}")
    masks = clip.masks[cfg.mask_source]
    landmarks = None
    if cfg.landmark_source is not None:
        if cfg.landmark_source not in clip.landmarks:
            raise ValueError(f"{clip.id}: no landmark source {cfg.landmark_source!r}; "
                             f"have {sorted(clip.landmarks)}")
        landmarks = clip.landmarks[cfg.landmark_source]
    init = build_init(clip, method, cfg)
    K, depth, placement = init.K, init.depth, init.placement
    dense = clip.dense_gt
    texture = load_texture(cfg.texture)
    grid = numbered_grid()

    run_dir = make_run_dir(out_root, cfg.experiment, clip.id, method.name)
    run = {
        "run_id": run_dir.name,
        "status": "running",
        "clip_id": clip.id,
        "n_frames": clip.n_frames,
        "method": method.name,
        "needs_K": method.needs_K,
        "config": cfg.to_log(),
        **git_info(),
        "versions": package_versions(),
        "device": getattr(method, "device", None),  # None: the method declared none
        "K": K,
        "K_source": K.source if K is not None else None,
        "mask_source": cfg.mask_source,
        "landmark_source": cfg.landmark_source,
        "landmark_strength": landmarks.strength if landmarks is not None else None,
        "controls_used": sorted(cfg.controls),
        "control": bool(cfg.controls) or cfg.mask_control,
        "seed": cfg.seed,
        "placement": placement,
        "depth_model": depth.model_id if depth is not None else None,
        "depth": depth.meta() if depth is not None else None,
        "clip_meta": loggable_meta(clip.meta),
        **input_provenance(clip, cfg),
    }
    write_json(run_dir / "run.json", run)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    t0 = time.perf_counter()
    method.initialize(init)
    startup_ms = (time.perf_counter() - t0) * 1e3

    scorer = LandmarkScorer(landmarks, with_image_slip=dense is not None) if landmarks else None
    covs, cov_gts, losts, update_ms, render_ms, composite_ms = [], [], [], [], [], []
    distortion_frames, n_excluded = [], 0
    jump_series: list[float] = []
    T_est, T_gt = [], []
    s, s_source = 1.0, "fallback:1.0 (method returned no depth on frame 0)"
    changed_px = 0
    failures: list[tuple[float, int, np.ndarray]] = []
    device_seen = None
    failures_dir = run_dir / "failures"
    failures_dir.mkdir()
    diag_video = VideoWriter(run_dir / "grid.mp4") if cfg.write_videos else None
    pres_video = VideoWriter(run_dir / "material.mp4") if cfg.write_videos else None

    try:
        with JsonlWriter(run_dir / "per_frame.jsonl") as rows:
            for t in range(clip.n_frames):
                frame = clip.frame(t)
                mask = np.asarray(masks[t], bool)
                u0 = time.perf_counter()
                out = method.update(frame, mask, float(clip.timestamps[t]))
                u_ms = (time.perf_counter() - u0) * 1e3
                validate_output(out, mask)
                valid = np.asarray(out.valid, bool)
                uv = np.where(valid[..., None], out.uv, np.float32(np.nan)).astype(np.float32)
                if "device" in out.diagnostics:
                    device_seen = out.diagnostics["device"]

                pres, r_ms, c_ms = shade_and_composite(texture, frame, mask, uv, valid)
                diag = diagnostic_frame(grid, frame, mask, uv, valid)
                changed_px += changed_outside(frame, pres, mask)

                cov_valid = np.zeros_like(valid) if out.lost else valid
                frame_slip = scorer.observe(t, uv) if scorer is not None else float("nan")
                uv_err = float("nan")
                if dense is not None:
                    gt = dense.frame(t)
                    gt_defined = np.asarray(gt.visible, bool) & np.isfinite(gt.uv_ref).all(-1)
                    uv_gt = np.where(gt_defined[..., None], gt.uv_ref, np.nan)
                    cov, cov_gt = coverage_frame(cov_valid, mask, gt_defined)
                    d = distortion_frame(uv, uv_gt, mask)
                    distortion_frames.append({"logdet": d["logdet"].astype(np.float32),
                                              "aniso": d["aniso"].astype(np.float32)})
                    n_excluded += d["n_excluded"]
                    both = valid & mask & gt_defined
                    if both.any():
                        uv_err = float(np.median(np.linalg.norm(uv[both] - uv_gt[both], axis=1)))
                    jump_series.append(uv_err)
                    T_gt.append(np.asarray(gt.T_cam_obj, float))
                    T_est.append(None if out.lost or out.pose is None else np.asarray(out.pose, float))
                    if t == 0:
                        Z = _method_depth(out, mask)
                        if Z is not None:
                            s = depth_scale(gt.depth, Z, mask & valid)
                            s_source = "depth_scale(gt depth, method Z) on frame 0 valid mask"
                            if not np.isfinite(s):
                                s, s_source = 1.0, ("fallback:1.0 (depth_scale non-finite: no "
                                                    "finite positive GT/method depth overlap "
                                                    "on frame 0)")
                else:
                    cov, cov_gt = coverage_frame(cov_valid, mask)
                    if scorer is not None:
                        jump_series.append(frame_slip)

                score = frame_slip if scorer is not None else uv_err
                if np.isfinite(score):
                    item = (score, t, diag)
                    if len(failures) < N_FAILURES:
                        heapq.heappush(failures, item)
                    elif score > failures[0][0]:
                        heapq.heapreplace(failures, item)
                if diag_video is not None:
                    diag_video.write(diag)
                    pres_video.write(pres)

                covs.append(cov)
                cov_gts.append(cov_gt)
                losts.append(bool(out.lost))
                update_ms.append(u_ms)
                render_ms.append(r_ms)
                composite_ms.append(c_ms)
                rows.write({"t": t, "coverage": cov, "coverage_gt": cov_gt, "lost": bool(out.lost),
                            "landmark_slip_median": frame_slip,
                            "update_ms": u_ms, "render_ms": r_ms, "composite_ms": c_ms,
                            "diagnostics": out.diagnostics})
    finally:
        for v in (diag_video, pres_video):
            if v is not None:
                v.close()

    failure_index = []
    for score, t, img in sorted(failures, reverse=True):
        name = f"t{t:06d}.png"
        save_png(failures_dir / name, img)
        failure_index.append({"t": t, "score": score, "file": name})
    write_json(failures_dir / "failures.json",
               {"score": "median_slip_tiles" if scorer is not None else "median_uv_err_tiles",
                "frames": failure_index})

    metrics = {
        "slip": None, "image_slip_px": None, "distortion": None,
        "coverage": coverage_summary(covs), "coverage_gt": None,
        "jumps": jump_count(np.asarray(jump_series)) if jump_series else None,
        "pose": None,
        "lost_frac": float(np.mean(losts)) if losts else None,
        "preservation_changed_px": changed_px,
        "timing_ms": {"update_p50": _pct(update_ms, 50), "update_p95": _pct(update_ms, 95),
                      "render_p50": _pct(render_ms, 50), "composite_p50": _pct(composite_ms, 50)},
        "startup_ms": startup_ms,
    }
    if scorer is not None:
        r = slip_from_samples(scorer.samples, landmarks)
        metrics["slip"] = {"median": r.median, "p95": r.p95, "missing_frac": r.missing_frac,
                           "n_obs": r.n_obs}
        if scorer.image_slip is not None:
            metrics["image_slip_px"] = {"median": _pct(scorer.image_slip, 50),
                                        "p95": _pct(scorer.image_slip, 95)}
    if dense is not None:
        metrics["distortion"] = {**distortion_summary(distortion_frames), "n_excluded": n_excluded}
        metrics["coverage_gt"] = coverage_summary([c for c in cov_gts if c is not None])
        if any(T is not None for T in T_est):
            e = pose_errors(T_est, T_gt, s, dense.diameter)
            metrics["pose"] = {"rot_deg_median": _pct(e["rot_deg"][1:], 50),
                               "rot_deg_p95": _pct(e["rot_deg"][1:], 95),
                               "trans_frac_median": _pct(e["trans_frac"][1:], 50),
                               "s": s, "s_source": s_source}
    write_json(run_dir / "metrics.json", metrics)

    run.update(status="complete", device=device_seen or run["device"],
               video_codec={"grid": diag_video.codec, "material": pres_video.codec}
               if diag_video is not None else None)
    write_json(run_dir / "run.json", run)
    return run_dir
