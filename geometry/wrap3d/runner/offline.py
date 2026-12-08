"""Offline runner: the one place methods are run, textured, composited and scored.

Every method goes through the same placement, texture lookup, shading and metric
suite. Per frame, the runner calls ``update``, checks the output with
``validate_output``, shades and composites it, and computes that frame's metrics
as it goes (coordinate maps are never all held in memory; landmark samples are).

Scoring rules decided here (plan, Metric definitions):

- Metrics read texture coordinates only where ``valid`` (NaN elsewhere).
- Object-space tile size and origin are fixed by the frame-0 output.
- Coverage of a ``lost`` frame is 0: coverage is given an all-false ``valid``.
  Other metrics still read whatever valid coordinates a lost frame returns.
- An empty mask, or an empty ``valid``, skips shading and compositing: the
  output frame is the original frame and ``render_ms``/``composite_ms`` are null.
- Landmarks are sampled only where their state is ``visible``.
- Texture jumps use the per-frame median coordinate error in tile units
  (dense GT), else the per-frame median landmark slip.
- Pose errors exclude frame 0 (the reference, error 0 by construction). The
  translation scale ``s`` is ``depth_scale`` of GT depth over the method's depth
  (``Z`` of ``pose @ obj_xyz``) on frame 0's valid mask pixels. With no method
  depth, or a non-finite ``depth_scale``, ``s`` falls back to 1 and ``s_source``
  says so. Both are logged as ``pose.s`` / ``pose.s_source``.
- ``device`` is what the method declares (``method.device`` or
  ``diagnostics["device"]``); ``None`` when it declares nothing.
- Further metrics (plan, "Further metrics") are computed only when their inputs
  exist, else logged as null:

  - ``geometry_stability`` needs landmarks, ``K``, and a non-lost frame with a pose
    and fresh depth in ``WrapOutput.aux["depth"]`` (never logged). Its diameter is
    ``dense_gt.diameter / pose.s`` in the method's units, or without dense GT the
    bounding-box diagonal of frame 0's valid object points.
  - ``symmetry_axis`` needs dense GT poses, a method pose and
    ``clip.meta["symmetry_axis_obj"]`` (GT object frame, mapped into C0 through the
    first GT pose); frame 0 is excluded as for pose errors.
  - ``reappearance`` needs landmarks; ``update_discontinuity`` needs the jump series
    and reads ``async_integrated:*`` events; ``budget`` is foreground plus job ms.
  - ``foldovers`` needs ``aux["mesh_verts_2d"]``/``aux["mesh_faces"]`` (frame 0 is the
    reference); ``jitter`` needs landmarks; ``jandf`` needs ``clip.masks["gt"]`` and scores
    the mask the method SHOWS (Q19): the input mask the runner gave it that frame, or
    ``out.aux["shown_mask"]`` when a method renders its own silhouette. Lost frames are
    scored with whatever mask was shown, never an empty one. ``jandf_valid_region`` is a
    secondary key scoring the textured region (empty when lost). Masks are packed per
    frame and scored after the memory monitor stops, so layer 1's torch import never
    counts toward peak memory; ``occlusion_error`` needs the scoring-only
    ``silhouette_gt`` and ``occluder_gt`` masks (Q7); ``memory`` (peak RSS and MPS driver
    memory, ``None`` when MPS is absent) is always recorded.
  - ``hidden_side`` (Exp 10, only when ``cfg.hidden_side``; else the key is absent): needs
    dense GT and object-mode output, else null. ``HiddenSideScorer`` with the clip's dataset
    ``K``; writes ``hidden_side.npz`` (stride-4 ``err``/``cls`` grids) beside metrics.json.
    Its grids are spooled to disk during the loop and its medians are histogram-based, so
    scoring adds nothing to the measured peak memory.
- ``prepass`` / ``prepass_incomplete`` go into run.json for methods exposing a pre-pass cache
  (``method.prepass``); frames missing from the cache are the method's to report ``lost``.
- Videos: ``grid.mp4`` (numbered-grid diagnostic) and ``material.mp4``
  (``cfg.texture`` presentation).
- ``failures/`` holds the diagnostic composites of the 5 frames with the highest
  per-frame median slip (dense coordinate error when there are no landmarks).
"""
from __future__ import annotations

import heapq
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import cv2
import numpy as np

from ..gl import gl_shade_and_composite, gpu_enabled
from ..camera import Intrinsics, transform
from ..data.clip import Clip
from ..data.masks import EDGETAM_SOURCE, load_mask_meta
from ..depth import DepthResult, FrameDepthProvider, cached_depth, resolve_depth_model
from ..groundtruth.schema import LandmarkSet
from ..intrinsics import resolve_intrinsics
from ..methods.base import InitData, WrapMethod, coord_map, validate_output
from ..metrics import (AUX_DEPTH, AUX_MESH_FACES, AUX_MESH_VERTS, MemoryMonitor, axis_in_c0,
                       changed_outside, compute_budget, coordinate_jitter, coverage_frame,
                       coverage_summary, depth_scale, distortion_frame, distortion_summary,
                       foldover_count, foldover_summary, geometry_stability, image_slip_frame,
                       HiddenSideScorer,
                       jandf, jump_count, landmark_3d_positions, occlusion_frame,
                       occlusion_summary, pose_errors, pose_errors_axis, reappearance,
                       sample_uv, slip_from_samples, update_discontinuity)
from ..metrics.hidden_side import NPZ_NAME as HIDDEN_SIDE_NPZ
from ..texture import Placement, checkerboard, composite, lookup, numbered_grid, shade, triplanar
from ..async_worker import DeferredWorker, WorkerAdapter
from .runlog import RUNS_DIR, JsonlWriter, git_info, make_run_dir, package_versions, write_json
from .video import VideoWriter, hatch, save_png

ORANGE_PEEL_PNG = Path(__file__).parents[3] / "data" / "textures" / "procedural_orange_peel.png"
INTRINSICS_MODES = ("dataset", "estimated", "guess")
N_FAILURES = 5
MAX_DIAGNOSTIC_ARRAY_SIZE = 64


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
    worker_kind: str = "deferred"
    nominal_ms: dict[str, float] = field(default_factory=dict)
    hidden_side: bool = False

    def to_log(self) -> dict:
        """All fields; ``controls`` is logged as its sorted keys only, plus ``control_values``:
        the string-valued controls (labels such as ``gt_depth_kind``) by value."""
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "controls"}
        d["controls"] = sorted(self.controls)
        d["control_values"] = {k: v for k, v in sorted(self.controls.items()) if isinstance(v, str)}
        return d


def _scoring_K(clip: Clip) -> Intrinsics:
    """The clip's dataset K: ground-truth scoring projects true points, whatever K the method got."""
    if clip.K is None:
        raise ValueError(f"{clip.id}: hidden_side scoring needs the clip's dataset K")
    return clip.K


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


def build_init(clip: Clip, method: WrapMethod, cfg: RunConfig,
               mask0: np.ndarray | None = None) -> InitData:
    """Frame-0 ``InitData`` for ``method``; shared by the offline and replay runners.

    ``mask0`` (a mask policy's frame-0 mask) replaces ``clip.input_masks(cfg.mask_source)[0]``.
    """
    if mask0 is None:
        mask0 = clip.input_masks(cfg.mask_source)[0]
    if mask0 is None:
        raise ValueError(f"{clip.id}: frame 0 needs a mask for initialization")
    mask0 = np.asarray(mask0, bool)
    timestamps = np.asarray(clip.timestamps, float)
    if timestamps.shape != (clip.n_frames,) or not np.isfinite(timestamps).all():
        raise ValueError(f"{clip.id}: expected one finite source timestamp per frame")
    frame_indices = {timestamp: index for index, timestamp in enumerate(timestamps.tolist())}
    if len(frame_indices) != clip.n_frames:
        raise ValueError(f"{clip.id}: duplicate source timestamps are ambiguous")
    dense = clip.dense_gt
    placement = dense.placement if dense is not None else Placement.from_mask(mask0)
    K = resolve_K(clip, cfg, method.needs_K)
    return InitData(frame=clip.frame(0), mask=mask0, timestamp=float(timestamps[0]),
                    K=K, placement=placement,
                    controls=dict(cfg.controls), depth=resolve_depth(clip, cfg),
                    clip_id=clip.id, _frame_indices=frame_indices,
                    frame_depth=FrameDepthProvider(clip, mask0, K) if K is not None else None)


def update_mask(mask: np.ndarray | None, method: WrapMethod, index: int) -> np.ndarray | None:
    """Normalize a supplied mask and require an explicit opt-in for missing masks."""
    if mask is not None:
        return np.asarray(mask, bool)
    if not getattr(method, "supports_maskless", False):
        raise ValueError(f"{method.name}: missing mask at frame {index}, requires supports_maskless")
    return None


# --- shared texture stage ---------------------------------------------------------

def shade_and_composite(texture, frame, mask, coord, valid, normals=None):
    """Sample the texture, shade it by the frame and composite into ``valid``.

    Returns ``(image, render_ms, composite_ms)``; with an empty mask or empty
    ``valid`` the image is the original frame and both times are ``None``. With
    ``WRAP3D_GPU=1`` the work runs on the GPU (``wrap3d.gl.gl_shade_and_composite``).
    """
    if gpu_enabled():
        return gl_shade_and_composite(texture, frame, mask, coord, valid, normals)
    if not mask.any() or not valid.any():
        return frame.copy(), None, None
    t0 = time.perf_counter()
    layer = lookup(texture, coord) if normals is None else triplanar(texture, coord, normals)
    shaded = shade(layer, frame, mask)
    t1 = time.perf_counter()
    out = composite(frame, shaded, valid)
    t2 = time.perf_counter()
    return out, (t1 - t0) * 1e3, (t2 - t1) * 1e3


def diagnostic_frame(grid, frame, mask, coord, valid, normals=None):
    """Numbered grid composited into ``valid``; invalid in-mask pixels hatched."""
    out, _, _ = shade_and_composite(grid, frame, mask, coord, valid, normals)
    return hatch(out, mask & ~valid)


# --- per-frame scorers ------------------------------------------------------------

class LandmarkScorer:
    """Collects ``sample_uv`` samples and per-frame slip (and image slip) as frames arrive."""

    def __init__(self, landmarks: LandmarkSet, with_image_slip: bool, coord_dims: int = 2):
        self.landmarks = landmarks
        n = len(landmarks.landmarks)
        self.samples: dict[int, np.ndarray] = {}
        self.c = np.full((n, coord_dims), np.nan)
        self.image_slip: list[float] | None = [] if with_image_slip else None

    def visible_points(self, t: int) -> np.ndarray:
        """(N,2) annotated positions at frame t; NaN unless the state is ``visible``."""
        lms = self.landmarks.landmarks
        pts = np.full((len(lms), 2), np.nan)
        for i, lm in enumerate(lms):
            entry = lm.track.get(t)
            if entry is not None and entry[2] == "visible":
                pts[i] = entry[:2]
        return pts

    def observe(self, t: int, coords: np.ndarray) -> float:
        """Record frame t's samples; return its median slip (NaN if nothing scored)."""
        lms = self.landmarks.landmarks
        pts = self.visible_points(t)
        s = sample_uv(coords, pts)
        self.samples[t] = s
        for i, lm in enumerate(lms):
            if lm.first_frame == t:
                self.c[i] = s[i]
        scored = [i for i, lm in enumerate(lms) if t > lm.first_frame and np.isfinite(pts[i]).all()]
        if not scored:
            return float("nan")
        if self.image_slip is not None:
            px = image_slip_frame(coords, self.c[scored], pts[scored])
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


def _bbox_diagonal(out) -> float | None:
    """Bounding-box diagonal of the valid finite object points, or None."""
    if out.obj_xyz is None:
        return None
    P = np.asarray(out.obj_xyz, float)[np.asarray(out.valid, bool)]
    P = P[np.isfinite(P).all(axis=1)]
    if len(P) < 2:
        return None
    d = float(np.linalg.norm(P.max(axis=0) - P.min(axis=0)))
    return d if d > 0 else None


def _summary(values) -> dict:
    """Median and p95 over frames 1.. (frame 0 is the reference)."""
    return {"median": _pct(values[1:], 50), "p95": _pct(values[1:], 95)}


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


def prepass_provenance(method, clip: Clip, cfg: RunConfig) -> dict:
    """Pre-pass keys for a method exposing a cache as ``method.prepass``
    (``wrap3d.prepass.PrepassCache``); ``{}`` for any other method. Completeness is judged against
    the clip, a missing or partial cache is flagged, never repaired (Q4/K18)."""
    cache = getattr(method, "prepass", None)
    if cache is None:
        return {}
    from ..prepass import prepass_run_info      # prepass imports this module
    return prepass_run_info(cache, clip, cfg)


# --- runner -----------------------------------------------------------------------

def check_mask_policy(cfg: RunConfig, mask_policy) -> None:
    """A mask policy needs ``cfg.mask_source == POLICY_MASK_SOURCE``, and that source needs one."""
    from .mask_policy import POLICY_MASK_SOURCE     # mask_policy imports wrap3d.data and methods
    if mask_policy is not None and cfg.mask_source != POLICY_MASK_SOURCE:
        raise ValueError(f"a mask policy needs mask_source={POLICY_MASK_SOURCE!r}, "
                         f"got {cfg.mask_source!r}")
    if mask_policy is None and cfg.mask_source == POLICY_MASK_SOURCE:
        raise ValueError(f"mask_source={POLICY_MASK_SOURCE!r} needs a mask_policy")


def run_offline(clip: Clip, method: WrapMethod, cfg: RunConfig, out_root: Path = RUNS_DIR,
                mask_policy=None) -> Path:
    """Run ``method`` over ``clip`` and write a run directory; returns its path.

    Writes ``run.json`` (config and provenance), ``per_frame.jsonl``,
    ``metrics.json``, ``failures/`` and, if ``cfg.write_videos``,
    ``grid.mp4`` (diagnostic) and ``material.mp4`` (presentation).

    ``mask_policy`` (Experiment 8, ``wrap3d.runner.mask_policy``) supplies the masks in
    place of ``clip.input_masks``: its frame-0 SAM 3 mask is the ``InitData`` mask (that
    call is added to ``startup_ms``), and per frame the timed region runs
    ``mask_for``, ``update`` and ``on_result``, so ``update_ms`` / ``foreground_ms``
    include synchronous segmentation and its jobs count in ``job_ms``. Rows gain
    ``segmentation`` (the policy's record plus ``method_update_ms``, the update alone);
    run.json gains ``mask_policy`` (parameters and call summary) and ``mask_source``
    reads ``mask_policy:<name>``. Without a policy nothing changes.
    """
    if cfg.worker_kind != "deferred":
        raise ValueError("run_offline requires worker_kind='deferred'")
    clip.validate()
    check_mask_policy(cfg, mask_policy)
    masks = clip.input_masks(cfg.mask_source) if mask_policy is None else None
    landmarks = None
    if cfg.landmark_source is not None:
        if cfg.landmark_source not in clip.landmarks:
            raise ValueError(f"{clip.id}: no landmark source {cfg.landmark_source!r}; "
                             f"have {sorted(clip.landmarks)}")
        landmarks = clip.landmarks[cfg.landmark_source]
    policy_mask0, policy_start_ms = None, 0.0
    if mask_policy is not None:
        p0 = time.perf_counter()
        policy_mask0 = mask_policy.start(clip)
        policy_start_ms = (time.perf_counter() - p0) * 1e3
    init = build_init(clip, method, cfg, mask0=policy_mask0)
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
        "method_params": getattr(method, "run_params", None),  # e.g. a BA solver budget
        "needs_K": method.needs_K,
        "config": cfg.to_log(),
        **git_info(),
        "versions": package_versions(),
        "device": getattr(method, "device", None),  # None: the method declared none
        "worker_kind": cfg.worker_kind,
        "nominal_ms": dict(cfg.nominal_ms),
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
    if mask_policy is not None:
        run["mask_source"] = f"{cfg.mask_source}:{mask_policy.name}"
    write_json(run_dir / "run.json", run)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    worker = WorkerAdapter(DeferredWorker(cfg.nominal_ms))
    method.worker = worker
    if mask_policy is not None:
        mask_policy.attach(method, worker)
        run["mask_policy"] = mask_policy.run_params()   # after attach: e.g. tau_edge is known
    jobs_before_initialize = worker.busy_ms_total
    memory = MemoryMonitor().start()
    t0 = time.perf_counter()
    try:
        method.initialize(init)
    except BaseException:
        memory.stop()
        raise
    startup_ms = (time.perf_counter() - t0) * 1e3 + policy_start_ms
    startup_job_ms = max(0.0, worker.busy_ms_total - jobs_before_initialize)
    run.update(prepass_provenance(method, clip, cfg))   # a method reading a pre-pass cache exposes it as .prepass
    write_json(run_dir / "run.json", run)

    scorer = None
    secondary_uv_scorer = None
    has_secondary_uv = False
    coord_kind = None
    tile_world0 = tile_origin0 = None
    covs, cov_gts, coverage_uvs, losts, update_ms, foreground_ms, job_ms_series = [], [], [], [], [], [], []
    render_ms, composite_ms = [], []
    distortion_frames, n_excluded = [], 0
    jump_series: list[float] = []
    T_est, T_gt = [], []
    s, s_source = 1.0, "fallback:1.0 (method returned no depth on frame 0)"
    changed_px = 0
    stability_positions: dict[int, np.ndarray] = {}
    obj_diagonal0 = None
    mesh0 = None
    foldover_counts: list[int] = []
    jf_packed: list[tuple] = []   # (shown, valid-region, gt) bit-packed per frame
    occ_has, occ_err = [], []
    hidden_scorer = None
    gt_masks = clip.masks.get("gt")
    occluder_masks, silhouette_masks = clip.masks.get("occluder_gt"), clip.masks.get("silhouette_gt")
    events_by_frame: dict[int, list[str]] = {}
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
                if mask_policy is None:
                    mask = update_mask(masks[t], method, t)
                worker.prefetch(t, frame_waiting=True)
                jobs_before = worker.busy_ms_total
                u0 = time.perf_counter()
                if mask_policy is not None:
                    mask = update_mask(mask_policy.mask_for(t, frame, method), method, t)
                    m0 = time.perf_counter()
                out = method.update(frame, mask, float(clip.timestamps[t]))
                if mask_policy is not None:
                    method_update_ms = (time.perf_counter() - m0) * 1e3
                    seg_record = mask_policy.on_result(t, frame, out)
                u_ms = (time.perf_counter() - u0) * 1e3
                frame_job_ms = max(0.0, worker.busy_ms_total - jobs_before)
                frame_foreground_ms = max(0.0, u_ms - frame_job_ms)
                if t == 0:
                    frame_job_ms += startup_job_ms
                worker.prefetch(t, frame_waiting=True)
                out.events.extend(worker.drain_events())
                validate_output(out, mask, frame_shape=frame.shape[:2])
                if t == 0:
                    coord_kind = out.coord_kind
                    uv_dense = coord_kind == "uv" and dense is not None
                    run["coord_kind"] = coord_kind
                    run["metrics_enabled"] = {
                        "distortion": uv_dense,
                        "image_slip_px": uv_dense and landmarks is not None,
                    }
                    if landmarks is not None:
                        scorer = LandmarkScorer(landmarks, with_image_slip=uv_dense,
                                                coord_dims=2 if coord_kind == "uv" else 3)
                        if "uv_secondary" in out.aux:
                            secondary_uv_scorer = LandmarkScorer(landmarks, with_image_slip=False)
                    obj_diagonal0 = _bbox_diagonal(out)
                elif out.coord_kind != coord_kind:
                    raise ValueError(f"{method.name}: coord_kind changed from {coord_kind!r} "
                                     f"to {out.coord_kind!r} at frame {t}")

                if coord_kind == "obj":
                    if t == 0:
                        tile_world0 = out.tile_world
                        tile_origin0 = np.array(out.tile_origin, copy=True)
                    elif out.tile_world != tile_world0:
                        raise ValueError(f"{method.name}: tile_world changed from frame 0 "
                                         f"({tile_world0}) to frame {t} ({out.tile_world})")
                    elif not np.array_equal(out.tile_origin, tile_origin0):
                        raise ValueError(f"{method.name}: tile_origin changed from frame 0 "
                                         f"({tile_origin0}) to frame {t} ({out.tile_origin})")

                valid = np.asarray(out.valid, bool)
                if mask is None:
                    mask = valid if out.silhouette is None else np.asarray(out.silhouette, bool)
                coords = np.where(valid[..., None], coord_map(out), np.nan)
                uv_secondary = out.aux.get("uv_secondary")
                if uv_secondary is not None:
                    has_secondary_uv = True
                    uv_secondary = np.asarray(uv_secondary, float)
                    if uv_secondary.shape != (*valid.shape, 2):
                        raise ValueError(f"{method.name}: aux['uv_secondary'] shape "
                                         f"{uv_secondary.shape} != {(*valid.shape, 2)}")
                    secondary_valid = np.isfinite(uv_secondary).all(axis=-1)
                    coverage_uv = float((secondary_valid & mask).sum()) / max(int(mask.sum()), 1)
                    if secondary_uv_scorer is None and landmarks is not None:
                        secondary_uv_scorer = LandmarkScorer(landmarks, with_image_slip=False)
                    secondary_slip = (secondary_uv_scorer.observe(t, uv_secondary)
                                      if secondary_uv_scorer is not None else float("nan"))
                else:
                    coverage_uv, secondary_slip = 0.0, float("nan")
                    if secondary_uv_scorer is not None:
                        secondary_slip = secondary_uv_scorer.observe(
                            t, np.full((*valid.shape, 2), np.nan, dtype=np.float32))
                coverage_uvs.append(coverage_uv)
                normals = None
                if coord_kind == "obj":
                    render_coord = np.where(valid[..., None],
                                            (out.obj_xyz - tile_origin0) / tile_world0,
                                            np.nan)
                    normals = np.where(valid[..., None], out.normals_obj, 0.0)
                else:
                    coords = coords.astype(np.float32, copy=False)
                    render_coord = coords
                if "device" in out.diagnostics:
                    device_seen = out.diagnostics["device"]

                pres, r_ms, c_ms = shade_and_composite(texture, frame, mask, render_coord, valid,
                                                       normals)
                diag = diagnostic_frame(grid, frame, mask, render_coord, valid, normals)
                changed_px += changed_outside(frame, pres, mask)

                cov_valid = np.zeros_like(valid) if out.lost else valid
                frame_slip = scorer.observe(t, coords) if scorer is not None else float("nan")
                if (scorer is not None and K is not None and not out.lost
                        and out.pose is not None and AUX_DEPTH in out.aux):
                    stability_positions[t] = landmark_3d_positions(
                        out.aux[AUX_DEPTH], out.pose, K, scorer.visible_points(t))
                if out.events:
                    events_by_frame[t] = list(out.events)
                if AUX_MESH_VERTS in out.aux and AUX_MESH_FACES in out.aux:
                    if mesh0 is None:
                        mesh0 = (np.asarray(out.aux[AUX_MESH_VERTS], float),
                                 np.asarray(out.aux[AUX_MESH_FACES], int))
                    foldover_counts.append(foldover_count(out.aux[AUX_MESH_VERTS], mesh0[0], mesh0[1]))
                if gt_masks is not None and gt_masks[t] is not None:
                    shown = out.aux.get("shown_mask", mask)
                    jf_packed.append(tuple(np.packbits(np.asarray(m, bool)) for m in
                                           (shown, cov_valid, gt_masks[t])) + (mask.shape,))
                if occluder_masks is not None and silhouette_masks is not None:
                    occluder, silhouette = occluder_masks[t], silhouette_masks[t]
                    if occluder is not None and silhouette is not None:
                        has, err = occlusion_frame(cov_valid, occluder, silhouette)
                        occ_has.append(has)
                        occ_err.append(err)
                    else:
                        occ_has.append(False)
                        occ_err.append(False)
                dense_err = float("nan")
                if dense is not None:
                    gt = dense.frame(t)
                    T_gt.append(np.asarray(gt.T_cam_obj, float))
                    T_est.append(None if out.lost or out.pose is None else np.asarray(out.pose, float))
                    gt_defined = np.asarray(gt.visible, bool)
                    if coord_kind == "uv":
                        gt_defined = gt_defined & np.isfinite(gt.uv_ref).all(-1)
                        uv_gt = np.where(gt_defined[..., None], gt.uv_ref, np.nan)
                        d = distortion_frame(coords, uv_gt, mask)
                        distortion_frames.append({"logdet": d["logdet"].astype(np.float32),
                                                  "aniso": d["aniso"].astype(np.float32)})
                        n_excluded += d["n_excluded"]
                    cov, cov_gt = coverage_frame(cov_valid, mask, gt_defined)
                    both = valid & mask & gt_defined
                    if both.any():
                        ref = (uv_gt[both] if coord_kind == "uv"
                               else transform(T_gt[0], gt.obj_xyz[both]) / tile_world0)
                        dense_err = float(np.median(np.linalg.norm(coords[both] - ref, axis=1)))
                    jump_series.append(dense_err)
                    if cfg.hidden_side and coord_kind == "obj":
                        if t == 0:
                            hidden_scorer = HiddenSideScorer(
                                _scoring_K(clip), dense,
                                spool_path=run_dir / (HIDDEN_SIDE_NPZ + ".spool"))
                        hidden_scorer.add_frame(t, out, mask, gt=gt)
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

                score = frame_slip if scorer is not None else dense_err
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
                foreground_ms.append(frame_foreground_ms)
                job_ms_series.append(frame_job_ms)
                render_ms.append(r_ms)
                composite_ms.append(c_ms)
                row = {"t": t, "coverage": cov, "coverage_gt": cov_gt, "lost": bool(out.lost),
                       "coverage_uv": coverage_uv,
                       "landmark_slip_median": frame_slip,
                       "landmark_slip_uv_secondary_median": secondary_slip,
                       "update_ms": u_ms, "render_ms": r_ms, "composite_ms": c_ms,
                       "foreground_ms": frame_foreground_ms, "job_ms": frame_job_ms,
                       "events": out.events, "diagnostics": out.diagnostics}
                if mask_policy is not None:
                    row["segmentation"] = {**seg_record, "method_update_ms": method_update_ms}
                rows.write(row, max_array_size=MAX_DIAGNOSTIC_ARRAY_SIZE)
    finally:
        memory.stop()
        for v in (diag_video, pres_video):
            if v is not None:
                v.close()

    artifact_exporter = getattr(method, "export_run_artifacts", None)
    if callable(artifact_exporter):
        artifacts = artifact_exporter(run_dir)
        if artifacts:
            run["method_artifacts"] = artifacts
            write_json(run_dir / "run.json", run)

    failure_index = []
    for score, t, img in sorted(failures, reverse=True):
        name = f"t{t:06d}.png"
        save_png(failures_dir / name, img)
        failure_index.append({"t": t, "score": score, "file": name})
    write_json(failures_dir / "failures.json",
               {"score": "median_slip_tiles" if scorer is not None else f"median_{coord_kind}_err_tiles",
                "frames": failure_index})

    metrics = {
        "slip": None, "image_slip_px": None, "distortion": None,
        "coverage": coverage_summary(covs), "coverage_gt": None,
        "coverage_uv": coverage_summary(coverage_uvs) if has_secondary_uv else None,
        "jumps": jump_count(np.asarray(jump_series)) if jump_series else None,
        "pose": None,
        "lost_frac": float(np.mean(losts)) if losts else None,
        "preservation_changed_px": changed_px,
        "timing_ms": {"update_p50": _pct(update_ms, 50), "update_p95": _pct(update_ms, 95),
                      "foreground_p50": _pct(foreground_ms, 50),
                      "job_p50": _pct(job_ms_series, 50),
                      "render_p50": _pct(render_ms, 50), "composite_p50": _pct(composite_ms, 50)},
        "startup_ms": startup_ms,
        "geometry_stability": None, "symmetry_axis": None, "reappearance": None,
        "update_discontinuity": (update_discontinuity(jump_series, events_by_frame)
                                 if jump_series else None),
        "budget": compute_budget(foreground_ms, job_ms_series, clip.n_frames),
        "foldovers": (foldover_summary(foldover_counts, len(mesh0[1])) if foldover_counts
                      else None),
        "jitter": None, "jandf": None, "jandf_valid_region": None,
        "occlusion_error": occlusion_summary(occ_has, occ_err) if occ_err else None,
        "memory": memory.result(),
    }
    if jf_packed:
        def unpack(bits, shape):
            return np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)

        shown_jf = jandf([unpack(r[0], r[3]) for r in jf_packed],
                         [unpack(r[2], r[3]) for r in jf_packed])
        region_jf = jandf([unpack(r[1], r[3]) for r in jf_packed],
                          [unpack(r[2], r[3]) for r in jf_packed])
        metrics["jandf"] = {**shown_jf, "target": "shown mask (input mask or aux shown_mask)"}
        metrics["jandf_valid_region"] = region_jf
    if scorer is not None:
        r = slip_from_samples(scorer.samples, landmarks)
        metrics["slip"] = {"median": r.median, "p95": r.p95, "missing_frac": r.missing_frac,
                           "n_obs": r.n_obs}
        jitter = coordinate_jitter(
            scorer.samples,
            {t: np.isfinite(scorer.visible_points(t)).all(axis=1) for t in scorer.samples})
        unit = "tiles" if coord_kind == "uv" else "world units / tile_world (tiles)"
        metrics["jitter"] = {**jitter, "unit": unit} if jitter["n_landmarks"] else None
        metrics["reappearance"] = reappearance(
            landmarks, {(o["landmark_id"], o["t"]): o["err"] for o in r.per_obs})
        if scorer.image_slip is not None:
            metrics["image_slip_px"] = {"median": _pct(scorer.image_slip, 50),
                                        "p95": _pct(scorer.image_slip, 95)}
    if secondary_uv_scorer is not None:
        baseline_samples = secondary_uv_scorer.samples
        eligible = [i for i, lm in enumerate(landmarks.landmarks)
                    if lm.first_frame in baseline_samples
                    and np.isfinite(baseline_samples[lm.first_frame][i]).all()]
        secondary_landmarks = replace(
            landmarks, landmarks=[landmarks.landmarks[i] for i in eligible])
        secondary_samples = {t: samples[eligible] for t, samples in baseline_samples.items()}
        secondary = slip_from_samples(secondary_samples, secondary_landmarks)
        metrics["slip_uv_secondary"] = {
            "median": secondary.median, "p95": secondary.p95,
            "missing_frac": secondary.missing_frac, "n_obs": secondary.n_obs,
            "n_landmarks": len(eligible),
            "n_landmarks_excluded": len(landmarks.landmarks) - len(eligible),
            "region": "original frame-0 surface only; landmarks without a finite baseline excluded"}
        metrics["coverage_uv"] = coverage_summary(coverage_uvs)
        metrics["reappearance_uv_secondary"] = reappearance(
            secondary_landmarks, {(o["landmark_id"], o["t"]): o["err"]
                                  for o in secondary.per_obs})
    if dense is not None:
        if coord_kind == "uv":
            metrics["distortion"] = {**distortion_summary(distortion_frames), "n_excluded": n_excluded}
        metrics["coverage_gt"] = coverage_summary([c for c in cov_gts if c is not None])
        if any(T is not None for T in T_est):
            e = pose_errors(T_est, T_gt, s, dense.diameter)
            metrics["pose"] = {"rot_deg_median": _pct(e["rot_deg"][1:], 50),
                               "rot_deg_p95": _pct(e["rot_deg"][1:], 95),
                               "trans_frac_median": _pct(e["trans_frac"][1:], 50),
                               "s": s, "s_source": s_source}
            axis = clip.meta.get("symmetry_axis_obj")
            if axis is not None:
                a = pose_errors_axis(T_est, T_gt, axis)
                twist, swing = _summary(a["twist_deg"]), _summary(a["swing_deg"])
                metrics["symmetry_axis"] = {
                    "twist_deg_median": twist["median"], "twist_deg_p95": twist["p95"],
                    "swing_deg_median": swing["median"], "swing_deg_p95": swing["p95"],
                    "axis_obj": [float(v) for v in axis],
                    "axis_c0": axis_in_c0(axis, T_gt[0]).tolist()}
    if stability_positions:
        if dense is not None:
            diameter, source = dense.diameter / s, "dense_gt.diameter / pose.s"
        else:
            diameter, source = obj_diagonal0, "frame-0 valid obj_xyz bounding-box diagonal"
        if diameter is not None and np.isfinite(diameter) and diameter > 0:
            metrics["geometry_stability"] = {
                **geometry_stability(stability_positions, diameter),
                "n_frames": len(stability_positions), "diameter": diameter,
                "diameter_source": source}
    if cfg.hidden_side:
        metrics["hidden_side"] = None
        if hidden_scorer is not None:
            metrics["hidden_side"] = hidden_scorer.summary()
            hidden_scorer.save(run_dir / HIDDEN_SIDE_NPZ)
    write_json(run_dir / "metrics.json", metrics)

    if mask_policy is not None:
        run["mask_policy"] = {**mask_policy.run_params(), "summary": mask_policy.summary()}
    run.update(status="complete", device=device_seen or run["device"],
               video_codec={"grid": diag_video.codec, "material": pres_video.codec}
               if diag_video is not None else None)
    write_json(run_dir / "run.json", run)
    return run_dir
