"""``pnp``: estimate the shape once, then track its pose with PnP (spec 8.3).

The object frame is the initialization camera frame (``O = C_0``), so the pose is
``T_cam_obj = T_{C_t <- C_0}`` and starts at the identity.

``initialize``:

- Depth: ``init.depth`` (the RAW model ``DepthResult``, ruling R13) rescaled to
  ``init.K`` with ``rescale_depth_to_focal``; a model with no focal length
  (DA-V2 metric) is used unrescaled, and the init info says so. Or the controls
  ``controls["gt_depth"]`` (an H x W Z map in ``C_0``; ``controls["gt_depth_kind"]``
  says "rendered" or "sensor", e.g. YCB-V's Kinect depth, and the init info repeats it) or
  ``controls["gt_mesh"]`` (a ``Mesh`` in ``C_0``).
- Model: ``mesh_from_depth`` (or the control mesh), with persistent frame-0 UV.
- Features: ``LKTracker.detect`` in the eroded mask, aiming for ``n_features =
  (min, max)``. If the tracker's spacing gives fewer than ``min``, the spacing is
  halved (down to 2 px) until it does (ruling R22); ``spacing_used`` and
  ``n_features`` are logged. Each feature's
  3D point is the depth bilinearly sampled at the feature, unprojected through
  ``K``; a feature any of whose 4 depth taps is non-finite or <= 0 gets no 3D
  point and is dropped (Review Focus 2). For ``gt_mesh`` the depth map is the
  mesh's frame-0 render.
- ``holdout`` of the features (rounded) are held out with a seeded RNG. They are
  tracked but never passed to PnP; their reprojection error is a diagnostic.
- The model's frame-0 render (restricted to the frame-0 mask) is kept for the
  frame-0 visibility rule.

``update`` (the first call is frame 0, at the identity pose, without tracking):

1. LK-track all live features from the previous frame.
2. ``solvePnPRansac`` (SQPnP, 3 px, ``useExtrinsicGuess=True`` with the previous
   good pose, as the brief mandates) on the non-held-out features. Note: SQPnP
   (and the EPnP minimal solver RANSAC uses) ignores the extrinsic guess (verified
   on OpenCV 5.1.0), so there is no temporal prior: each frame's pose is solved
   from scratch and only ``solvePnPRefineLM`` starts from the RANSAC pose; fewer than 4 of them is lost without calling OpenCV,
   and an OpenCV error is lost too.
3. ``solvePnPRefineLM`` on the RANSAC inliers.
4. Lost if inliers < 15, inlier ratio < 0.3 or the median inlier reprojection
   error > 4 px (also applied on frame 0). A lost frame returns an all-invalid
   output; the last good pose stays as the next guess and the LK survivors are
   kept. On a good frame, RANSAC outliers are dropped. A good non-initial frame's
   pose then passes through the ``_refine`` hook (identity here; ``pnp_photometric``
   overrides it).
5. On a good frame with live tracks < 50% of the initial count, features are
   re-detected in the current mask; their 3D points are ray-cast from the model
   at the current pose (finite, positive-depth hits only, all 4 bilinear taps).
6. Output: render the model at the pose. A pixel is valid where it is a hit with
   a finite normal (degenerate faces give NaN normals; counted as
   ``n_nan_normals``) in the current mask. Projection also applies the 1% depth
   test against the frame-0 render and projects valid points into frame 0 for UV.
   Triplanar mode outputs object points and normals with frame-0 tile placement.

Permanent loss (ruling R23, an Experiment 3 finding): when every track dies (e.g.
an empty mask), nothing re-detects them, since re-detection is accepted only on
good frames (spec step 5; re-detecting at a stale pose would be self-confirming),
so the clip stays lost.

Diagnostics per frame: ``n_tracks`` (live tracks after LK), ``n_inliers``,
``inlier_ratio``, ``reproj_median_px``, ``heldout_reproj_median_px`` (NaN on lost
frames), ``n_nan_normals``, ``n_redetected`` (plus ``redetect_spacing_used`` when it ran),
``timings_ms{track, pnp, refine, render}``; frame 0 also carries ``init``
(``init_info``: depth note, ``spacing_used``, ``n_features``, ...).

Known failure (Experiment 3 finding): on low-texture surfaces whose image does
not change as they move (a shaded cylinder turning about its axis), the tracks
stay put and PnP returns a confident, wrong, near-identity pose with many
inliers; the lost criteria cannot catch it.
"""
from __future__ import annotations

import copy
import time
from typing import Literal

import cv2
import numpy as np

from ..camera import make_pose, project, transform, unproject
from ..depth import MODEL_IDS, rescale_depth_to_focal
from ..features import LKTracker
from ..groundtruth.mesh_projection import REL_TOL, depth_test
from ..mesh import Mesh, attach_uv_ref, mesh_from_depth
from ..gl import make_renderer
from ..render import Open3DRaycastRenderer, RenderOutput
from ..texture import triplanar_placement
from .base import InitData, WrapOutput

DepthSource = Literal["depthpro", "depthpro2_s", "depthpro2_b", "dav2_metric", "gt_depth",
                      "gt_mesh"]
DEPTH_SOURCES = ("depthpro", "depthpro2_s", "depthpro2_b", "dav2_metric", "gt_depth", "gt_mesh")
# model ids init.depth may carry for each model depth source (resolve_depth_model)
EXPECTED_MODEL_IDS = {
    "depthpro": (MODEL_IDS["depthpro"],),
    "depthpro2_s": (MODEL_IDS["depthpro2_s"],),
    "depthpro2_b": (MODEL_IDS["depthpro2_b"],),
    "dav2_metric": (MODEL_IDS["dav2_metric_indoor_small"], MODEL_IDS["dav2_metric_outdoor_small"]),
}
RANSAC_PX = 3.0
MIN_INLIERS = 15
MIN_INLIER_RATIO = 0.3
MAX_REPROJ_PX = 4.0
MIN_SPACING_PX = 2


def _bilinear(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Sample (H,W,C) ``img`` at (N,2) x,y points; NaN unless all 4 taps are finite."""
    H, W = img.shape[:2]
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.isfinite(pts).all(1) & (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    xs, ys = np.where(inside, x, 0.0), np.where(inside, y, 0.0)
    x0 = np.minimum(np.floor(xs).astype(int), max(W - 2, 0))
    y0 = np.minimum(np.floor(ys).astype(int), max(H - 2, 0))
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    taps = np.stack([img[y0, x0], img[y0, x1], img[y1, x0], img[y1, x1]])   # (4,N,C)
    ok = inside & np.isfinite(taps).all(axis=(0, 2))
    taps = np.where(ok[None, :, None], taps, 0.0)
    fx, fy = (xs - x0)[:, None], (ys - y0)[:, None]
    out = ((1 - fx) * (1 - fy) * taps[0] + fx * (1 - fy) * taps[1]
           + (1 - fx) * fy * taps[2] + fx * fy * taps[3])
    out[~ok] = np.nan
    return out


def _positive(depth: np.ndarray) -> np.ndarray:
    """Depth with every non-finite or non-positive value set to NaN."""
    d = np.asarray(depth, np.float64)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(d) & (d > 0), d, np.nan)


def _median(x: np.ndarray) -> float:
    return float(np.median(x)) if len(x) else float("nan")


def reference_depth(init: InitData, source: DepthSource) -> tuple[np.ndarray, dict]:
    """Prepare a depth map at the run's focal length and describe its provenance.

    Model sources read ``init.depth`` (RAW, R13) and rescale it to ``init.K``;
    ``gt_depth`` reads ``controls["gt_depth"]``. Shared by ``pnp`` and ``icp``.
    """
    K = init.K
    if K is None:
        raise ValueError("PnPMethod needs K")
    info: dict = {"depth_source": source}
    if source == "gt_depth":
        if "gt_depth" not in init.controls:
            raise ValueError("depth_source 'gt_depth' needs controls['gt_depth'] (H x W Z in C_0)")
        depth = np.asarray(init.controls["gt_depth"], np.float64)
        kind = init.controls.get("gt_depth_kind")
        info["depth_note"] = ("control: Kinect sensor depth in C_0 (dataset 'gt_depth', not rendered)"
                              if kind == "sensor" else
                              f"control: {kind + ' ' if kind else ''}ground-truth depth in C_0")
        info["depth_kind"] = kind
    else:
        res = init.depth
        if res is None:
            raise ValueError(f"depth_source {source!r} needs init.depth (set RunConfig.depth_source)")
        if res.kind != "metric_Z":
            raise ValueError(f"init.depth is {res.kind!r}; PnP needs metric_Z depth")
        expected = EXPECTED_MODEL_IDS[source]
        if res.model_id not in expected:
            raise ValueError(f"depth_source {source!r} expects init.depth from "
                             f"{expected}, got {res.model_id!r} (check RunConfig.depth_source)")
        info["depth_model_id"] = res.model_id
        depth = np.asarray(res.depth, np.float64)
        if res.focal_px is None:
            info["depth_note"] = (f"not rescaled: {res.model_id} gives no focal length; "
                                  "depth used as predicted")
        else:
            depth = rescale_depth_to_focal(depth, float(res.focal_px), float(K.fx))
            info["depth_note"] = (f"rescaled ×f_run/f_model = {K.fx:g}/{res.focal_px:g} "
                                  f"(K source {K.source})")
    if depth.shape != np.shape(init.mask):
        raise ValueError(f"depth {depth.shape} does not match the mask {np.shape(init.mask)}")
    return _positive(depth), info


def fixed_render_output(r: RenderOutput, mask: np.ndarray, K, placement, depth0: np.ndarray,
                        mapping: Literal["projection", "triplanar"]) -> tuple[WrapOutput, int]:
    """Output of a fixed (never moving) model render, shared by ``pnp`` and ``icp``.

    A pixel is valid where the render hits a face with a finite normal inside ``mask``
    (degenerate faces give NaN normals; their count is returned). ``projection`` also
    applies the frame-0 visibility rule, the 1% depth test of each point against
    ``depth0`` (the model's frame-0 render in the frame-0 mask), and projects valid
    points into frame 0 for uv (ruling Q6). Returns ``(out, n_nan_normals)``; ``out``
    carries uv, valid, obj_xyz and normals_obj only (pose, diagnostics and object
    placement are the caller's).
    """
    nan_normal = r.hit & mask & ~np.isfinite(r.normal_obj).all(-1)   # degenerate faces
    valid = r.hit & mask & ~nan_normal
    uv = np.full((*mask.shape, 2), np.nan, np.float32)
    if mapping == "projection":
        _, _, vis0 = depth_test(K, r.obj_xyz[valid], depth0, REL_TOL)
        valid[valid] = vis0
        uv[valid] = placement.uv_from_points(K, r.obj_xyz[valid]).astype(np.float32)
    obj_xyz = np.where(valid[..., None], r.obj_xyz, np.nan)
    normals = np.where(valid[..., None], r.normal_obj, np.nan)
    out = WrapOutput(uv=uv, valid=valid, obj_xyz=obj_xyz, normals_obj=normals)
    return out, int(nan_normal.sum())


def build_fixed_surface(init: InitData, *, depth: np.ndarray | None = None) -> Mesh:
    """Build the C_0 mesh from raw Depth Pro or an already prepared metric Z map."""
    if init.K is None:
        raise ValueError("PnPMethod needs K")
    if depth is None:
        depth, _ = reference_depth(init, "depthpro")
    mesh = mesh_from_depth(depth, np.asarray(init.mask, bool), init.K)
    return attach_uv_ref(mesh, init.placement, init.K)


class PnPMethod:
    name = "pnp"
    needs_K = True
    device = "cpu"

    def __init__(self, depth_source: DepthSource = "depthpro", n_features=(100, 300),
                 holdout: float = 0.2, seed: int = 0, tracker: LKTracker | None = None,
                 renderer: Open3DRaycastRenderer | None = None, redetect_frac: float = 0.5,
                 mapping: Literal["projection", "triplanar"] = "projection"):
        if depth_source not in DEPTH_SOURCES:
            raise ValueError(f"depth_source {depth_source!r} not in {DEPTH_SOURCES}")
        if mapping not in ("projection", "triplanar"):
            raise ValueError(f"unknown PnP mapping {mapping!r}")
        self.mapping = mapping
        if mapping == "triplanar":
            self.name = f"{self.name}_tri"
        self.depth_source = depth_source
        self.n_features = (int(n_features[0]), int(n_features[1]))
        self.holdout = holdout
        self.seed = seed
        self.tracker = tracker or LKTracker(max_corners=self.n_features[1])
        self.renderer = renderer or make_renderer()
        self.redetect_frac = redetect_frac

    # --- initialization -----------------------------------------------------------

    def _model(self, init: InitData) -> tuple[Mesh, np.ndarray | None, dict]:
        """(model mesh in C_0, frame-0 depth map or None for gt_mesh, info)."""
        if self.depth_source == "gt_mesh":
            if "gt_mesh" not in init.controls:
                raise ValueError("depth_source 'gt_mesh' needs controls['gt_mesh'] (a Mesh in C_0)")
            info = {"depth_source": self.depth_source, "depth_note": "control: ground-truth mesh in C_0"}
            return init.controls["gt_mesh"], None, info
        depth, info = reference_depth(init, self.depth_source)
        return build_fixed_surface(init, depth=depth), depth, info

    def _detect(self, gray: np.ndarray, mask: np.ndarray, existing: np.ndarray | None
                ) -> tuple[np.ndarray, int]:
        """Up to n_max - len(existing) new corners; spacing halved until n_min total."""
        n_min, n_max = self.n_features
        n_have = 0 if existing is None else len(existing)
        room = n_max - n_have
        if room <= 0:
            return np.zeros((0, 2), np.float32), self.tracker.min_distance
        tr = copy.copy(self.tracker)
        tr.max_corners = n_max
        while True:
            pts = tr.detect(gray, mask, existing=existing)[:room]
            if n_have + len(pts) >= n_min or tr.min_distance <= MIN_SPACING_PX:
                return pts, tr.min_distance
            tr.min_distance = max(tr.min_distance // 2, MIN_SPACING_PX)

    def _add_features(self, pts: np.ndarray, P: np.ndarray) -> None:
        n = len(pts)
        held = np.zeros(n, bool)
        held[self._rng.permutation(n)[:int(round(self.holdout * n))]] = True
        self.pts = np.concatenate([self.pts, pts.astype(np.float32)])
        self.points3d = np.concatenate([self.points3d, P.astype(np.float64)])
        self.ids = np.concatenate([self.ids, np.arange(self._next_id, self._next_id + n)])
        self.heldout = np.concatenate([self.heldout, held])
        self._next_id += n

    def _keep(self, keep: np.ndarray) -> None:
        self.pts, self.points3d = self.pts[keep], self.points3d[keep]
        self.ids, self.heldout = self.ids[keep], self.heldout[keep]

    def initialize(self, init: InitData) -> None:
        if init.K is None:
            raise ValueError("PnPMethod needs K")
        self._K, self._Kmat = init.K, init.K.matrix()
        self._placement = init.placement
        mask0 = np.asarray(init.mask, bool)
        mesh, depth, info = self._model(init)
        self._mesh = attach_uv_ref(mesh, self._placement, self._K)
        if self.mapping == "triplanar":
            origin, tile = triplanar_placement(self._mesh.vertices, self._placement.repeats)
            self._tile_placement_valid = np.isfinite(origin).all() and np.isfinite(tile) and tile > 0
            if not self._tile_placement_valid:
                # Keep object-mode metadata valid on lost frames without a usable reference.
                origin, tile = np.zeros(3), 1.0
                info = {**info, "triplanar_placement_fallback": True}
            self._tile_origin, self._tile_world = origin, tile
        r0 = self.renderer.render(self._mesh, np.eye(4), self._K)
        # frame-0 visibility rule: depth test against the model's own frame-0 render
        self._depth0 = np.where(r0.hit & mask0, r0.depth, np.nan)
        if depth is None:
            depth = _positive(r0.depth)

        self._rng = np.random.default_rng(self.seed)
        self._next_id = 0
        self.pts = np.zeros((0, 2), np.float32)
        self.points3d = np.zeros((0, 3))
        self.ids = np.zeros(0, np.int64)
        self.heldout = np.zeros(0, bool)
        self.inlier_ids = np.zeros(0, np.int64)

        self._prev_gray = cv2.cvtColor(init.frame, cv2.COLOR_RGB2GRAY)
        pts, spacing = self._detect(self._prev_gray, mask0, None)
        Z = _bilinear(depth[..., None], pts)[:, 0]
        ok = np.isfinite(Z)
        self._add_features(pts[ok], unproject(self._K, pts[ok], Z[ok]))
        self._n_init = max(len(self.ids), 1)
        self.pose = np.eye(4)
        self._first = True
        self.init_info = {
            **info, "mesh_vertices": len(self._mesh.vertices), "mesh_faces": len(self._mesh.faces),
            "n_features_detected": len(pts), "n_features_no_depth": int((~ok).sum()),
            "n_features": len(self.ids), "n_heldout": int(self.heldout.sum()),
            "spacing_used": spacing,
            "n_features_below_min": len(self.ids) < self.n_features[0],
        }

    # --- per frame ----------------------------------------------------------------

    def _reproj(self, T: np.ndarray, P: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Pixel reprojection errors of 3D points P under T (inf for points behind)."""
        Pc = transform(T, P)
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.linalg.norm(project(self._K, Pc) - pts, axis=1)
        return np.where((Pc[:, 2] > 0) & np.isfinite(err), err, np.inf)

    def _solve(self, obj: np.ndarray, img: np.ndarray, timings: dict):
        """(T, inlier indices) or (None, empty) if OpenCV fails. Needs len(obj) >= 4."""
        rvec, _ = cv2.Rodrigues(self.pose[:3, :3])
        tvec = self.pose[:3, 3].reshape(3, 1).copy()
        t = time.perf_counter()
        try:
            ok, rvec, tvec, inl = cv2.solvePnPRansac(
                obj, img, self._Kmat, None, rvec=rvec, tvec=tvec, useExtrinsicGuess=True,
                reprojectionError=RANSAC_PX, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            ok, inl = False, None
        timings["pnp"] = (time.perf_counter() - t) * 1e3
        if not ok or inl is None:
            return None, np.zeros(0, int)
        inl = inl.ravel().astype(int)
        if len(inl) >= 4:
            t = time.perf_counter()
            try:
                rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], self._Kmat, None, rvec, tvec)
            except cv2.error:
                return None, np.zeros(0, int)
            finally:
                timings["refine"] = (time.perf_counter() - t) * 1e3
        rvec, tvec = np.asarray(rvec, float).ravel(), np.asarray(tvec, float).ravel()
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
            return None, np.zeros(0, int)
        return make_pose(cv2.Rodrigues(rvec)[0], tvec), inl

    def _refine(self, T: np.ndarray, gray: np.ndarray, diag: dict) -> np.ndarray:
        """Hook for variants: refine a good non-initial frame's pose (identity here)."""
        return T

    def _with_object_placement(self, out: WrapOutput) -> WrapOutput:
        if self.mapping == "triplanar":
            out.coord_kind = "obj"
            out.tile_world = self._tile_world
            out.tile_origin = self._tile_origin.copy()
        return out

    def _on_lost(self, frame: np.ndarray, mask: np.ndarray, timestamp: float,
                 diagnostics: dict) -> WrapOutput:
        """Hook for variants to attempt recovery before emitting a lost frame."""
        shape = frame.shape[:2]
        out = WrapOutput.invalid(*shape, diagnostics=diagnostics, lost=True)
        if self.mapping == "triplanar":
            out.obj_xyz = np.full((*shape, 3), np.nan)
            out.normals_obj = np.full_like(out.obj_xyz, np.nan)
        return self._with_object_placement(out)

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        mask = np.asarray(mask, bool)
        timings = {"track": 0.0, "pnp": 0.0, "refine": 0.0, "render": 0.0}
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        prev_gray, self._prev_gray = self._prev_gray, gray
        first, self._first = self._first, False

        if not first:
            t = time.perf_counter()
            new, ok = self.tracker.track(prev_gray, gray, self.pts, mask)
            self.pts = new
            self._keep(ok)
            timings["track"] = (time.perf_counter() - t) * 1e3
        train = ~self.heldout
        obj = self.points3d[train]
        img = self.pts[train].astype(np.float64)
        diag = {"n_tracks": len(self.ids), "n_inliers": 0, "inlier_ratio": 0.0,
                "reproj_median_px": float("nan"), "heldout_reproj_median_px": float("nan"),
                "n_nan_normals": 0, "n_redetected": 0, "timings_ms": timings}
        if first:
            diag["init"] = self.init_info
        if self.mapping == "triplanar" and not self._tile_placement_valid:
            diag["triplanar_placement_fallback"] = True
            T, inl = None, np.zeros(0, int)
        elif first:
            T, inl = np.eye(4), np.arange(len(obj))        # frame 0: the identity, no PnP
        elif len(obj) < 4:
            T, inl = None, np.zeros(0, int)                # never hand OpenCV < 4 points
        else:
            T, inl = self._solve(obj, img, timings)
        self.inlier_ids = self.ids[train][inl] if T is not None else np.zeros(0, np.int64)

        lost = T is None
        if not lost:
            err = self._reproj(T, obj[inl], img[inl])
            diag.update(n_inliers=len(inl), inlier_ratio=len(inl) / max(len(obj), 1),
                        reproj_median_px=_median(err))
            lost = (len(inl) < MIN_INLIERS or diag["inlier_ratio"] < MIN_INLIER_RATIO
                    or not diag["reproj_median_px"] <= MAX_REPROJ_PX)
        if lost:
            self.inlier_ids = np.zeros(0, np.int64)
            return self._on_lost(frame, mask, timestamp, diag)

        if not first:
            T = self._refine(T, gray, diag)
        self.pose = T
        keep = self.heldout.copy()
        keep[np.flatnonzero(train)[inl]] = True              # drop RANSAC outliers
        self._keep(keep)
        held = self.heldout
        diag["heldout_reproj_median_px"] = _median(
            self._reproj(T, self.points3d[held], self.pts[held].astype(np.float64)))

        t = time.perf_counter()
        r = self.renderer.render(self._mesh, T, self._K)
        timings["render"] = (time.perf_counter() - t) * 1e3

        if len(self.ids) < self.redetect_frac * self._n_init:
            t = time.perf_counter()
            fresh, spacing = self._detect(gray, self._redetect_mask(mask, r), self.pts)
            P = _bilinear(r.obj_xyz, fresh)
            Z = _bilinear(_positive(r.depth)[..., None], fresh)[:, 0]
            ok = np.isfinite(P).all(1) & np.isfinite(Z)
            self._add_features(fresh[ok], P[ok])
            diag["n_redetected"] = int(ok.sum())
            diag["redetect_spacing_used"] = spacing
            timings["track"] += (time.perf_counter() - t) * 1e3

        return self._render_output(r, mask, T, diag)

    def _redetect_mask(self, mask: np.ndarray, r: RenderOutput) -> np.ndarray:
        """Hook for variants: the region step 5 re-detects features in (the mask here)."""
        return mask

    def _render_output(self, r: RenderOutput, mask: np.ndarray, T: np.ndarray,
                       diag: dict) -> WrapOutput:
        out, diag["n_nan_normals"] = fixed_render_output(r, mask, self._K, self._placement,
                                                         self._depth0, self.mapping)
        out.pose = T.copy()
        out.diagnostics = diag
        return self._with_object_placement(out)
