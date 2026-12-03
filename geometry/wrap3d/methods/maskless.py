"""``pnp_maskless``: rendered-model masks instead of per-frame segmentation (spec 8.8).

``PnPMasklessMethod`` extends ``PnPMethod`` (same fixed surface, LK tracks and
``solvePnPRansac``; ``mapping`` "projection" or "triplanar", the latter named
``pnp_maskless_tri``). ``supports_maskless = True``: frame 0 needs a mask, any later
frame may be ``mask=None``.

``update(frame, mask=None)`` (maskless):

1. Predict the pose with constant velocity, ``T_pred = T_{t-1} (T_{t-2}^-1 T_{t-1})``,
   from the last two good poses of consecutive frames; otherwise (frame 1, after a
   lost frame or a re-initialization) the last good pose. Render the model there;
   its silhouette dilated by 5 px (``GATE_DILATE_PX``, a disc) is the gate that LK
   tracking and re-detection use in place of the mask.
2. Solve the pose as ``pnp``.
3. Render the silhouette (``hit``) at the new pose.
4. Occlusion check. For a silhouette pixel whose object point is visible at frame 0
   (the 1% depth test against the frame-0 render, ``pnp``'s visibility rule; frame 0
   is the identity pose, ``O = C_0``, so its frame-0 projection is ``project(K, X)``,
   the projection ``uv_ref`` is built from), the predicted gray is the frame-0 gray
   bilinearly sampled there times the gain field (below). Pixels with no frame-0
   reference cannot be checked and are never marked. Misregistration tolerance
   (ruling Q33): the prediction image's 3x3 minimum and maximum (grey erosion and
   dilation over the pixels that have a reference) bound each pixel's expected gray,
   and its difference is the distance of the current gray from ``[min, max]`` (0
   inside). A pixel is occluded when that difference > ``tau_occ`` (gray levels,
   0-255). Without the tolerance, sub-pixel pose error and resampling on a turning
   textured surface exceed any useful ``tau_occ`` (F1 finding: at tau_occ = 6, the
   shown region of plane_turntable fell to ~55% of the mask).
   The map is then cleaned with a 5 px-radius disc (``CLEANUP_PX``), closed first and
   then opened (``CLEANUP_ORDER``), and limited to the silhouette. DELIBERATE
   DEVIATION (ruling Q34) from spec 8.8's wording "open and close": a uniform occluder
   over a textured object matches the texture at many pixels, so the raw map is
   speckled and an opening first erases it. Measured on the dev clip (before Q33):
   open-then-close left the card shown for ~126 consecutive frames at every tau_occ in
   5-10; close-then-open, 5-28.
   Gain field (ruling Q35, replacing Q29's global gain): a per-surface-point gain
   stored on the frame-0 image grid, sampled (bilinearly, like the frame-0 gray) at
   each pixel's frame-0 projection; initially 1. After each non-lost frame t >= 1, the
   pixels valid at t (silhouette, not occluded, not persisted-occluded, inside the mask
   when one was given) with frame-0 gray >= ``MIN_REF_GRAY`` write gray_t / frame-0
   gray to their nearest frame-0 cell (averaged per cell); that update is smoothed by
   normalised convolution (Gaussian sigma ``GAIN_SIGMA_PX`` = 5 px: blur(r w) /
   blur(w)), written to the observed cells only, and clipped to ``GAIN_CLIP``
   [0.2, 5]. Cells never observed keep their value; occluded pixels never write, so an
   occluder is not absorbed. Frame t uses the field from t-1. Lost frames and
   ``reinitialize`` keep the field.
5. ``valid = silhouette ∧ ¬occluded ∧ ¬persisted_occluded`` (plus ``pnp``'s finite
   normal rule, and in projection mode its frame-0 visibility rule).
   ``aux["shown_mask"] = valid`` (ruling Q32): the shown frame's mask for J&F.

Re-detection (``pnp`` step 5) uses the gate minus the occluded and persisted
occluded pixels, so features are never seeded on an occluder.

With a mask, ``update`` returns exactly ``pnp``'s output (valid, uv, pose), plus
``silhouette``, and records ``silhouette_iou_last = iou(mask, silhouette)``. The
occlusion map is still computed (for the diagnostics and the gain field), never applied.
A given mask also clears persisted occlusion (it is the "next mask").

Late masks (``integrate_late_mask(k, mask_k)``, spec 8.8): the IoU with the stored
``silhouette_k`` is recorded; object points of ``silhouette_k`` outside ``mask_k``
(from the stored ``obj_xyz_k``) become the persisted occluded set (replacing any
earlier one), and current silhouette pixels whose object point lies within one voxel
(1% of the frame-0 model's bounding-box diagonal, ruling Q32) of one stay invalid
until the next mask (given or late) arrives; live tracks whose frame-k position
(from a ``history``-frame per-track history, default 30) lies outside ``mask_k`` are
dropped; IoU < 0.5 sets ``needs_reinit``. A frame k older than the history is
skipped and logged (event ``late_mask_too_old:k``). Already returned outputs are
never modified; the next update's events carry ``late_mask:k``.
A lost frame stores an empty silhouette, so a mask for it has IoU 0.

Frame keys ``k`` are source frame indices (``InitData.frame_index`` of the update's
timestamp); without that lookup they count updates from 0.

``reinitialize(frame, mask, timestamp)`` (ruling Q30, for F2): keeps the model mesh,
placement, ``uv_ref`` and tile placement; re-seeds the tracks inside ``mask`` at the
current pose, with 3D from the model render at that pose; clears persisted occlusion
and the velocity predictor; ``generation += 1``; clears ``needs_reinit``. The next
update tracks from ``frame`` and its events include ``"reinit"``.

Lost frames (``pnp``'s rules) are all invalid with ``silhouette = None`` in both
modes; maskless lost frames show an empty mask.

Diagnostics on top of ``pnp``'s: ``maskless``, ``edge_chamfer_px`` (mean distance
from the silhouette's boundary pixels to Canny edges of the frame, via a distance
transform; NaN when lost or with no edges), ``occluded_frac`` ((occluded ∪ persisted)
∩ silhouette over silhouette pixels; NaN when lost), ``persisted_occluded_px``,
``gain_field_median`` / ``gain_field_p5`` / ``gain_field_p95`` (the applied field over the
silhouette pixels with a frame-0 reference), ``silhouette_iou_last`` (NaN until a mask is compared),
``needs_reinit``, ``generation``, ``timings_ms["predict"]`` and
``timings_ms["occlusion"]``.

Thresholds: ``tau_occ`` and ``tau_edge`` (the edge chamfer trigger threshold, used by
F2's trigger, not by ``update``) default to the frozen
``data/cache/exp8_thresholds.json``; construction raises if it is missing and a
threshold was not given. ``tune_thresholds`` produces it (rulings Q31, Q33) from two
development clips: the static ``asymmetric_occlude_return_long_seed0`` and the turning
``asymmetric_turntable_seed0``. ``aux["occluded"]`` holds each non-lost frame's
occluded map (appearance and persisted, within the silhouette).
"""
from __future__ import annotations

import datetime
import json
import math
import time
from collections import OrderedDict, deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..camera import project
from ..groundtruth.mesh_projection import REL_TOL, depth_test
from ..render import RenderOutput
from .base import InitData, WrapOutput
from .pnp import PnPMethod, _bilinear, _positive, fixed_render_output

THRESHOLDS_PATH = Path(__file__).resolve().parents[2] / "data" / "cache" / "exp8_thresholds.json"
GATE_DILATE_PX = 5
CLEANUP_PX = 5
CLEANUP_ORDER = (cv2.MORPH_CLOSE, cv2.MORPH_OPEN)   # deliberate deviation from "open and close" (Q34)
REINIT_IOU = 0.5
HISTORY = 30
VOXEL_FRAC = 0.01
MIN_REF_GRAY = 5.0
GAIN_SIGMA_PX = 5.0          # Q35: normalised-convolution sigma on the frame-0 grid
GAIN_CLIP = (0.2, 5.0)       # Q35: gain field range
BIG = 1e6   # fill for pixels without a reference in the 3x3 min/max
CANNY_THRESHOLDS = (50, 150)
DEV_CLIP = "asymmetric_occlude_return_long_seed0"          # static object, card occluder
MOVING_DEV_CLIP = "asymmetric_turntable_seed0"             # turning object, no occluder
TAU_OCC_GRID = (4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0,
                80.0, 100.0)
MAX_FALSE_MOVING = 0.05   # Q33 constraints on the mean false-occluded fraction
MAX_FALSE_STATIC = 0.01
EDGE_IOU_MIN = 0.8
EDGE_PERCENTILE = 95


def _disc(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two boolean masks; NaN when both are empty."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else float("nan")


def edge_chamfer_px(silhouette: np.ndarray, gray: np.ndarray) -> float:
    """Mean distance (px) from the silhouette's boundary pixels to Canny edges of ``gray``."""
    sil = np.asarray(silhouette, bool)
    boundary = sil & ~cv2.erode(sil.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    edges = cv2.Canny(gray, *CANNY_THRESHOLDS) > 0
    if not boundary.any() or not edges.any():
        return float("nan")
    dist = cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 5)
    return float(dist[boundary].mean())


def load_thresholds(path: Path | None = None) -> dict:
    """The frozen ``{"tau_occ", "tau_edge", ...}`` record; raises if it was never tuned."""
    path = Path(path) if path is not None else THRESHOLDS_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: pnp_maskless thresholds were never frozen. Run "
            "`python scripts/tune_exp8.py` (tune_thresholds on "
            f"{DEV_CLIP} and {MOVING_DEV_CLIP}) or pass tau_occ and tau_edge explicitly.")
    rec = json.loads(path.read_text())
    for key in ("tau_occ", "tau_edge"):
        if not isinstance(rec.get(key), (int, float)):
            raise ValueError(f"{path}: {key!r} missing or not a number")
    return rec


class PnPMasklessMethod(PnPMethod):
    name = "pnp_maskless"
    supports_maskless = True

    def __init__(self, tau_occ: float | None = None, tau_edge: float | None = None, *,
                 history: int = HISTORY, **pnp_kwargs):
        source = "explicit"
        if tau_occ is None or tau_edge is None:
            frozen = load_thresholds()
            source = str(THRESHOLDS_PATH)
            tau_occ = frozen["tau_occ"] if tau_occ is None else tau_occ
            tau_edge = frozen["tau_edge"] if tau_edge is None else tau_edge
        super().__init__(**pnp_kwargs)
        self.tau_occ, self.tau_edge = float(tau_occ), float(tau_edge)
        if history < 1:
            raise ValueError("history must be >= 1 frame")
        self.history = int(history)
        self.generation = 0
        self.needs_reinit = False
        self.run_params = {"tau_occ": self.tau_occ, "tau_edge": self.tau_edge,
                           "thresholds_source": source, "history": self.history,
                           "gate_dilate_px": GATE_DILATE_PX, "cleanup_px": CLEANUP_PX}

    # --- initialization -----------------------------------------------------------

    def initialize(self, init: InitData) -> None:
        super().initialize(init)
        self._init_data = init
        self._gray0 = self._prev_gray.astype(np.float32)
        v = np.asarray(self._mesh.vertices, float)
        v = v[np.isfinite(v).all(1)]
        diag = float(np.linalg.norm(v.max(0) - v.min(0))) if len(v) else 0.0
        self._voxel = VOXEL_FRAC * diag
        self._gain_field = np.ones(self._gray0.shape, np.float32)   # Q35, frame-0 grid
        self._pose_hist: deque = deque(maxlen=2)
        self._stored: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._track_history: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._clear_persisted()
        self._pending_events: list[str] = []
        self._silhouette_iou_last = float("nan")
        self._n_updates = 0
        self.generation = 0
        self.needs_reinit = False
        self._fs: dict = {}

    def _clear_persisted(self) -> None:
        self._occluded_points = np.zeros((0, 3), np.float32)
        self._occ_tree = None

    def _frame_key(self, timestamp: float) -> int:
        if self._init_data._frame_indices is None:
            return self._n_updates
        return self._init_data.frame_index(timestamp)

    # --- per frame ----------------------------------------------------------------

    def _predict(self) -> np.ndarray:
        if len(self._pose_hist) == 2:
            T0, T1 = self._pose_hist
            return T1 @ (np.linalg.inv(T0) @ T1)
        return self.pose

    def update(self, frame: np.ndarray, mask: np.ndarray | None, timestamp: float) -> WrapOutput:
        maskless = mask is None
        if maskless and self._first:
            raise ValueError(f"{self.name}: the first update (frame 0) needs a mask")
        k = self._frame_key(timestamp)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        self._fs = {"gray": gray, "maskless": maskless, "occ": None, "fit": None}
        t = time.perf_counter()
        if maskless:
            hit = self.renderer.render(self._mesh, self._predict(), self._K).hit
            effective = cv2.dilate(hit.astype(np.uint8), _disc(GATE_DILATE_PX)).astype(bool)
        else:
            effective = np.asarray(mask, bool)
            self._clear_persisted()                       # a mask arrived
        predict_ms = (time.perf_counter() - t) * 1e3
        out = super().update(frame, effective, timestamp)

        d = out.diagnostics
        d.setdefault("timings_ms", {})["predict"] = predict_ms
        d["timings_ms"].setdefault("occlusion", 0.0)
        if out.lost:
            self._pose_hist.clear()
            out.silhouette = None
            d.update(edge_chamfer_px=float("nan"), occluded_frac=float("nan"),
                     persisted_occluded_px=0, gain_field_median=float("nan"),
                     gain_field_p5=float("nan"), gain_field_p95=float("nan"))
            sil = np.zeros(gray.shape, bool)
            xyz = np.zeros((0, 3), np.float32)
        else:
            self._pose_hist.append(self.pose.copy())
            sil = out.silhouette
            xyz = self._fs["obj_xyz"][sil].astype(np.float32)
            fit = self._fs["fit"]
            if self._n_updates > 0 and fit is not None and len(fit[0]):
                self._update_gain_field(*fit)
        if not maskless:
            self._silhouette_iou_last = mask_iou(effective, sil)

        self._stored[k] = (sil, xyz)
        self._track_history[k] = (self.ids.copy(), self.pts.copy())
        for store in (self._stored, self._track_history):
            store.move_to_end(k)
            while len(store) > self.history:
                store.popitem(last=False)

        d.update(maskless=maskless, silhouette_iou_last=self._silhouette_iou_last,
                 needs_reinit=self.needs_reinit, generation=self.generation)
        out.events.extend(self._pending_events)
        self._pending_events = []
        if maskless:
            out.aux["shown_mask"] = out.valid
        self._n_updates += 1
        self._fs = {}
        return out

    def _occlusion(self, r: RenderOutput) -> tuple[np.ndarray, np.ndarray]:
        """(cleaned occluded map, persisted-occluded map) at this frame's render (cached)."""
        fs = self._fs
        if fs["occ"] is not None:
            return fs["occ"]
        t = time.perf_counter()
        sil = r.hit
        P = r.obj_xyz[sil]
        _, _, vis0 = depth_test(self._K, P, self._depth0, REL_TOL)
        ref = np.full(len(P), np.nan)
        gain = np.full(len(P), np.nan)
        uv0 = np.full((len(P), 2), np.nan)
        if vis0.any():
            uv0[vis0] = project(self._K, P[vis0])
            ref[vis0] = _bilinear(self._gray0[..., None], uv0[vis0])[:, 0]
            gain[vis0] = _bilinear(self._gain_field[..., None], uv0[vis0])[:, 0]
        has_ref = np.isfinite(ref) & np.isfinite(gain)
        cur = fs["gray"][sil].astype(np.float64)
        fs["gain_stats"] = (np.percentile(gain[has_ref], [50, 5, 95]) if has_ref.any()
                            else np.full(3, np.nan))
        # Misregistration tolerance (Q33): the gain-scaled prediction's 3x3 min and max;
        # a pixel's difference is its distance from that range (0 inside it). Pixels with
        # no reference take no part in their neighbours' range.
        pred = np.zeros(sil.shape, np.float32)
        ref_map = np.zeros(sil.shape, bool)
        pred[sil] = np.where(has_ref, gain * ref, 0.0)
        ref_map[sil] = has_ref
        box = np.ones((3, 3), np.uint8)
        lo = cv2.erode(np.where(ref_map, pred, np.float32(BIG)), box)[sil].astype(np.float64)
        hi = cv2.dilate(np.where(ref_map, pred, np.float32(-BIG)), box)[sil].astype(np.float64)
        diff = np.maximum(np.maximum(lo - cur, cur - hi), 0.0)
        raw_px = has_ref & (diff > self.tau_occ)
        raw = np.zeros(sil.shape, np.uint8)
        raw[sil] = raw_px
        k = _disc(CLEANUP_PX)
        for op in CLEANUP_ORDER:
            raw = cv2.morphologyEx(raw, op, k)
        occ = raw.astype(bool) & sil
        persisted = np.zeros(sil.shape, bool)
        if self._occ_tree is not None and len(P):
            dist, _ = self._occ_tree.query(P, distance_upper_bound=self._voxel)
            persisted[sil] = np.isfinite(dist) & (dist <= self._voxel)
        # gain-field samples (Q35): pixels valid at this frame with frame-0 gray >= 5
        ok = has_ref & ~occ[sil] & ~persisted[sil] & (ref >= MIN_REF_GRAY)
        fs["ratio"] = (uv0[ok], cur[ok] / ref[ok], ok)
        fs["occ"] = (occ, persisted)
        fs["occlusion_ms"] = (time.perf_counter() - t) * 1e3
        return fs["occ"]

    def _update_gain_field(self, uv0: np.ndarray, ratio: np.ndarray) -> None:
        """Q35: write this frame's ratios into the gain field at their frame-0 positions.

        Nearest cell, averaged per cell; the observed-ratio update is smoothed by
        normalised convolution (Gaussian sigma ``GAIN_SIGMA_PX``: blur(r w) / blur(w),
        w = 1 on observed cells), written to observed cells only and clipped to
        ``GAIN_CLIP``. Cells never observed keep their value.
        """
        H, W = self._gain_field.shape
        xi = np.clip(np.rint(uv0[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.rint(uv0[:, 1]).astype(int), 0, H - 1)
        flat = yi * W + xi
        count = np.bincount(flat, minlength=H * W).reshape(H, W).astype(np.float32)
        total = np.bincount(flat, weights=ratio, minlength=H * W).reshape(H, W).astype(np.float32)
        observed = count > 0
        w = observed.astype(np.float32)
        r = np.where(observed, total / np.maximum(count, 1), 0).astype(np.float32)
        num = cv2.GaussianBlur(r * w, (0, 0), GAIN_SIGMA_PX)
        den = cv2.GaussianBlur(w, (0, 0), GAIN_SIGMA_PX)
        smoothed = num[observed] / np.maximum(den[observed], 1e-12)
        self._gain_field[observed] = np.clip(smoothed, *GAIN_CLIP)

    def _redetect_mask(self, mask: np.ndarray, r: RenderOutput) -> np.ndarray:
        if not self._fs["maskless"]:
            return mask
        occ, persisted = self._occlusion(r)
        return mask & ~occ & ~persisted

    def _render_output(self, r: RenderOutput, mask: np.ndarray, T: np.ndarray,
                       diag: dict) -> WrapOutput:
        fs = self._fs
        maskless = fs["maskless"]
        sil = r.hit.copy()
        region = np.ones_like(sil) if maskless else mask
        out, diag["n_nan_normals"] = fixed_render_output(r, region, self._K, self._placement,
                                                         self._depth0, self.mapping)
        occ, persisted = self._occlusion(r)
        diag["timings_ms"]["occlusion"] = fs["occlusion_ms"]
        if maskless:
            drop = out.valid & (occ | persisted)
            out.valid = out.valid & ~drop
            out.uv[drop] = np.nan
            out.obj_xyz[drop] = np.nan
            out.normals_obj[drop] = np.nan
        uv0, ratio, ok = fs["ratio"]
        if not maskless:
            inside = mask[sil][ok]
            uv0, ratio = uv0[inside], ratio[inside]
        fs["fit"] = (uv0, ratio)
        diag["gain_field_median"], diag["gain_field_p5"], diag["gain_field_p95"] = (
            float(v) for v in fs["gain_stats"])
        fs["obj_xyz"] = r.obj_xyz
        n_sil = int(sil.sum())
        diag["occluded_frac"] = float(((occ | persisted) & sil).sum() / n_sil) if n_sil else float("nan")
        diag["persisted_occluded_px"] = int(persisted.sum())
        diag["edge_chamfer_px"] = edge_chamfer_px(sil, fs["gray"])
        out.silhouette = sil
        out.aux["occluded"] = (occ | persisted) & sil
        out.pose = T.copy()
        out.diagnostics = diag
        return self._with_object_placement(out)

    # --- late masks and re-initialization -------------------------------------------

    def integrate_late_mask(self, k: int, mask_k: np.ndarray) -> dict:
        """Integrate a segmentation mask for past frame ``k`` (spec 8.8); see the module doc."""
        mask_k = np.asarray(mask_k, bool)
        summary = {"k": int(k), "iou": float("nan"), "n_tracks_dropped": 0,
                   "n_occluded_points": 0, "needs_reinit": self.needs_reinit, "skipped": False}
        stored, hist = self._stored.get(k), self._track_history.get(k)
        if stored is None or hist is None:
            summary["skipped"] = True
            self._pending_events.append(f"late_mask_too_old:{k}")
            return summary
        sil_k, xyz_k = stored
        if mask_k.shape != sil_k.shape:
            raise ValueError(f"late mask shape {mask_k.shape} != frame shape {sil_k.shape}")
        iou = mask_iou(mask_k, sil_k)
        self._silhouette_iou_last = iou

        occluded = xyz_k[~mask_k[sil_k]]
        self._occluded_points = occluded
        self._occ_tree = cKDTree(occluded) if len(occluded) else None

        ids_k, pts_k = hist
        H, W = mask_k.shape
        xi, yi = np.rint(pts_k).astype(int).T if len(pts_k) else (np.zeros(0, int),) * 2
        inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        inside[inside] = mask_k[yi[inside], xi[inside]]
        drop = np.isin(self.ids, ids_k[~inside])
        self._keep(~drop)

        if iou < REINIT_IOU:
            self.needs_reinit = True
        self._pending_events.append(f"late_mask:{k}")
        summary.update(iou=iou, n_tracks_dropped=int(drop.sum()),
                       n_occluded_points=int(len(occluded)), needs_reinit=self.needs_reinit)
        return summary

    def reinitialize(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> dict:
        """Re-seed the tracks inside ``mask`` at the current pose (ruling Q30)."""
        if self._first:
            raise ValueError(f"{self.name}: reinitialize needs a first update (frame 0)")
        mask = np.asarray(mask, bool)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        r = self.renderer.render(self._mesh, self.pose, self._K)
        pts, spacing = self._detect(gray, mask, None)
        P = _bilinear(r.obj_xyz, pts)
        Z = _bilinear(_positive(r.depth)[..., None], pts)[:, 0]
        ok = np.isfinite(P).all(1) & np.isfinite(Z)
        self.pts = np.zeros((0, 2), np.float32)
        self.points3d = np.zeros((0, 3))
        self.ids = np.zeros(0, np.int64)
        self.heldout = np.zeros(0, bool)
        self.inlier_ids = np.zeros(0, np.int64)
        self._add_features(pts[ok], P[ok])
        self._n_init = max(len(self.ids), 1)
        self._prev_gray = gray
        self._clear_persisted()
        self._pose_hist.clear()
        self.generation += 1
        self.needs_reinit = False
        self._pending_events.append("reinit")
        return {"generation": self.generation, "n_features": len(self.ids),
                "n_features_no_3d": int((~ok).sum()), "spacing_used": spacing,
                "timestamp": float(timestamp)}


# --- threshold tuning (rulings Q31, Q33) ----------------------------------------------

def _maskless_pass(clip, method: PnPMasklessMethod, cfg) -> list[dict]:
    """Run ``method`` maskless after frame 0; per frame the values tuning scores.

    ``false_frac``: occluded and GT-visible pixels over silhouette and GT-mask pixels
    (Q33). The occlusion error flags need the clip's ``silhouette_gt``/``occluder_gt``.
    """
    from ..runner.offline import build_init
    from ..metrics.occlusion import occlusion_frame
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
    from ..metrics.occlusion import occlusion_summary
    from ..runner.offline import RunConfig
    from ..runner.runlog import git_info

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
    """Write a ``tune_thresholds`` record to ``data/cache/exp8_thresholds.json``."""
    from ..runner.runlog import write_json
    path = Path(path) if path is not None else THRESHOLDS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    return path
