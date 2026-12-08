"""``pnp_maskless``: rendered-model masks instead of per-frame segmentation (spec 8.8).

``PnPMasklessMethod`` extends ``PnPMethod`` (same fixed surface, LK tracks and
``solvePnPRansac``; ``mapping`` "projection" or "triplanar", the latter named
``pnp_maskless_tri``). ``supports_maskless = True``: frame 0 needs a mask, any later
frame may be ``mask=None``.

``update(frame, mask=None)`` (maskless):

1. Predict the pose with constant velocity, ``T_pred = T_{t-1} (T_{t-2}^-1 T_{t-1})``,
   from the last two good poses of consecutive updates. Each pose is stored with its
   source frame index, and the relative motion is scaled to the frame gaps on se(3):
   ``T1 (T0^-1 T1)^((k - k1) / (k1 - k0))`` (log, scale, exp), so skipped frames are
   extrapolated rather than treated as one step. Otherwise (frame 1, after a lost frame
   or a re-initialization) the last good pose. Render the model there;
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
dropped; IoU < 0.5 sets ``needs_reinit``. Already returned outputs are never
modified; the next update's events carry ``late_mask:k``. A late mask changes nothing
(``skipped``, with ``reason`` in its summary and an event) when:

- frame k is older than the history: ``too_old``, event ``late_mask_too_old:k``;
- frame k predates a re-initialization (each stored frame keeps its ``generation``):
  ``stale_generation``, event ``late_mask_stale:k``, ``stale = True``; the IoU against
  the old silhouette is reported as ``iou_stale_generation``, for logging only;
- a mask was given (or ``reinitialize`` ran) at frame k or later: ``superseded``, event
  ``late_mask_superseded:k``, ``stale = True``; the newer mask is the better evidence.
A lost frame stores an empty silhouette, so a mask for it has IoU 0.

Frame keys ``k`` are source frame indices (``InitData.frame_index`` of the update's
timestamp); without that lookup they count updates from 0.

``reinitialize(frame, mask, timestamp)`` (ruling Q30, for F2): keeps the model mesh,
placement, ``uv_ref`` and tile placement; re-seeds the tracks inside ``mask`` at the
current pose, with 3D from the model render at that pose; clears persisted occlusion
and the velocity predictor; keeps the gain field; ``generation += 1``; clears
``needs_reinit``; counts as a given mask at its frame for late masks. The next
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
threshold was not given. ``wrap3d.runner.exp8_tuning.tune_thresholds`` produces it
(rulings Q31, Q33) from two development clips: the static
``asymmetric_occlude_return_long_seed0`` and the turning ``asymmetric_turntable_seed0``. ``aux["occluded"]`` holds each non-lost frame's
occluded map (appearance and persisted, within the silhouette).
"""
from __future__ import annotations

import hashlib
import json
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
from .photometric import exp_se3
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


def _disc(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def log_se3(T: np.ndarray) -> np.ndarray:
    """``xi = (v, w)`` with ``exp_se3(xi) == T`` (rotation angle < pi)."""
    R, t = T[:3, :3], T[:3, 3]
    w = cv2.Rodrigues(np.ascontiguousarray(R))[0].ravel()
    th = float(np.linalg.norm(w))
    W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)
    if th < 1e-8:
        V = np.eye(3) + 0.5 * W
    else:
        V = np.eye(3) + (1 - np.cos(th)) / th**2 * W + (th - np.sin(th)) / th**3 * (W @ W)
    return np.concatenate([np.linalg.solve(V, t), w])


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
            "`python scripts/tune_exp8.py` (wrap3d.runner.exp8_tuning on the seed-0 dev clips) "
            "or pass tau_occ and tau_edge explicitly.")
    raw = path.read_bytes()
    rec = json.loads(raw)
    for key in ("tau_occ", "tau_edge"):
        if not isinstance(rec.get(key), (int, float)):
            raise ValueError(f"{path}: {key!r} missing or not a number")
    rec["_provenance"] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                          "git_commit": rec.get("git_commit"), "date": rec.get("date"),
                          "constraint_unmet": rec.get("constraint_unmet"),
                          "clips": rec.get("clips"), "depth_source": rec.get("depth_source"),
                          "selection_rule": rec.get("selection_rule")}
    return rec


class PnPMasklessMethod(PnPMethod):
    name = "pnp_maskless"
    supports_maskless = True

    def __init__(self, tau_occ: float | None = None, tau_edge: float | None = None, *,
                 history: int = HISTORY, **pnp_kwargs):
        sources = {"tau_occ": "explicit" if tau_occ is not None else "frozen",
                   "tau_edge": "explicit" if tau_edge is not None else "frozen"}
        frozen_provenance = None
        if tau_occ is None or tau_edge is None:
            frozen = load_thresholds()
            frozen_provenance = frozen["_provenance"]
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
                           "thresholds_source": sources,
                           "thresholds_frozen": frozen_provenance, "history": self.history,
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
        self._last_given_mask_k = -1   # frame key of the newest given (or reinit) mask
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

    def _predict(self, k: int) -> np.ndarray:
        """Constant-velocity pose for frame ``k`` from the last two good poses ``(k0, T0)``,
        ``(k1, T1)`` of consecutive updates: ``T1 (T0^-1 T1)^((k - k1) / (k1 - k0))``, the
        relative motion scaled to the frame gaps on se(3) (log, scale, exp). With equal gaps
        this is ``T1 (T0^-1 T1)``. Fewer than two poses: the last good pose."""
        if len(self._pose_hist) < 2:
            return self.pose
        (k0, T0), (k1, T1) = self._pose_hist
        delta = np.linalg.inv(T0) @ T1
        if k - k1 == k1 - k0:
            return T1 @ delta
        return T1 @ exp_se3(log_se3(delta) * ((k - k1) / (k1 - k0)))

    def update(self, frame: np.ndarray, mask: np.ndarray | None, timestamp: float) -> WrapOutput:
        maskless = mask is None
        if maskless and self._first:
            raise ValueError(f"{self.name}: the first update (frame 0) needs a mask")
        k = self._frame_key(timestamp)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        self._fs = {"gray": gray, "maskless": maskless, "occ": None, "fit": None}
        t = time.perf_counter()
        if maskless:
            hit = self.renderer.render(self._mesh, self._predict(k), self._K).hit
            effective = cv2.dilate(hit.astype(np.uint8), _disc(GATE_DILATE_PX)).astype(bool)
        else:
            effective = np.asarray(mask, bool)
            self._clear_persisted()                       # a mask arrived
            self._last_given_mask_k = max(self._last_given_mask_k, k)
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
            self._pose_hist.append((k, self.pose.copy()))
            sil = out.silhouette
            xyz = self._fs["obj_xyz"][sil].astype(np.float32)
            fit = self._fs["fit"]
            if self._n_updates > 0 and fit is not None and len(fit[0]):
                self._update_gain_field(*fit)
        if not maskless:
            self._silhouette_iou_last = mask_iou(effective, sil)

        self._stored[k] = (sil, xyz, self.generation)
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
                   "n_occluded_points": 0, "needs_reinit": self.needs_reinit, "skipped": False,
                   "stale": False, "reason": None}

        def skip(reason: str, event: str) -> dict:
            summary.update(skipped=True, stale=reason != "too_old", reason=reason)
            self._pending_events.append(f"{event}:{k}")
            return summary

        stored, hist = self._stored.get(k), self._track_history.get(k)
        if stored is None or hist is None:
            return skip("too_old", "late_mask_too_old")
        sil_k, xyz_k, generation_k = stored
        if mask_k.shape != sil_k.shape:
            raise ValueError(f"late mask shape {mask_k.shape} != frame shape {sil_k.shape}")
        if generation_k < self.generation:
            # Frame k predates a re-initialization: its silhouette, tracks and object
            # points belong to the old generation, so the mask changes nothing. The IoU
            # against that old silhouette is reported for logging only.
            summary["iou_stale_generation"] = mask_iou(mask_k, sil_k)
            return skip("stale_generation", "late_mask_stale")
        if k <= self._last_given_mask_k:
            # A mask was given at frame k or later: that newer evidence supersedes this one.
            return skip("superseded", "late_mask_superseded")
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
        k = (self._n_updates - 1 if self._init_data._frame_indices is None
             else self._init_data.frame_index(timestamp))
        self._last_given_mask_k = max(self._last_given_mask_k, k)
        self.generation += 1
        self.needs_reinit = False
        self._pending_events.append("reinit")
        return {"generation": self.generation, "n_features": len(self.ids),
                "n_features_no_3d": int((~ok).sum()), "spacing_used": spacing,
                "timestamp": float(timestamp)}
