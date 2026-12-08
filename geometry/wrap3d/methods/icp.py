"""``icp``: fresh per-frame depth registered with ICP (spec 8.4, plan Experiment 4).

The object frame is the initialization camera frame (``O = C_0``); the pose is
``T_cam_obj = T_{C_t <- C_0}`` and is the identity on frame 0.

Switches (each one changes results, so each is in the name, ruling Q14):

- ``estimator``: ``p2p``, ``p2plane``, ``colored``, ``sim_p2p`` (point-to-point with
  scaling), ``sim_p2p_kalman`` (``sim_p2p`` + ``ScaleKalman`` + rigid re-solve,
  PROPOSAL A.4 Stage 4 / A.5 Layers 2-4).
- ``target``: ``reference`` (the frame-0 cloud) or ``keyframe`` (nearest by rotation).
- ``init``: ``prev`` (constant-velocity prediction from the last two poses) or ``pnp``
  (a ``PnPMethod`` runs alongside and its pose is the initial guess; while PnP is lost,
  which after R23 is for good, the frame falls back to ``prev``, logged per frame as
  ``init_source = "fallback"`` and the event ``FALLBACK_EVENT``).
- ``geometry``: ``fixed`` (render the frame-0 mesh at the ICP pose) or ``refreshed``
  (this frame's own depth points moved into the object frame).
- ``depth_source``: the per-frame depth, ``dav2_rel_small`` / ``dav2_metric`` (B1's
  ``InitData.frame_depth``) or the control ``gt_depth``.
- ``mapping``: ``projection`` (uv) or ``triplanar`` (``coord_kind = "obj"``).

Name: ``icp_{estimator}_{target}_{init}_{geometry}_{depth_source}_{mapping}``. Fields
contain underscores, but each comes from a fixed vocabulary, so ``parse_icp_name``
recovers them unambiguously (``ICP_NAME_RE``).

``initialize``:

- Reference depth: ``init.depth`` (the RAW frame-0 Depth Pro output, R13) rescaled to
  ``K`` with ``rescale_depth_to_focal`` (shared with ``pnp``), or, for
  ``depth_source = "gt_depth"``, the control ``controls["gt_depth"]``. Per-frame GT depth
  then comes only from ``controls["gt_depth_frames"]`` (callable ``t -> H x W``, Q1).
- Fixed mesh: ``mesh_from_depth`` + ``attach_uv_ref`` (``build_fixed_surface``). Its
  frame-0 render (in the frame-0 mask) is the frame-0 visibility reference.
- voxel = 1% of the fixed mesh's bounding-box diagonal (``reference_diagonal``);
  ``icp_max_dist = 3 x voxel``; normals with a radius of 3 voxels (PROPOSAL A.4 Stage 3).
- Reference cloud: ``masked_cloud`` (with colors) -> ``voxel_downsample`` -> normals.
  It is keyframe 0.
- Triplanar placement: ``triplanar_placement`` of the fixed mesh vertices (the frame-0
  centroid origin, R24), shared by both geometries so their runs are comparable.

``update`` (frame 0 is the identity pose, without ICP, like ``pnp``):

1. Depth for THIS frame only: ``init.frame_depth(source, init.frame_index(timestamp))``,
   already in frame-0 Depth Pro units at ``K`` (B1), so it is not rescaled again. With
   the Kalman filter, it is multiplied by ``exp(x)`` first (A.5 Layer 2).
2. Cloud: ``masked_cloud`` -> ``voxel_downsample`` -> (checks) -> normals.
3. Degenerate cloud (Review Focus 2, Q14/K24): an empty mask, fewer than 30 points after
   downsampling, or every point farther than ``icp_max_dist`` from the target under the
   initial guess (a scipy KD-tree, no Open3D) is lost AT ONCE, with no call into Open3D
   (not even normals), ``degenerate = True`` and the event ``icp_degenerate:<reason>``.
4. ``register`` (30 iterations) from the initial guess against the reference or the
   keyframe nearest in rotation to the guess. ``sim_p2p_kalman``: the filter gates the
   residual scale, then a rigid ``umeyama`` re-solve at the filtered scale on the ICP
   correspondences gives the pose.
5. Lost when fitness < 0.3 for 3 consecutive frames (a degenerate frame counts as one of
   them). The loss then LATCHES for the rest of the clip (ruling Q22; spec 8.4: recovery
   is out of scope, Experiment 5 covers it; parity with PnP's R23): the latching frame
   carries the event ``LOST_EVENT``, and every later frame returns a lost, all-invalid
   output at once, without reading depth, running PnP or registering.
6. Output. ``fixed``: render the mesh at the pose; projection uv with the 1% depth test
   against the frame-0 render (Q6; ``fixed_render_output``, shared with ``pnp``).
   ``refreshed``: unproject this frame's (scaled) depth in the current mask, with normals from the point map, and move it into
   the object frame. Projection uv is valid only where the point passes the 1% depth
   test against the method's own frame-0 depth (points unseen at frame 0 are invalid);
   triplanar is valid where the depth and the normal are finite.
   ``aux["depth"]`` is this frame's depth times the applied scale (geometry stability).

Keyframes (``target = "keyframe"``): a non-lost frame with fitness >= 0.6 whose pose is
>= 15 deg from the nearest keyframe adds its cloud, moved into ``O`` (scaled for the sim
estimators). Clouds are kept in their own ``KeyframeStore`` instance (A6's class, so the
eviction rule is shared: at most 20, never keyframe 0), separate from A6's SIFT store.

Diagnostics per frame: ``scale`` (total scale applied to this frame's depth: 1 for rigid,
the ICP scale for ``sim_p2p``, ``exp(x)`` for the Kalman filter), ``overlap``,
``fitness``, ``rmse``, ``n_corr``, ``depth_ms``, ``pnp_disagreement_deg`` (rotation
between the ICP and PnP poses; NaN without a PnP pose), ``init_source``
(``prev``/``pnp``/``fallback``), ``degenerate``, and the stage timings (ms, 0 for a stage
that did not run that frame):

- ``cloud_ms``: ``masked_cloud`` + ``voxel_downsample`` + the degeneracy checks (point
  count and the KD-tree distance test);
- ``normals_ms``: ``estimate_normals`` on the current cloud;
- ``icp_ms``: registration only (``RegResult.ms``);
- ``kalman_ms`` (``sim_p2p_kalman`` only): the filter update plus the rigid re-solve.

Frame 0 adds ``init`` (``init_info``).
``depth_ms`` is ``DepthResult.ms``: the depth model's inference time for this frame as
recorded in the depth cache (the cached value on a cache hit, NOT the lookup time). For
the ``gt_depth`` control it is the lookup time of ``controls["gt_depth_frames"](t)``.
``init_info["depth_ms_meaning"]`` says which.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..camera import invert_pose, make_pose, pixel_grid, rotation_angle_deg, transform, unproject
from ..depth import DEFERRED_FRAME_DEPTH_SOURCES, FRAME_DEPTH_SOURCES
from ..groundtruth.mesh_projection import REL_TOL, depth_test
from ..keyframes import KeyframeStore
from ..mesh import reference_diagonal
from ..pointcloud import Cloud, estimate_normals, masked_cloud, voxel_downsample
from ..registration import register, umeyama
from ..gl import make_renderer
from ..render import Open3DRaycastRenderer, RenderOutput
from ..scale_filter import ScaleKalman
from ..texture import triplanar_placement
from .base import InitData, WrapOutput
from .pnp import PnPMethod, build_fixed_surface, fixed_render_output, reference_depth

Estimator = Literal["p2p", "p2plane", "colored", "sim_p2p", "sim_p2p_kalman"]
ESTIMATORS = ("p2p", "p2plane", "colored", "sim_p2p", "sim_p2p_kalman")
TARGETS = ("reference", "keyframe")
INITS = ("prev", "pnp")
GEOMETRIES = ("fixed", "refreshed")
MAPPINGS = ("projection", "triplanar")
DEPTH_SOURCES = (*FRAME_DEPTH_SOURCES, "gt_depth")

# Experiment 4 parameters (Plan 2 global constraints)
VOXEL_FRAC = 0.01            # of the reference diagonal
MAX_DIST_VOXELS = 3.0        # icp_max_dist = 3 x voxel
ICP_ITERS = 30
# Exp 4 dev freeze: grad_thresh=3.0, normal radius=2.0 voxels.
# Evidence: runs/exp4_tune/manifest_20261201-190152.json; selected run IDs
# 190217-40684f, 190249-82e54c, 190357-f31aae, 190526-79c955,
# 190722-4e4010, 190903-207826, 190944-a2916c (20261201 prefix).
ICP_GRAD_THRESH = 3.0        # masked_cloud depth-edge rejection
NORMAL_RADIUS_VOXELS = 2.0   # B2 proposed 3.0; tuned on Exp 4 development clips
MIN_POINTS = 30              # fewer is a degenerate cloud (Review Focus 2)
LOST_FITNESS = 0.3
LOST_FRAMES = 3
KF_ANGLE_DEG = 15.0
KF_MIN_FITNESS = 0.6
KF_MAX = 20
KALMAN = {"sigma_drift": 0.01, "sigma_meas": 0.02, "fit_min": 0.3, "fit_good": 0.6,
          "max_scale_step": 0.10}
RMSE_GOOD_VOXELS = 1.5       # rmse_good = 1.5 x voxel

FALLBACK_EVENT = "icp_init_fallback:pnp_lost"
DEGENERATE_EVENT = "icp_degenerate"
LOST_EVENT = "icp_lost_latched"


def _alternation(words) -> str:
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


ICP_NAME_RE = re.compile(
    "^icp"
    + "".join(f"_(?P<{key}>{_alternation(words)})" for key, words in (
        ("estimator", ESTIMATORS), ("target", TARGETS), ("init", INITS),
        ("geometry", GEOMETRIES), ("depth_source", DEPTH_SOURCES), ("mapping", MAPPINGS)))
    + "$")


def icp_name(estimator: str, target: str, init: str, geometry: str, depth_source: str,
             mapping: str) -> str:
    """``icp_{estimator}_{target}_{init}_{geometry}_{depth_source}_{mapping}``."""
    return f"icp_{estimator}_{target}_{init}_{geometry}_{depth_source}_{mapping}"


def parse_icp_name(name: str) -> dict:
    """Inverse of ``icp_name``; raises ``ValueError`` for anything else."""
    m = ICP_NAME_RE.match(name)
    if m is None:
        raise ValueError(f"not an icp method name: {name!r}")
    return m.groupdict()


def predict_constant_velocity(history: list[tuple[float, np.ndarray]],
                              timestamp: float) -> np.ndarray:
    """Pose at ``timestamp`` from the last two ``(timestamp, T_cam_obj)`` poses.

    The motion between them, ``D = T2 inv(T1)``, is repeated in proportion to the time
    since the last pose: ``D^k T2`` with ``k = (t - t2) / (t2 - t1)``, the fractional power
    taken on SE(3) in closed form (``_se3_power``), so a frame skipped by replay is
    predicted too. One pose: that pose; none: the identity.
    """
    if not history:
        return np.eye(4)
    if len(history) == 1:
        return np.array(history[-1][1], float)
    (t1, T1), (t2, T2) = history[-2:]
    delta = np.asarray(T2, float) @ invert_pose(np.asarray(T1, float))
    k = (timestamp - t2) / (t2 - t1) if t2 != t1 else 1.0
    if math.isclose(k, 1.0, rel_tol=1e-6):
        return delta @ np.asarray(T2, float)
    return _se3_power(delta, k) @ np.asarray(T2, float)


def _se3_left_jacobian(rotvec: np.ndarray) -> np.ndarray:
    """V(w) with exp([w, u]) = [R(w), V(w) u] (Taylor terms near w = 0)."""
    theta = float(np.linalg.norm(rotvec))
    W = np.array([[0.0, -rotvec[2], rotvec[1]], [rotvec[2], 0.0, -rotvec[0]],
                  [-rotvec[1], rotvec[0], 0.0]])
    if theta < 1e-8:
        a, b = 0.5, 1.0 / 6.0
    else:
        a = (1 - math.cos(theta)) / theta**2
        b = (theta - math.sin(theta)) / theta**3
    return np.eye(3) + a * W + b * (W @ W)


def _se3_power(T: np.ndarray, k: float) -> np.ndarray:
    """``T^k`` for a rigid transform (rotation below 180 deg): scale its SE(3) log by k."""
    w = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    u = np.linalg.solve(_se3_left_jacobian(w), T[:3, 3])
    wk = k * w
    return make_pose(Rotation.from_rotvec(wk).as_matrix(), _se3_left_jacobian(wk) @ (k * u))


@dataclass
class CloudKeyframe:
    """A registration target in the object frame (duck-types A6's ``Keyframe`` for
    ``KeyframeStore``: ``frame`` and ``T_cam_obj``)."""
    frame: int
    T_cam_obj: np.ndarray
    cloud: Cloud
    tree: cKDTree


def _keyframe(frame: int, T_cam_obj: np.ndarray, cloud: Cloud) -> CloudKeyframe:
    return CloudKeyframe(frame, np.array(T_cam_obj, float), cloud, cKDTree(cloud.points))


def _similarity(T_rigid: np.ndarray, scale: float) -> np.ndarray:
    """4x4 matrix of p -> scale R p + t."""
    S = np.array(T_rigid, float)
    S[:3, :3] *= scale
    return S


def _point_map_normals(P: np.ndarray) -> np.ndarray:
    """Unit normals of an (H, W, 3) camera point map (NaN where a neighbour is NaN),
    oriented toward the camera."""
    du = np.full_like(P, np.nan)
    dv = np.full_like(P, np.nan)
    du[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dv[1:-1] = P[2:] - P[:-2]
    n = np.cross(du, dv)
    with np.errstate(invalid="ignore", divide="ignore"):
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        n *= np.where((n * P).sum(-1, keepdims=True) > 0, -1.0, 1.0)
    return n


class IcpMethod:
    needs_K = True
    device = "cpu"

    def __init__(self, estimator: Estimator, target: Literal["reference", "keyframe"] = "reference",
                 init: Literal["prev", "pnp"] = "prev",
                 geometry: Literal["fixed", "refreshed"] = "fixed",
                 depth_source: str = "dav2_rel_small",
                 mapping: Literal["projection", "triplanar"] = "projection", *,
                 renderer: Open3DRaycastRenderer | None = None, seed: int = 0,
                 grad_thresh: float = ICP_GRAD_THRESH,
                 normal_radius_voxels: float = NORMAL_RADIUS_VOXELS):
        if depth_source in DEFERRED_FRAME_DEPTH_SOURCES:
            raise NotImplementedError(
                f"depth source {depth_source!r} is deferred (ruling Q20: Video Depth Anything "
                "is added only if Experiment 4's depth-source rows show jitter limits results)")
        for value, allowed, what in ((estimator, ESTIMATORS, "estimator"),
                                     (target, TARGETS, "target"), (init, INITS, "init"),
                                     (geometry, GEOMETRIES, "geometry"),
                                     (depth_source, DEPTH_SOURCES, "depth_source"),
                                     (mapping, MAPPINGS, "mapping")):
            if value not in allowed:
                raise ValueError(f"icp {what} {value!r} not in {allowed}")
        self.estimator, self.target, self.init_mode = estimator, target, init
        self.geometry, self.depth_source, self.mapping = geometry, depth_source, mapping
        if not math.isfinite(grad_thresh) or grad_thresh < 0:
            raise ValueError("grad_thresh must be finite and nonnegative")
        if not math.isfinite(normal_radius_voxels) or normal_radius_voxels <= 0:
            raise ValueError("normal_radius_voxels must be finite and positive")
        self.grad_thresh = float(grad_thresh)
        self.normal_radius_voxels = float(normal_radius_voxels)
        self.name = icp_name(estimator, target, init, geometry, depth_source, mapping)
        self.renderer = renderer or make_renderer()
        self.seed = seed
        self.keyframes: KeyframeStore | None = None

    # --- initialization -----------------------------------------------------------

    def initialize(self, init: InitData) -> None:
        if init.K is None:
            raise ValueError("IcpMethod needs K")
        self._init = init
        self.keyframes = None
        self._K = init.K
        self._placement = init.placement
        gt = self.depth_source == "gt_depth"
        if gt:
            if "gt_depth_frames" not in init.controls:
                raise ValueError("depth_source 'gt_depth' needs controls['gt_depth_frames'] "
                                 "(callable t -> H x W Z) as well as controls['gt_depth']")
            self._gt_frames = init.controls["gt_depth_frames"]
        elif init.frame_depth is None:
            raise ValueError(f"depth_source {self.depth_source!r} needs InitData.frame_depth")
        mask0 = np.asarray(init.mask, bool)
        ref_depth, info = reference_depth(init, "gt_depth" if gt else "depthpro")
        self._mesh = build_fixed_surface(init, depth=ref_depth)
        r0 = self.renderer.render(self._mesh, np.eye(4), self._K)
        self._depth0_fixed = np.where(r0.hit & mask0, r0.depth, np.nan)
        self._depth0_refreshed = None

        if self.mapping == "triplanar":
            origin, tile = triplanar_placement(self._mesh.vertices, self._placement.repeats)
            if not (np.isfinite(origin).all() and np.isfinite(tile) and tile > 0):
                origin, tile = np.zeros(3), 1.0      # keep lost-frame metadata valid
                info = {**info, "triplanar_placement_fallback": True}
            self._tile_origin, self._tile_world = origin, tile

        diagonal = reference_diagonal(self._mesh)
        self._voxel = VOXEL_FRAC * diagonal
        self._max_dist = MAX_DIST_VOXELS * self._voxel
        self._ref_ok = bool(np.isfinite(diagonal) and diagonal > 0)
        n_ref = 0
        if self._ref_ok:
            ref = masked_cloud(ref_depth, mask0, self._K, rgb=init.frame,
                               grad_thresh=self.grad_thresh)
            if len(ref.points):
                ref = voxel_downsample(ref, self._voxel)
            n_ref = len(ref.points)
            self._ref_ok = n_ref >= MIN_POINTS
        if self._ref_ok:
            ref = estimate_normals(ref, self.normal_radius_voxels * self._voxel)
            self._reference = _keyframe(0, np.eye(4), ref)
            if self.target == "keyframe":
                self.keyframes = KeyframeStore(max_keyframes=KF_MAX)
                self.keyframes.add(self._reference)

        self._pnp = None
        if self.init_mode == "pnp":
            self._pnp = PnPMethod(depth_source="gt_depth" if gt else "depthpro", seed=self.seed,
                                  renderer=self.renderer)
            self._pnp.initialize(init)
        self._kalman = (ScaleKalman(**KALMAN, rmse_good=RMSE_GOOD_VOXELS * self._voxel)
                        if self.estimator == "sim_p2p_kalman" else None)
        self._history: list[tuple[float, np.ndarray]] = []
        self._n_low = 0
        self._latched = False
        self._scale_prev = 1.0
        self._first = True
        self.init_info = {
            "name": self.name, "switches": parse_icp_name(self.name), "reference": info,
            "voxel": self._voxel, "icp_max_dist": self._max_dist, "icp_iters": ICP_ITERS,
            "grad_thresh": self.grad_thresh,
            "normal_radius_voxels": self.normal_radius_voxels,
            "reference_diagonal": diagonal, "n_reference_points": n_ref,
            "reference_degenerate": not self._ref_ok,
            "mesh_vertices": len(self._mesh.vertices), "mesh_faces": len(self._mesh.faces),
            "depth_ms_meaning": (
                "control lookup ms of controls['gt_depth_frames'](t)" if gt else
                "DepthResult.ms: model inference ms recorded in the depth cache for this "
                "frame (the cached value on a cache hit), not the lookup time"),
            "keyframe_store": ("own CloudKeyframe KeyframeStore (A6 class), separate from "
                               "the SIFT store" if self.target == "keyframe" else None),
        }

    # --- per frame helpers --------------------------------------------------------

    def _frame_depth(self, timestamp: float) -> tuple[np.ndarray, float, bool | None]:
        """This frame's depth, inference ms, and whether the source came from cache."""
        t = self._init.frame_index(timestamp)
        if self.depth_source == "gt_depth":
            start = time.perf_counter()
            depth = np.asarray(self._gt_frames(t), float)
            ms = (time.perf_counter() - start) * 1e3
            cache_hit = None
        else:
            res = self._init.frame_depth(self.depth_source, t)
            depth, ms = np.asarray(res.depth, float), float(res.ms)
            cache_hit = getattr(res, "cache_hit", None)
        if depth.shape != (self._K.height, self._K.width):
            raise ValueError(f"frame depth {depth.shape} does not match K "
                             f"{(self._K.height, self._K.width)}")
        with np.errstate(invalid="ignore"):
            return np.where(np.isfinite(depth) & (depth > 0), depth, np.nan), ms, cache_hit

    def _with_object_placement(self, out: WrapOutput) -> WrapOutput:
        if self.mapping == "triplanar":
            out.coord_kind = "obj"
            out.tile_world = self._tile_world
            out.tile_origin = self._tile_origin.copy()
        return out

    def _lost(self, shape: tuple[int, int], diag: dict, events: list[str]) -> WrapOutput:
        out = WrapOutput.invalid(*shape, diagnostics=diag, lost=True)
        out.events = events
        if self.mapping == "triplanar":
            out.obj_xyz = np.full((*shape, 3), np.nan)
            out.normals_obj = np.full_like(out.obj_xyz, np.nan)
        return self._with_object_placement(out)

    def _count_low(self, low: bool, events: list[str]) -> None:
        """Advance the consecutive low-fitness count; latch the loss on the 3rd (Q22)."""
        self._n_low = self._n_low + 1 if low else 0
        if self._n_low >= LOST_FRAMES and not self._latched:
            self._latched = True
            events.append(LOST_EVENT)

    def _degenerate(self, shape, diag, events, reason: str, cloud_start: float) -> WrapOutput:
        diag["cloud_ms"] = (time.perf_counter() - cloud_start) * 1e3
        diag["degenerate"] = True
        events.append(f"{DEGENERATE_EVENT}:{reason}")
        self._count_low(True, events)          # counts toward the 3-frame rule as well
        if self._kalman is not None:
            self._kalman.update(float("nan"), 0.0, float("nan"))   # time update only
        return self._lost(shape, diag, events)

    def _target(self, T_pred: np.ndarray) -> CloudKeyframe:
        if self.keyframes is None:
            return self._reference
        return self.keyframes.nearest(T_pred)

    def _maybe_add_keyframe(self, t: int, T: np.ndarray, T_OC: np.ndarray, cloud: Cloud,
                            scale: float, fitness: float) -> None:
        if self.keyframes is None or fitness < KF_MIN_FITNESS:
            return
        nearest = self.keyframes.nearest(T)
        if rotation_angle_deg(nearest.T_cam_obj[:3, :3].T @ T[:3, :3]) < KF_ANGLE_DEG:
            return
        R = T_OC[:3, :3]
        moved = Cloud(transform(T_OC, cloud.points * scale), cloud.colors,
                      None if cloud.normals is None else cloud.normals @ R.T, cloud.pixels)
        self.keyframes.add(_keyframe(t, T, moved))

    # --- output -------------------------------------------------------------------

    def _render_fixed(self, mask: np.ndarray, T: np.ndarray) -> WrapOutput:
        r: RenderOutput = self.renderer.render(self._mesh, T, self._K)
        out, _ = fixed_render_output(r, mask, self._K, self._placement, self._depth0_fixed,
                                     self.mapping)
        return out

    def _render_refreshed(self, mask: np.ndarray, depth: np.ndarray, T_OC: np.ndarray
                          ) -> WrapOutput:
        H, W = mask.shape
        inside = mask & np.isfinite(depth)
        P = np.full((H, W, 3), np.nan)
        P[inside] = unproject(self._K, pixel_grid(H, W)[inside], depth[inside])
        n_cam = _point_map_normals(P)
        obj = np.where(inside[..., None], transform(T_OC, P.reshape(-1, 3)).reshape(H, W, 3),
                       np.nan)
        normals = (n_cam.reshape(-1, 3) @ T_OC[:3, :3].T).reshape(H, W, 3)
        uv = np.full((H, W, 2), np.nan, np.float32)
        if self.mapping == "projection":
            valid = inside.copy()
            _, _, vis0 = depth_test(self._K, obj[valid], self._depth0_refreshed, REL_TOL)
            valid[valid] = vis0          # unseen at frame 0 -> invalid
            uv[valid] = self._placement.uv_from_points(self._K, obj[valid]).astype(np.float32)
        else:
            valid = inside & np.isfinite(normals).all(-1)
        obj = np.where(valid[..., None], obj, np.nan)
        normals = np.where(valid[..., None], normals, np.nan)
        return WrapOutput(uv=uv, valid=valid, obj_xyz=obj, normals_obj=normals)

    # --- per frame ----------------------------------------------------------------

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        mask = np.asarray(mask, bool)
        first, self._first = self._first, False
        diag = {"scale": float("nan"), "overlap": float("nan"), "fitness": float("nan"),
                "rmse": float("nan"), "n_corr": 0, "depth_ms": float("nan"),
                "cloud_ms": 0.0, "normals_ms": 0.0, "icp_ms": 0.0,
                "pnp_disagreement_deg": float("nan"), "init_source": self.init_mode,
                "degenerate": False}
        if self._kalman is not None:
            diag["kalman_ms"] = 0.0
        if first:
            diag["init"] = self.init_info
        events: list[str] = []
        if self._latched:                              # Q22: lost for the rest of the clip
            return self._lost(mask.shape, diag, events)

        T_pnp = None
        if self._pnp is not None:
            p = self._pnp.update(frame, mask, timestamp)
            if p.lost or p.pose is None:
                diag["init_source"] = "fallback"
                events.append(FALLBACK_EVENT)
            else:
                T_pnp = np.asarray(p.pose, float)

        depth, diag["depth_ms"], diag["depth_cache_hit"] = self._frame_depth(timestamp)
        x_used = self._kalman.x if self._kalman is not None else 0.0
        depth = depth * math.exp(x_used)               # A.5 Layer 2 (exp(0) = 1 otherwise)
        if first:
            self._depth0_refreshed = np.where(mask, depth, np.nan)

        cloud_start = time.perf_counter()
        if not self._ref_ok:
            return self._degenerate(mask.shape, diag, events, "reference", cloud_start)
        if not mask.any():
            return self._degenerate(mask.shape, diag, events, "empty_mask", cloud_start)
        cloud = masked_cloud(depth, mask, self._K, rgb=frame, grad_thresh=self.grad_thresh)
        if len(cloud.points):
            cloud = voxel_downsample(cloud, self._voxel)
        if len(cloud.points) < MIN_POINTS:
            return self._degenerate(mask.shape, diag, events, "few_points", cloud_start)

        if first:
            diag["cloud_ms"] = (time.perf_counter() - cloud_start) * 1e3
            T_OC, scale, rel_scale = np.eye(4), 1.0, 1.0   # O = C_0: no ICP on frame 0
        else:
            sim = self.estimator in ("sim_p2p", "sim_p2p_kalman")
            T_pred = T_pnp if T_pnp is not None else predict_constant_velocity(
                self._history, timestamp)
            target = self._target(T_pred)
            s_init = self._scale_prev if self.estimator == "sim_p2p" else 1.0
            guess = _similarity(invert_pose(T_pred), s_init)
            dist, _ = target.tree.query(transform(guess, cloud.points), k=1,
                                        distance_upper_bound=self._max_dist)
            if not np.isfinite(dist).any():
                return self._degenerate(mask.shape, diag, events, "beyond_max_dist",
                                        cloud_start)
            diag["cloud_ms"] = (time.perf_counter() - cloud_start) * 1e3

            start = time.perf_counter()
            cloud = estimate_normals(cloud, self.normal_radius_voxels * self._voxel)
            diag["normals_ms"] = (time.perf_counter() - start) * 1e3
            r = register(cloud, target.cloud, "sim_p2p" if sim else self.estimator, guess,
                         self._max_dist, ICP_ITERS)
            diag["icp_ms"] = r.ms
            T_OC, scale = r.T, r.scale
            rel_scale = scale
            if self._kalman is not None:
                start = time.perf_counter()
                x_new = self._kalman.update(r.scale, r.fitness, r.rmse)["x"]
                rel_scale = math.exp(x_new - x_used)
                scale = math.exp(x_new)
                if len(r.correspondences) >= 3:
                    # PROPOSAL A.4 Stage 4: rigid re-solve at the filtered scale
                    src, dst = r.correspondences.T
                    _, R, t = umeyama(cloud.points[src] * rel_scale, target.cloud.points[dst],
                                      with_scale=False)
                    T_OC = make_pose(R, t)
                diag["kalman_ms"] = (time.perf_counter() - start) * 1e3
            diag.update(overlap=r.overlap, fitness=r.fitness, rmse=r.rmse,
                        n_corr=len(r.correspondences))
            self._count_low(r.fitness < LOST_FITNESS, events)
        diag["scale"] = scale

        T = invert_pose(T_OC)
        if T_pnp is not None and not first:
            diag["pnp_disagreement_deg"] = rotation_angle_deg(T[:3, :3].T @ T_pnp[:3, :3])
        if self._latched:
            return self._lost(mask.shape, diag, events)

        self._history = [*self._history[-1:], (float(timestamp), T)]
        if self.estimator == "sim_p2p":
            self._scale_prev = scale
        if not first:
            self._maybe_add_keyframe(self._init.frame_index(timestamp), T, T_OC, cloud,
                                     rel_scale, diag["fitness"])

        # this frame's depth in the units of the pose (scale applied beyond x_used)
        depth = depth * rel_scale
        if self.geometry == "fixed":
            out = self._render_fixed(mask, T)
        else:
            out = self._render_refreshed(mask, depth, T_OC)
        out.pose = T
        out.diagnostics = diag
        out.events = events
        out.aux["depth"] = depth
        return self._with_object_placement(out)
