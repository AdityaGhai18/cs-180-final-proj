"""``img3d_<model>_<correction>``: a complete predicted mesh, tracked with Exp 5's keyframe PnP.

Experiment 10. An image-to-3D model (SAM 3D Objects or SF3D) runs once per clip and mask
source in a startup pre-pass and writes a mesh to a cache (``wrap3d.img3d_cache``). This
method:

1. reads that mesh for ``(init.clip_id, mask_source)``. ``mask_source`` only selects the
   cache (the run's own mask source); it is not a privileged input;
2. registers it on the frame-0 Depth Pro surface inside the frame-0 mask
   (``register_prediction``: a similarity, model frame -> C0) and moves it into C0;
3. uses it as the model of ``MemoryMethod("keyframes", schedule="triggered")`` with Exp 5's
   frozen trigger parameters. ``PnPMethod.initialize`` then attaches ``uv_ref`` (frame-0
   projection), computes the triplanar placement over the whole mesh, and seeds PnP
   features from the mesh's own frame-0 render depth; ``MemoryMethod`` attaches ``obj_ref``
   and adds keyframe 0 from the same render.

No silent fallback. A missing or failed build is ``failed (build)``; a registration below
the fit gates is ``failed (fit)``. Either way every frame (frame 0 included) is ``lost`` with
``diagnostics["lost_reason"]`` set to that label, and no surface model exists: the frame-0
Depth Pro surface is used only as the registration target, never as the model.

Both variants run Exp 5's depth-keyframe job with two changes (ruling R15): the update depth
is aligned to the mesh render by a translation-only point-to-plane ICP (``_register_update``;
Exp 5's 6-DOF one diverges on a smooth predicted mesh), and extensions need alignment fitness
>= 0.9 (``IMG3D_EXTENSION_MIN_FITNESS``) and, ruling R17, a correction whose component across
the viewing ray is at most 3% of the diagonal (``NUDGE_MAX_SLIDE_FRAC``; a job over it emits
``alignment_slid``).

``correction``: ``fixed`` never reshapes the mesh (the job may still append surface extensions
after the predicted vertices). ``nudge`` (Task X5) runs the same job (same kind, keyframes,
extensions and timing) and, when the alignment passes the same gates, also
computes a displacement field toward the aligned keyframe depth (``nudge_field``). The field
is applied when the keyframe is integrated (``_on_keyframe_added``, after the worker
adapter's stale checks): to the job snapshot's vertices, the live track points and every
keyframe's ``points_obj``; it sets ``_geometry_moved``. From then on displayed ``obj_xyz``
and ``normals_obj`` are interpolated from ``obj_ref``
(``memory.display_reference_coordinates``), so texture coordinates never move. A skipped
nudge leaves a ``nudge_skipped:<reason>`` event and ``diagnostics["nudge"]``; an applied one
``mesh_nudged:<n_moved>`` and ``diagnostics["nudge"]`` (``max_disp_frac``, ``mesh_stretch``).

``run_params`` (logged by the runner as ``method_params``; one dict, updated in place) holds
the status, the build failure detail, the ``FitResult`` fields, ``build_ms`` / ``peak_mem_mb``
from the cache meta, ``registration_ms``, ``n_faces_raw``, ``decimated`` and
``pose_convention``. ``startup_mesh`` is the registered mesh in C0 (with ``uv_ref`` and
``obj_ref``); ``export_meshes`` writes it and the final mesh.

Fit gates (ruling R20, exploratory only): ``fit_min_fitness`` / ``fit_min_iou`` override the
registration gates (``FIT_MIN_FITNESS`` / ``FIT_MIN_IOU``) passed to ``register_prediction``.
Either one set appends ``_ungated`` to the method name, so its runs never share a folder or a
row with the headline method; ``run_params`` records the gates used (``fit_min_fitness``,
``fit_min_iou``, ``fit_gates_overridden``). The registration result (fitness, IoU,
``init_used``) is recorded the same way whatever the gates. Note that a gate passed by the
model-pose attempt ends the search there, so with gates at 0 the 24-start multistart never
runs when the cache has a pose.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from ..async_worker import JobResult
from ..camera import invert_pose, project, transform, unproject
from .. import img3d_register
from ..img3d_register import register_prediction
from ..keyframes import Keyframe
from ..mesh import Mesh, reference_diagonal
from ..metrics.shape import mesh_stretch
from ..render import RenderOutput
from .base import InitData, WrapOutput
from ..registration import RegResult
from .memory import (DepthKeyframeResult, MemoryMethod, UpdateDepthAlignment,
                     display_reference_coordinates)
from .pnp import reference_depth
from .schedules import FROZEN_TRIGGER_PARAMETERS

MODELS = ("sam3d", "sf3d")
CORRECTIONS = ("fixed", "nudge")
STATUS_OK = "ok"
FAILED_FIT = "failed (fit)"
UNGATED_SUFFIX = "_ungated"       # method-name suffix when the fit gates are overridden (R20)
# Object-mode placeholders for the all-lost output of a failed run (no mesh, so no placement).
_FAILED_TILE_WORLD = 1.0

# Nudge starting values (the plan's grid: sigma in {0.02, 0.05, 0.10}, cap in {0.01, 0.02,
# 0.05}; tuned once and frozen in Task X7). All are fractions of the frame-0 reference
# diagonal (the registered startup mesh's bounding-box diagonal).
NUDGE_SIGMA_FRAC = 0.05
NUDGE_CAP_FRAC = 0.02
NUDGE_REJECT_FRAC = 0.03           # Exp 5's max_dist: a residual longer than this is an outlier
NUDGE_MAX_REJECTED_FRAC = 0.5      # more measured residuals rejected than this: no vertex moves
NUDGE_VISIBLE_TOL_FRAC = 0.01      # vertex depth vs rendered depth at its pixel (visibility)
# Ruling R15 (Exp 10, from x7-nudge-debug.md): the plan's 0.6 (Exp 5's EXTENSION_MIN_FITNESS)
# was calibrated for Exp 5's 6-DOF alignment on an observed-surface model. With img3d's
# translation-only alignment, fitness is 0.92-0.98 at the true poses of the tuning clip, 0.956
# at 1 deg tracking error and 0.60-0.78 at 14-29 deg; 0.9 separates them, 0.6 does not. The
# same gate applies to img3d's Exp 5 extensions, so fixed and nudge differ only in the nudge.
NUDGE_MIN_FITNESS = 0.9
IMG3D_EXTENSION_MIN_FITNESS = NUDGE_MIN_FITNESS
# Ruling R17 (X5b review): the translation ICP can walk well past max_dist (10-15% of the
# diagonal on badly tracked tuning-clip jobs, still at fitness 0.69-0.83), so fitness alone
# does not bound it. The component of t across the viewing ray (a slide over the surface,
# not depth drift) must stay within the alignment's own max_dist (3% of the diagonal); the
# along-ray component (depth-scale drift) is logged but not gated. Applies to the nudge and
# to img3d's extensions.
NUDGE_MAX_SLIDE_FRAC = 0.03
# Below the fitness gate, an ICP that ran and ended this far below its own pre-ICP overlap is
# reported as "diverged" (not "low_fitness"); one that never ran (< 30 points) as
# "too_few_points".
DIVERGED_FITNESS_DROP = 0.2
ALIGNMENT_ITERS = 30
_FIELD_CHUNK_ENTRIES = 4_000_000   # query x source distances evaluated per block


@dataclass
class NudgeField:
    """A smooth displacement field from residuals measured at ``sources``.

    At a query point: the Gaussian-weighted (σ = ``sigma``) mean of the residuals at sources
    within ``2 sigma`` (weights normalized over those sources); zero where no source is
    within ``2 sigma``; each displacement's length clamped to ``cap``.
    """
    sources: np.ndarray       # (M,3) measured vertex positions (object frame)
    residuals: np.ndarray     # (M,3) kept residuals along the vertex normals
    sigma: float
    cap: float

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Displacements at ``points`` (non-finite rows get zero).

        Exact, but only near pairs are evaluated: space is cut into cubes of side ``2 sigma``
        and the queries in each cube are compared (densely) with the sources in its 27
        neighbouring cubes, which hold every source within ``2 sigma`` of them. The cost
        follows the neighbourhood size, not queries x sources.
        """
        points = np.asarray(points, float).reshape(-1, 3)
        out = np.zeros_like(points)
        finite = np.flatnonzero(np.isfinite(points).all(axis=1))
        if not len(self.sources) or not len(finite):
            return out
        radius2 = (2.0 * self.sigma) ** 2
        cell = 2.0 * self.sigma
        origin = self.sources.min(axis=0)
        s_key = np.floor((self.sources - origin) / cell).astype(np.int64)
        q_key = np.floor((points[finite] - origin) / cell).astype(np.int64)
        # Queries more than one cube outside the sources' box have no source within 2 sigma.
        lo_box, hi_box = s_key.min(axis=0) - 1, s_key.max(axis=0) + 1
        near = np.all((q_key >= lo_box) & (q_key <= hi_box), axis=1)
        finite, q_key = finite[near], q_key[near]
        if not len(finite):
            return out
        shape = hi_box - lo_box + 1
        def flat(key):
            k = key - lo_box
            return (k[:, 0] * shape[1] + k[:, 1]) * shape[2] + k[:, 2]
        s_flat = flat(s_key)
        s_order = np.argsort(s_flat, kind="stable")
        s_sorted = s_flat[s_order]
        s2 = np.einsum("ij,ij->i", self.sources, self.sources)
        offsets = np.array([(a * shape[1] + b) * shape[2] + c
                            for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
        q_flat = flat(q_key)
        q_order = np.argsort(q_flat, kind="stable")
        cells, starts = np.unique(q_flat[q_order], return_index=True)
        ends = np.r_[starts[1:], len(q_order)]
        for c, a, b in zip(cells, starts, ends):
            nb = c + offsets
            lo = np.searchsorted(s_sorted, nb, side="left")
            hi = np.searchsorted(s_sorted, nb, side="right")
            if not np.any(hi > lo):
                continue
            src = np.concatenate([s_order[x:y] for x, y in zip(lo, hi) if y > x])
            S, S2, R = self.sources[src], s2[src], self.residuals[src]
            step = max(1, _FIELD_CHUNK_ENTRIES // len(src))
            for start in range(a, b, step):
                rows = finite[q_order[start:min(b, start + step)]]
                q = points[rows]
                d2 = np.einsum("ij,ij->i", q, q)[:, None] + S2[None, :] - 2.0 * (q @ S.T)
                np.maximum(d2, 0.0, out=d2)
                w = np.where(d2 <= radius2, np.exp(-0.5 * d2 / self.sigma ** 2), 0.0)
                total = w.sum(axis=1)
                ok = total > 0
                out[rows[ok]] = (w[ok] @ R) / total[ok, None]
        norms = np.linalg.norm(out, axis=1)
        over = norms > self.cap
        out[over] *= (self.cap / norms[over])[:, None]
        return out


def nudge_field(vertices: np.ndarray, normals: np.ndarray, visible: np.ndarray,
                observed: np.ndarray, diagonal: float, sigma_frac: float, cap_frac: float,
                reject_frac: float = NUDGE_REJECT_FRAC) -> tuple[NudgeField, dict]:
    """The field ``nudge_displacements`` evaluates, and its counts.

    A visible vertex with a finite observed point and a finite unit normal is measured; its
    residual is ``((p_obs - v) . n) n``, kept if its length is at most
    ``reject_frac * diagonal``. Counts: ``n_visible``, ``n_measured``, ``n_rejected``.
    """
    diagonal = float(diagonal)
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError(f"diagonal must be finite and positive, got {diagonal}")
    if not (sigma_frac > 0 and cap_frac >= 0 and reject_frac >= 0):
        raise ValueError("sigma_frac must be positive; cap_frac and reject_frac non-negative")
    vertices = np.asarray(vertices, float).reshape(-1, 3)
    normals = np.asarray(normals, float).reshape(-1, 3)
    observed = np.asarray(observed, float).reshape(-1, 3)
    visible = np.asarray(visible, bool).reshape(-1)
    if not (len(normals) == len(observed) == len(visible) == len(vertices)):
        raise ValueError("vertices, normals, visible and observed must have the same length")
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    measured = (visible & np.isfinite(observed).all(axis=1) & np.isfinite(unit).all(axis=1)
                & np.isfinite(vertices).all(axis=1))
    along = np.einsum("ij,ij->i", observed[measured] - vertices[measured], unit[measured])
    residuals = along[:, None] * unit[measured]
    keep = np.abs(along) <= reject_frac * diagonal
    field_ = NudgeField(sources=vertices[measured][keep].copy(), residuals=residuals[keep],
                        sigma=float(sigma_frac) * diagonal, cap=float(cap_frac) * diagonal)
    counts = {"n_visible": int(visible.sum()), "n_measured": int(measured.sum()),
              "n_rejected": int((~keep).sum())}
    return field_, counts


def nudge_displacements(vertices: np.ndarray, normals: np.ndarray, visible: np.ndarray,
                        observed: np.ndarray, diagonal: float, sigma_frac: float,
                        cap_frac: float, reject_frac: float = NUDGE_REJECT_FRAC) -> np.ndarray:
    """(V,3) displacements moving ``vertices`` toward ``observed`` along their normals.

    For each visible vertex with a finite observed point, the residual along its normal,
    ``((p_obs - v) . n) n``, kept if its length is at most ``reject_frac * diagonal``. The
    kept residuals are spread to all vertices with a Gaussian of σ = ``sigma_frac *
    diagonal`` (weights normalized over measured vertices within 2σ; a vertex with no
    measured neighbour within 2σ does not move); each displacement is then clamped to
    ``cap_frac * diagonal``.
    """
    field_, _ = nudge_field(vertices, normals, visible, observed, diagonal, sigma_frac,
                            cap_frac, reject_frac)
    return field_(vertices)


def translation_p2plane_icp(source: np.ndarray, target: np.ndarray, target_normals: np.ndarray,
                           max_dist: float, iters: int = ALIGNMENT_ITERS
                           ) -> tuple[np.ndarray, float, float]:
    """Translation-only point-to-plane ICP from the identity: ``(T, fitness, rmse)``.

    Each iteration re-finds nearest neighbours of ``source + t`` in ``target``, keeps pairs
    within ``max_dist`` and solves ``min sum ((p + t + dt - q) . n)^2`` for ``dt`` (3 DOF:
    well posed on a curved patch, unlike 6-DOF point-to-plane on a smooth surface, which
    slides). Stops after ``iters`` iterations, when fewer than 30 pairs remain, or when
    ``|dt| < 1e-7``. ``T = [[I, t], [0, 1]]``; fitness = fraction of source points within
    ``max_dist`` after the last step; rmse = their RMS distance (NaN when none).
    """
    P = np.asarray(source, float).reshape(-1, 3)
    Q = np.asarray(target, float).reshape(-1, 3)
    N = np.asarray(target_normals, float).reshape(-1, 3)
    t = np.zeros(3)
    T = np.eye(4)
    if not len(P) or not len(Q):
        return T, 0.0, float("nan")
    tree = cKDTree(Q)
    for _ in range(int(iters)):
        dist, idx = tree.query(P + t)
        sel = dist <= max_dist
        if sel.sum() < 30:
            break
        n = N[idx[sel]]
        r = np.einsum("ij,ij->i", P[sel] + t - Q[idx[sel]], n)
        dt = np.linalg.lstsq(n, -r, rcond=None)[0]
        if not np.isfinite(dt).all():
            break
        t = t + dt
        if np.linalg.norm(dt) < 1e-7:
            break
    dist, _ = tree.query(P + t)
    sel = dist <= max_dist
    T[:3, 3] = t
    rmse = float(np.sqrt(np.mean(dist[sel] ** 2))) if sel.any() else float("nan")
    return T, float(sel.mean()), rmse


def _alignment_skip(fitness: float, report: dict) -> str | None:
    """Why an img3d depth alignment can't be used, or None.

    ``too_few_points`` (the ICP never ran), ``diverged`` (it ended more than
    ``DIVERGED_FITNESS_DROP`` below its pre-ICP overlap), ``low_fitness`` (below
    ``NUDGE_MIN_FITNESS``), ``slid`` (t across the viewing ray beyond ``NUDGE_MAX_SLIDE_FRAC``
    of the diagonal).
    """
    if fitness < NUDGE_MIN_FITNESS:
        if not report.get("icp_ran", True):
            return "too_few_points"
        if fitness < report.get("identity_fitness", float("nan")) - DIVERGED_FITNESS_DROP:
            return "diverged"
        return "low_fitness"
    if report.get("correction_t_across_frac", 0.0) > NUDGE_MAX_SLIDE_FRAC:
        return "slid"
    return None


def _vertex_normals(mesh: Mesh) -> np.ndarray:
    """Area-weighted vertex normals (unit; zero rows stay NaN-free zeros)."""
    tri = mesh.vertices[mesh.faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(mesh.vertices)
    for k in range(3):
        np.add.at(vn, mesh.faces[:, k], face_n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)


@dataclass(kw_only=True)
class NudgeKeyframeResult(DepthKeyframeResult):
    """Exp 5's depth-keyframe result plus the nudge computed for the job's mesh snapshot.

    ``displacements`` (``n_snapshot`` x 3) is None when the nudge was skipped
    (``nudge_diag["skip"]`` says why). ``displacement_field`` moves other object points
    (tracks, keyframe points) the same way. ``keyframe_on_extension`` marks this job's
    keyframe points that lie on its own extension (any bilinear tap on an extension face);
    the extension is not nudged, so neither are they.
    """
    displacements: np.ndarray | None          # keyword-only and required
    n_snapshot: int
    displacement_field: NudgeField | None = None
    nudge_diag: dict = field(default_factory=dict)
    keyframe_on_extension: np.ndarray | None = None


def _points_on_faces_from(rendered: RenderOutput, pixels: np.ndarray, first_face: int
                          ) -> np.ndarray:
    """Whether any of the 4 bilinear taps (as ``pnp._bilinear`` takes them) of each pixel
    hits a face with index >= ``first_face``."""
    tri = np.asarray(rendered.tri_id)
    H, W = tri.shape
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    x0 = np.clip(np.floor(pixels[:, 0]).astype(int), 0, max(W - 2, 0))
    y0 = np.clip(np.floor(pixels[:, 1]).astype(int), 0, max(H - 2, 0))
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    taps = np.stack([tri[y0, x0], tri[y0, x1], tri[y1, x0], tri[y1, x1]])
    return (taps >= int(first_face)).any(axis=0)


def _copy_mesh(mesh: Mesh) -> Mesh:
    return Mesh(mesh.vertices.copy(), mesh.faces.copy(),
                {k: np.array(v, copy=True) for k, v in mesh.attributes.items()})


def _save_mesh(path: Path, mesh: Mesh) -> None:
    np.savez(path, vertices=mesh.vertices, faces=mesh.faces,
             obj_ref=np.asarray(mesh.attributes["obj_ref"], float))


class Img3DMethod(MemoryMethod):
    """Keyframe PnP on an image-to-3D mesh registered to frame 0 (see the module docstring)."""

    _extension_min_fitness = IMG3D_EXTENSION_MIN_FITNESS     # ruling R15 (see the constant)

    def _extension_accepted(self, fitness: float, report: dict) -> bool:
        """R15 fitness gate and R17 slide gate (the same rules as the nudge)."""
        return _alignment_skip(fitness, report) is None

    def __init__(self, model: Literal["sam3d", "sf3d"], correction: Literal["fixed", "nudge"],
                 mask_source: str, cache_root: Path | None = None, *,
                 nudge_sigma_frac: float | None = None, nudge_cap_frac: float | None = None,
                 nudge_reject_frac: float | None = None,
                 fit_min_fitness: float | None = None, fit_min_iou: float | None = None,
                 **memory_kwargs):
        # img3d_cache imports wrap3d.prepass, which imports the runner (which imports the
        # methods), so it is imported here; None means CACHE_ROOT_IMG3D.
        from ..img3d_cache import CACHE_ROOT_IMG3D
        if model not in MODELS:
            raise ValueError(f"model {model!r} not in {MODELS}")
        if correction not in CORRECTIONS:
            raise ValueError(f"correction {correction!r} not in {CORRECTIONS}")
        nudge_args = (nudge_sigma_frac, nudge_cap_frac, nudge_reject_frac)
        if correction == "fixed" and any(a is not None for a in nudge_args):
            raise ValueError("nudge_* parameters only apply to correction='nudge'")
        self.nudge_sigma_frac = float(NUDGE_SIGMA_FRAC if nudge_sigma_frac is None
                                      else nudge_sigma_frac)
        self.nudge_cap_frac = float(NUDGE_CAP_FRAC if nudge_cap_frac is None else nudge_cap_frac)
        self.nudge_reject_frac = float(NUDGE_REJECT_FRAC if nudge_reject_frac is None
                                       else nudge_reject_frac)
        if not (self.nudge_sigma_frac > 0 and self.nudge_cap_frac >= 0
                and self.nudge_reject_frac >= 0):
            raise ValueError("nudge_sigma_frac must be positive; cap and reject non-negative")
        for gate_name, gate in (("fit_min_fitness", fit_min_fitness),
                                ("fit_min_iou", fit_min_iou)):
            if gate is not None and not (np.isfinite(gate) and 0.0 <= float(gate) <= 1.0):
                raise ValueError(f"{gate_name} must be in [0, 1], got {gate}")
        # None: the registration's frozen default gate.
        self.fit_min_fitness = None if fit_min_fitness is None else float(fit_min_fitness)
        self.fit_min_iou = None if fit_min_iou is None else float(fit_min_iou)
        self.fit_gates_overridden = fit_min_fitness is not None or fit_min_iou is not None
        depth_source = memory_kwargs.pop("depth_source", "depthpro")
        if depth_source != "depthpro":
            # The model is the predicted mesh; Depth Pro is only the registration target.
            raise ValueError(f"Img3DMethod registers on Depth Pro; depth_source {depth_source!r} "
                             "is not supported")
        super().__init__("keyframes", schedule="triggered",
                         trigger_parameters=dict(FROZEN_TRIGGER_PARAMETERS), **memory_kwargs)
        self.name = (f"img3d_{model}_{correction}"
                     + (UNGATED_SUFFIX if self.fit_gates_overridden else ""))
        self.model, self.correction = model, correction
        self.mask_source = mask_source
        self.cache_root = Path(cache_root) if cache_root is not None else CACHE_ROOT_IMG3D
        self.status: str | None = None
        self.startup_mesh: Mesh | None = None
        self._mesh: Mesh | None = None
        self._registered: Mesh | None = None
        self._geometry_moved = False
        self._nudge_diagonal = float("nan")
        self._n_nudges = 0
        # One dict, updated in place: run_offline logs it before initialize and rewrites
        # run.json after initialize, so the status and fit land there too.
        self.run_params: dict = {}
        self._reset_run_params()

    def _reset_run_params(self) -> None:
        self.run_params.clear()
        self.run_params.update(
            model=self.model, correction=self.correction, mask_source=self.mask_source,
            cache_root=str(self.cache_root), trigger_parameters=dict(FROZEN_TRIGGER_PARAMETERS),
            status=None, build_failure=None, build_ms=None, peak_mem_mb=None,
            n_faces_raw=None, decimated=None, pose_convention=None, pose_available=None,
            registration_ms=None, T=None, scale=None, fitness=None, rmse=None,
            silhouette_iou=None, init_used=None, n_starts=None, passed=None, ms=None,
            pose_fit=None, mesh_vertices=None, mesh_faces=None,
            alignment="translation_p2plane", alignment_iters=ALIGNMENT_ITERS,
            extension_min_fitness=IMG3D_EXTENSION_MIN_FITNESS,
            max_slide_frac=NUDGE_MAX_SLIDE_FRAC,
            fit_min_fitness=self._fit_gates()["min_fitness"],
            fit_min_iou=self._fit_gates()["min_iou"],
            fit_gates_overridden=self.fit_gates_overridden,
        )
        if self.correction == "nudge":
            self.run_params.update(nudge_min_fitness=NUDGE_MIN_FITNESS)
            self.run_params.update(
                nudge_sigma_frac=self.nudge_sigma_frac, nudge_cap_frac=self.nudge_cap_frac,
                nudge_reject_frac=self.nudge_reject_frac,
                nudge_max_rejected_frac=NUDGE_MAX_REJECTED_FRAC,
                nudge_visible_tol_frac=NUDGE_VISIBLE_TOL_FRAC, nudge_diagonal=None)

    def _fit_gates(self) -> dict:
        """The ``register_prediction`` gates this run uses (an override, else the default)."""
        return {"min_fitness": (img3d_register.FIT_MIN_FITNESS if self.fit_min_fitness is None
                                else self.fit_min_fitness),
                "min_iou": (img3d_register.FIT_MIN_IOU if self.fit_min_iou is None
                            else self.fit_min_iou)}

    # --- initialization -----------------------------------------------------------

    def _fail(self, status: str) -> None:
        self.status = status
        self.run_params["status"] = status
        self._mesh = None
        self._registered = None
        self.startup_mesh = None
        print(f"[{self.name}] {self._clip_id} ({self.mask_source}): {status}; "
              "every frame is lost", flush=True)

    def initialize(self, init: InitData) -> None:
        from ..img3d_cache import BuildFailure, load_prediction   # see __init__
        if init.controls:
            raise ValueError(f"{self.name} takes no controls (got {sorted(init.controls)}): "
                             "no ground truth reaches this method")
        if init.K is None:
            raise ValueError(f"{self.name} needs K")
        if init.clip_id is None:
            raise ValueError(f"{self.name} needs init.clip_id to find its image-to-3D cache")
        self._clip_id = init.clip_id
        self._init = init
        self.status = None
        self._mesh = self._registered = self.startup_mesh = None
        self._geometry_moved = False
        self._nudge_diagonal = float("nan")
        self._n_nudges = 0
        self._reset_run_params()

        pred = load_prediction(self.model, init.clip_id, self.mask_source, root=self.cache_root)
        if isinstance(pred, BuildFailure):
            self.run_params["build_failure"] = dict(pred.detail)
            self._fail(pred.reason)
            return
        meta = pred.meta
        self.run_params.update(
            build_ms=meta.get("build_ms"), peak_mem_mb=meta.get("peak_mem_mb"),
            n_faces_raw=pred.n_faces_raw, decimated=pred.decimated,
            pose_convention=pred.pose_convention, pose_available=pred.pose is not None)

        depth0, depth_info = reference_depth(init, "depthpro")
        fit = register_prediction(pred.mesh, pred.pose, depth0, np.asarray(init.mask, bool), init.K,
                                  **self._fit_gates())
        self.run_params.update(
            T=np.asarray(fit.T, float).tolist(), scale=fit.scale, fitness=fit.fitness,
            rmse=fit.rmse, silhouette_iou=fit.silhouette_iou, init_used=fit.init_used,
            n_starts=fit.n_starts, passed=fit.passed, ms=fit.ms, registration_ms=fit.ms,
            pose_fit=fit.pose_fit)
        if not fit.passed:
            self._fail(FAILED_FIT)
            return

        self._registered = Mesh(transform(fit.T, pred.mesh.vertices), pred.mesh.faces)
        self._registration_info = {
            "depth_source": "img3d",
            "depth_note": (f"model: {self.model} mesh registered on frame-0 Depth Pro "
                           f"({depth_info.get('depth_note')}); features seeded from its render"),
            "registration_depth_model_id": depth_info.get("depth_model_id"),
        }
        super().initialize(init)          # PnP (uv_ref, triplanar, features) + memory (obj_ref, keyframe 0)
        self._registered = None
        self.startup_mesh = _copy_mesh(self._mesh)
        # The nudge's sigma, cap and reject distance are fractions of this frame-0 diagonal.
        self._nudge_diagonal = float(reference_diagonal(self.startup_mesh))
        self.status = STATUS_OK
        self.run_params.update(status=STATUS_OK, mesh_vertices=len(self._mesh.vertices),
                               mesh_faces=len(self._mesh.faces))
        if self.correction == "nudge":
            self.run_params["nudge_diagonal"] = self._nudge_diagonal

    def _model(self, init: InitData) -> tuple[Mesh, np.ndarray | None, dict]:
        """The registered predicted mesh in C0; depth None, so features use its own render."""
        if self._registered is None:
            raise RuntimeError(f"{self.name}: no registered mesh (initialize builds it first)")
        return self._registered, None, dict(self._registration_info)

    # --- per frame ----------------------------------------------------------------

    def _failed_output(self, frame: np.ndarray) -> WrapOutput:
        shape = np.shape(frame)[:2]
        out = WrapOutput.invalid(*shape, diagnostics={"lost_reason": self.status,
                                                      "img3d_status": self.status}, lost=True)
        # Object mode like the tracked rows; there is no mesh, so the placement is a placeholder.
        out.obj_xyz = np.full((*shape, 3), np.nan)
        out.normals_obj = np.full_like(out.obj_xyz, np.nan)
        out.coord_kind = "obj"
        out.tile_world = _FAILED_TILE_WORLD
        out.tile_origin = np.zeros(3)
        return out

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        if self.status is None:
            raise RuntimeError(f"{self.name}: update before initialize")
        if self.status != STATUS_OK:
            return self._failed_output(frame)
        return super().update(frame, mask, timestamp)

    def _render_output(self, r: RenderOutput, mask: np.ndarray, T: np.ndarray,
                       diag: dict) -> WrapOutput:
        out = super()._render_output(r, mask, T, diag)
        if self._geometry_moved:
            display_reference_coordinates(self._mesh, r, out, diag)
        return out

    # --- the nudge ----------------------------------------------------------------

    def _register_update(self, source, target, max_dist: float) -> RegResult:
        """Translation-only point-to-plane ICP (ruling R15; see ``translation_p2plane_icp``).

        Exp 5's 6-DOF point-to-plane diverges on a smooth predicted mesh (fitness 0 even at
        the exact frame-0 pose, x7-nudge-debug.md section 1); the tracked rotation is kept
        and only the update depth's drift is corrected.
        """
        started = time.perf_counter()
        T, fitness, rmse = translation_p2plane_icp(
            np.asarray(source.points), np.asarray(target.points), np.asarray(target.normals),
            max_dist)
        return RegResult(T, 1.0, fitness, rmse, fitness, np.empty((0, 2), np.intp),
                         (time.perf_counter() - started) * 1e3)

    def _build_depth_keyframe(self, frame_index: int, frame: np.ndarray, mask: np.ndarray,
                              pose: np.ndarray, mesh_snapshot: Mesh) -> DepthKeyframeResult:
        """``fixed``: Exp 5's job. ``nudge``: Exp 5's job plus the snapshot's displacements."""
        if self.correction != "nudge":
            return super()._build_depth_keyframe(frame_index, frame, mask, pose, mesh_snapshot)
        alignment = self._align_update_depth(frame_index, frame, mask, pose, mesh_snapshot)
        base = self._depth_keyframe_from_alignment(alignment, frame_index, frame, mask, pose,
                                                   mesh_snapshot)
        started = time.perf_counter()
        displacements, field_, diag = self._nudge_job(alignment, mask, pose, mesh_snapshot)
        on_extension = np.zeros(len(base.keyframe.points_obj), bool)
        if displacements is not None and base.extension is not None and len(on_extension):
            # The keyframe was described on snapshot + extension; find its extension points.
            combined = Mesh.merged([mesh_snapshot, base.extension])
            key_render = alignment.renderer.render(combined, pose, self._K)
            on_extension = _points_on_faces_from(key_render, base.keyframe.keypoints,
                                                 len(mesh_snapshot.faces))
        diag["n_keyframe_points_on_extension"] = int(on_extension.sum())
        diag["job_nudge_ms"] = (time.perf_counter() - started) * 1e3
        return NudgeKeyframeResult(
            **{f.name: getattr(base, f.name) for f in fields(DepthKeyframeResult)},
            displacements=displacements, n_snapshot=len(mesh_snapshot.vertices),
            displacement_field=field_, nudge_diag=diag, keyframe_on_extension=on_extension)

    def _nudge_job(self, alignment: UpdateDepthAlignment, mask: np.ndarray, pose: np.ndarray,
                   snapshot: Mesh) -> tuple[np.ndarray | None, NudgeField | None, dict]:
        """Displacements of ``snapshot``'s vertices toward the aligned update depth.

        The alignment ``correction`` maps update-depth camera points onto the snapshot
        rendered at ``pose``, so the snapshot sits at ``pose_obs = correction^-1 @ pose`` in
        the update depth's camera. Visible vertices: in front of that camera, inside the
        frame and the mask, and within ``NUDGE_VISIBLE_TOL_FRAC`` of the diagonal of the
        snapshot's depth rendered at ``pose_obs`` at their pixel. Observed point: the update
        depth at the vertex's (nearest) pixel, back-projected and moved into the object frame
        by ``pose_obs^-1 = pose^-1 @ correction`` (as Exp 5 places its extensions). Nearest
        pixel, not bilinear, so no observed point mixes depths across a depth edge; the
        residual is measured along the normal, so the sub-pixel offset hardly matters.
        """
        diagonal = self._nudge_diagonal
        diag = {"fitness": float(alignment.fitness), "skip": None, **alignment.report()}
        reason = _alignment_skip(alignment.fitness, diag)
        if reason is not None:
            diag["skip"] = reason
            return None, None, diag
        correction = np.asarray(alignment.correction, float)
        pose_obs = invert_pose(correction) @ np.asarray(pose, float)
        rendered = (alignment.rendered if np.allclose(correction, np.eye(4), rtol=0, atol=1e-12)
                    else alignment.renderer.render(snapshot, pose_obs, self._K))
        V = snapshot.vertices
        cam = transform(pose_obs, V)
        H, W = mask.shape
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = project(self._K, cam)
        inside = (np.isfinite(uv).all(axis=1) & (cam[:, 2] > 0) & (uv[:, 0] > -0.5)
                  & (uv[:, 0] < W - 0.5) & (uv[:, 1] > -0.5) & (uv[:, 1] < H - 0.5))
        idx = np.flatnonzero(inside)
        px = np.rint(uv[idx]).astype(int)
        rows, cols = px[:, 1], px[:, 0]
        rendered_z = np.asarray(rendered.depth, float)[rows, cols]
        z_obs = np.asarray(alignment.depth, float)[rows, cols]
        visible = np.zeros(len(V), bool)
        observed = np.full_like(V, np.nan)
        with np.errstate(invalid="ignore"):
            visible[idx] = (mask[rows, cols] & rendered.hit[rows, cols]
                            & (np.abs(rendered_z - cam[idx, 2])
                               <= NUDGE_VISIBLE_TOL_FRAC * diagonal))
            ok = visible[idx] & np.isfinite(z_obs) & (z_obs > 0)
        points_cam = unproject(self._K, px[ok].astype(float), z_obs[ok])
        observed[idx[ok]] = transform(invert_pose(pose_obs), points_cam)
        field_, counts = nudge_field(V, _vertex_normals(snapshot), visible, observed, diagonal,
                                     self.nudge_sigma_frac, self.nudge_cap_frac,
                                     self.nudge_reject_frac)
        diag.update(counts)
        if counts["n_measured"] == 0:
            diag["skip"] = "no_measured_vertices"
            return None, None, diag
        if counts["n_rejected"] > NUDGE_MAX_REJECTED_FRAC * counts["n_measured"]:
            diag["skip"] = "mostly_rejected"
            return None, None, diag
        started = time.perf_counter()
        displacements = field_(V)
        diag["field_ms"] = (time.perf_counter() - started) * 1e3
        return displacements, field_, diag

    def _skip_nudge(self, out: WrapOutput, info: dict, reason: str) -> None:
        info["skip"] = reason
        out.events.append(f"nudge_skipped:{reason}")
        out.diagnostics["nudge"] = info

    def _note_slide(self, result: JobResult, out: WrapOutput) -> None:
        """Both variants: an alignment rejected only for sliding leaves an event (it also
        blocks the job's extension)."""
        value = result.value
        if (isinstance(value, DepthKeyframeResult)
                and _alignment_skip(value.fitness, value.alignment) == "slid"):
            out.events.append("alignment_slid")

    def _on_keyframe_too_small(self, result: JobResult, out: WrapOutput) -> None:
        self._note_slide(result, out)
        if self.correction == "nudge":
            info = {"src_frame": int(result.job.src_frame)}
            if isinstance(result.value, NudgeKeyframeResult):
                info.update(result.value.nudge_diag)
                info["job_skip"] = info.get("skip")    # the job's own reason, if it had one
            self._skip_nudge(out, info, "keyframe_too_small")

    def _on_keyframe_added(self, keyframe: Keyframe, result: JobResult, timestamp: float,
                           out: WrapOutput) -> None:
        """Apply the job's nudge. Stale (generation / lost) results never get here: the
        worker adapter discards them with ``async_discarded:<reason>``."""
        super()._on_keyframe_added(keyframe, result, timestamp, out)
        self._note_slide(result, out)
        if self.correction != "nudge":
            return
        value = result.value
        info = {"src_frame": int(result.job.src_frame)}
        if not isinstance(value, NudgeKeyframeResult):
            self._skip_nudge(out, info, "no_nudge_result")
            return
        info.update(value.nudge_diag)
        if value.displacements is None or value.displacement_field is None:
            self._skip_nudge(out, info, info.get("skip") or "no_displacements")
            return
        n = int(value.n_snapshot)
        disp = np.asarray(value.displacements, float)
        if n > len(self._mesh.vertices) or disp.shape != (n, 3):
            info.update(n_snapshot=n, n_mesh=len(self._mesh.vertices))
            self._skip_nudge(out, info, "snapshot_mismatch")
            return
        started = time.perf_counter()
        norms = np.linalg.norm(disp, axis=1)
        n_moved = int((norms > 0).sum())
        vertices = self._mesh.vertices.copy()
        vertices[:n] += disp
        self._mesh = self._mesh.with_vertices(vertices)
        field_ = value.displacement_field
        if len(self.points3d):
            self.points3d = self.points3d + field_(self.points3d)
        on_extension = value.keyframe_on_extension
        for kf in self.keyframes.all():
            if not len(kf.points_obj):
                continue
            moves = field_(kf.points_obj)
            if (kf is value.keyframe and on_extension is not None
                    and len(on_extension) == len(moves)):
                moves[on_extension] = 0.0     # on this job's (un-nudged) extension
            kf.points_obj = kf.points_obj + moves
        if n_moved:
            self._geometry_moved = True
        self._n_nudges += 1
        n0 = len(self.startup_mesh.vertices)
        total = np.linalg.norm(vertices[:n0] - self.startup_mesh.vertices, axis=1)
        diagonal = self._nudge_diagonal
        info.update(
            n_snapshot=n, n_moved=n_moved, n_nudges=self._n_nudges,
            max_disp_frac=float(norms.max(initial=0.0) / diagonal),
            max_total_disp_frac=float(total.max(initial=0.0) / diagonal),
            mesh_stretch=mesh_stretch(self.startup_mesh.vertices, vertices[:n0],
                                      self.startup_mesh.faces))
        info["integration_ms"] = (time.perf_counter() - started) * 1e3
        out.events.append(f"mesh_nudged:{n_moved}")
        out.diagnostics["nudge"] = info

    # --- outputs ------------------------------------------------------------------

    def export_meshes(self, run_dir: Path) -> None:
        """``mesh_startup.npz`` and ``mesh_final.npz`` (vertices, faces, obj_ref) and
        ``mesh_status.json``; on a failed status only ``mesh_status.json``."""
        run_dir = Path(run_dir)
        record = {"method": self.name, "status": self.status, "files": []}
        if self.status == STATUS_OK:
            for name, mesh in (("mesh_startup.npz", self.startup_mesh),
                               ("mesh_final.npz", self._mesh)):
                _save_mesh(run_dir / name, mesh)
                record["files"].append(name)
            record.update(n_startup_vertices=len(self.startup_mesh.vertices),
                          n_final_vertices=len(self._mesh.vertices))
        (run_dir / "mesh_status.json").write_text(json.dumps(record, indent=2))
