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

``correction``: ``fixed`` never reshapes the mesh (Exp 5's depth-keyframe job still runs and
may append surface extensions after the predicted vertices). ``nudge`` (Task X5) moves
vertices in a background job and sets ``_geometry_moved``; from then on displayed
``obj_xyz`` and ``normals_obj`` are interpolated from ``obj_ref``
(``memory.display_reference_coordinates``), so texture coordinates never move.

``run_params`` (logged by the runner as ``method_params``; one dict, updated in place) holds
the status, the build failure detail, the ``FitResult`` fields, ``build_ms`` / ``peak_mem_mb``
from the cache meta, ``registration_ms``, ``n_faces_raw``, ``decimated`` and
``pose_convention``. ``startup_mesh`` is the registered mesh in C0 (with ``uv_ref`` and
``obj_ref``); ``export_meshes`` writes it and the final mesh.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np

from ..camera import transform
from ..img3d_register import register_prediction
from ..mesh import Mesh
from ..render import RenderOutput
from .base import InitData, WrapOutput
from .memory import MemoryMethod, display_reference_coordinates
from .pnp import reference_depth
from .schedules import FROZEN_TRIGGER_PARAMETERS

MODELS = ("sam3d", "sf3d")
CORRECTIONS = ("fixed", "nudge")
STATUS_OK = "ok"
FAILED_FIT = "failed (fit)"
# Object-mode placeholders for the all-lost output of a failed run (no mesh, so no placement).
_FAILED_TILE_WORLD = 1.0


def _copy_mesh(mesh: Mesh) -> Mesh:
    return Mesh(mesh.vertices.copy(), mesh.faces.copy(),
                {k: np.array(v, copy=True) for k, v in mesh.attributes.items()})


def _save_mesh(path: Path, mesh: Mesh) -> None:
    np.savez(path, vertices=mesh.vertices, faces=mesh.faces,
             obj_ref=np.asarray(mesh.attributes["obj_ref"], float))


class Img3DMethod(MemoryMethod):
    """Keyframe PnP on an image-to-3D mesh registered to frame 0 (see the module docstring)."""

    def __init__(self, model: Literal["sam3d", "sf3d"], correction: Literal["fixed", "nudge"],
                 mask_source: str, cache_root: Path | None = None, **memory_kwargs):
        # img3d_cache imports wrap3d.prepass, which imports the runner (which imports the
        # methods), so it is imported here; None means CACHE_ROOT_IMG3D.
        from ..img3d_cache import CACHE_ROOT_IMG3D
        if model not in MODELS:
            raise ValueError(f"model {model!r} not in {MODELS}")
        if correction not in CORRECTIONS:
            raise ValueError(f"correction {correction!r} not in {CORRECTIONS}")
        if correction == "nudge":
            raise NotImplementedError("the nudge correction is Exp 10 Task X5")
        depth_source = memory_kwargs.pop("depth_source", "depthpro")
        if depth_source != "depthpro":
            # The model is the predicted mesh; Depth Pro is only the registration target.
            raise ValueError(f"Img3DMethod registers on Depth Pro; depth_source {depth_source!r} "
                             "is not supported")
        super().__init__("keyframes", schedule="triggered",
                         trigger_parameters=dict(FROZEN_TRIGGER_PARAMETERS), **memory_kwargs)
        self.name = f"img3d_{model}_{correction}"
        self.model, self.correction = model, correction
        self.mask_source = mask_source
        self.cache_root = Path(cache_root) if cache_root is not None else CACHE_ROOT_IMG3D
        self.status: str | None = None
        self.startup_mesh: Mesh | None = None
        self._mesh: Mesh | None = None
        self._registered: Mesh | None = None
        self._geometry_moved = False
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
        )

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
        fit = register_prediction(pred.mesh, pred.pose, depth0, np.asarray(init.mask, bool), init.K)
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
        self.status = STATUS_OK
        self.run_params.update(status=STATUS_OK, mesh_vertices=len(self._mesh.vertices),
                               mesh_faces=len(self._mesh.faces))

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
