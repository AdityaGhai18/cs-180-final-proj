"""``ff3d_pose``: object pose from a feed-forward 3D model's pre-pass cache (spec 8.9, Task G3).

The model (CUT3R or VGGT) runs beforehand in its own environment and writes a cache
(``wrap3d.prepass``): per-frame ``cam2world`` and the frame-0 ``depth`` at the original frame
size (NaN outside the model's view). This method reads that cache; it is the model's own output,
not a privileged input. Privileged inputs would come only via ``InitData.controls`` and none are
used.

As in ``pnp``, the object frame is the initialization camera frame (``O = C_0``), so the
frame-0 object pose is the identity and ``T_cam_obj(t) = T_{C_t <- C_0}``.

``initialize``:

- Builds Experiment 3's fixed surface: the Depth Pro mesh of ``pnp.build_fixed_surface`` (raw
  ``init.depth`` rescaled to ``init.K``), with persistent frame-0 UV.
- Translation scale ``s = median(Z_depthpro / Z_model)`` over the frame-0 mask eroded by
  ``ERODE_PX`` (the same erosion as the masked model inputs), on pixels where both depths are
  finite and > 0. ``s``, the pixel count and both medians are logged (``run_params`` and frame
  0's ``diagnostics["init"]``). With no such pixel ``s`` is unavailable: every frame after 0 is
  then ``lost`` (``lost_reason = "no_scale"``), never a guessed scale.
- Loads every cached pose through ``wrap3d.ff3d_align.load_cam2world`` (CUT3R's poses as stored;
  VGGT's chunks chained into the frame-0 camera's world).

``update`` (frame index from the source timestamp):

- ``T_cam_obj(t) = inv(cam2world(t)) · cam2world(0)``, with the translation multiplied by ``s``
  (model units to Depth Pro units). The same composition serves both input modes; only the
  assumption behind it differs:

  - ``full``: the model sees the whole scene, so its camera motion is relative to the scene.
    Taking it as the object's motion is valid only for a static object (``run_params``).
  - ``masked`` / ``masked_blur``: the model sees only the object (gray or blurred elsewhere),
    so its apparent camera motion relative to frame 0 is the object's motion relative to the
    camera; that relative transform is taken as the object pose.

- A frame absent from the cache (or with a non-finite pose) is ``lost``; nothing is
  interpolated.
- Rendering and validity follow ``pnp`` (``fixed_render_output`` with projection mapping: hits
  with finite normals in the current mask, the frame-0 1% depth test, uv from frame 0).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from ..render import Open3DRaycastRenderer
from .base import InitData, WrapOutput
from .pnp import build_fixed_surface, fixed_render_output, reference_depth

if TYPE_CHECKING:
    from ..prepass import PrepassCache

MODELS = ("cut3r", "vggt")
INPUT_MODES = ("full", "masked", "masked_blur")
RIGID_TOL = 1e-3          # max |R^T R - I| and |det R - 1| accepted from the pose loader
POSE_COMPOSITION = "T_cam_obj(t) = inv(cam2world(t)) @ cam2world(0); translation x s"
ASSUMPTION = {
    "full": ("full input: the model's camera motion is relative to the whole scene; taking it "
             "as the object's pose is valid only for a static object"),
    "masked": ("masked input (gray 128 background): the model sees only the object, so its "
               "camera motion relative to frame 0 is taken as the object's pose"),
    "masked_blur": ("masked_blur input (sigma-15 blurred background): the model mostly sees the "
                    "object, so its camera motion relative to frame 0 is taken as the object's "
                    "pose"),
}


def _pose_loader(model: str):
    """``(load_cam2world, alignment_info | None, name)``.

    Uses ``wrap3d.ff3d_align`` (Task G2). Until that module lands, CUT3R falls back to reading
    its stored ``cam2world`` (what ``load_cam2world`` returns for CUT3R unchanged); VGGT has no
    fallback, because its chunks must be aligned.
    """
    try:
        from .. import ff3d_align
    except ModuleNotFoundError as e:
        if e.name != "wrap3d.ff3d_align":
            raise
        if model != "cut3r":
            raise RuntimeError(f"{model} poses need wrap3d.ff3d_align (Task G2), which is not "
                               "installed") from None
        return _stored_cam2world, None, "local fallback: stored CUT3R cam2world (ff3d_align absent)"
    return ff3d_align.load_cam2world, ff3d_align.alignment_info, "wrap3d.ff3d_align.load_cam2world"


def _stored_cam2world(cache: PrepassCache) -> dict[int, np.ndarray]:
    """TEMPORARY fallback until wrap3d.ff3d_align lands: each present frame's stored pose."""
    n = cache.n_expected or 0
    return {t: np.asarray(cache.load(t)["cam2world"], np.float64)
            for t in range(n) if cache.has(t)}


def _check_rigid(c2w: dict[int, np.ndarray], where: str) -> None:
    for t, T in c2w.items():
        T = np.asarray(T, np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"{where}: cam2world({t}) has shape {T.shape}, expected (4, 4)")
        if not np.isfinite(T).all():
            continue                                  # reported lost at that frame
        R = T[:3, :3]
        if (np.abs(R.T @ R - np.eye(3)).max() > RIGID_TOL
                or abs(np.linalg.det(R) - 1.0) > RIGID_TOL):
            raise ValueError(f"{where}: cam2world({t}) is not a rigid transform (rotation block "
                             "not orthonormal); the pose loader must return cam2world poses")


def erode_mask(mask: np.ndarray, erode_px: int) -> np.ndarray:
    """The masked-input erosion (``prepass.export_inputs``): 3x3 kernel, ``erode_px`` passes."""
    return cv2.erode(np.asarray(mask, bool).astype(np.uint8), np.ones((3, 3), np.uint8),
                     iterations=erode_px).astype(bool)


def translation_scale(Z_ref: np.ndarray, Z_model: np.ndarray, mask: np.ndarray) -> dict:
    """``s = median(Z_ref / Z_model)`` over ``mask`` where both are finite and > 0.

    Returns ``{"s", "n_px", "n_mask_px", "z_ref_median", "z_model_median"}``; ``s`` is None when
    no pixel qualifies.
    """
    Z_ref, Z_model = np.asarray(Z_ref, np.float64), np.asarray(Z_model, np.float64)
    if Z_model.shape != Z_ref.shape:
        raise ValueError(f"model frame-0 depth {Z_model.shape} does not match the frame "
                         f"{Z_ref.shape}; the cache must store depth at the original frame size")
    with np.errstate(invalid="ignore"):
        ok = (np.asarray(mask, bool) & np.isfinite(Z_ref) & np.isfinite(Z_model)
              & (Z_ref > 0) & (Z_model > 0))
    n = int(ok.sum())
    info = {"n_px": n, "n_mask_px": int(np.asarray(mask, bool).sum()),
            "z_ref_median": float(np.median(Z_ref[ok])) if n else None,
            "z_model_median": float(np.median(Z_model[ok])) if n else None}
    info["s"] = float(np.median(Z_ref[ok] / Z_model[ok])) if n else None
    return info


def relative_pose(c2w_t: np.ndarray, c2w_0: np.ndarray, s: float) -> np.ndarray:
    """``T_{C_t <- C_0}`` in Depth Pro units: ``inv(c2w_t) @ c2w_0`` with translation x ``s``."""
    T = np.linalg.inv(np.asarray(c2w_t, np.float64)) @ np.asarray(c2w_0, np.float64)
    T[:3, 3] *= s
    T[3] = (0.0, 0.0, 0.0, 1.0)
    return T


class FF3DPoseMethod:
    needs_K = True
    device = "cpu"          # this process renders on the CPU; the model's device is in the cache

    def __init__(self, model: Literal["cut3r", "vggt"],
                 input_mode: Literal["full", "masked", "masked_blur"], *,
                 mask_source: str | None = None, cache_root: Path | None = None,
                 erode_px: int | None = None, renderer: Open3DRaycastRenderer | None = None):
        from ..prepass import CACHE_ROOT, ERODE_PX, variant_name   # prepass imports the runner
        if model not in MODELS:
            raise ValueError(f"unknown ff3d model {model!r}; expected {MODELS}")
        if input_mode not in INPUT_MODES:
            raise ValueError(f"unknown input mode {input_mode!r}; expected {INPUT_MODES}")
        self.model, self.input_mode = model, input_mode
        self.name = f"ff3d_{model}_{input_mode}"
        self.variant = variant_name(input_mode, mask_source)
        self.cache_root = Path(cache_root) if cache_root is not None else CACHE_ROOT
        self.erode_px = ERODE_PX if erode_px is None else int(erode_px)
        self.renderer = renderer or Open3DRaycastRenderer()
        self.prepass: PrepassCache | None = None      # set by initialize; read by the runners
        # One dict, updated in place by initialize: run_offline logs it as method_params and
        # rewrites run.json after initialize, so the scale lands there too.
        self.run_params: dict = {
            "model": model, "input_mode": input_mode, "variant": self.variant,
            "mask_source": mask_source, "cache_root": str(self.cache_root),
            "pose_composition": POSE_COMPOSITION, "assumption": ASSUMPTION[input_mode],
            "static_object_only": input_mode == "full", "scale_erode_px": self.erode_px,
            "interpolation": "none: a frame missing from the cache is lost",
        }

    # --- initialization -----------------------------------------------------------

    def initialize(self, init: InitData) -> None:
        from ..prepass import PrepassCache
        if init.K is None:
            raise ValueError(f"{self.name} needs K")
        if init.clip_id is None:
            raise ValueError(f"{self.name} needs init.clip_id to find its pre-pass cache")
        self._init = init
        self._K = init.K
        self._placement = init.placement
        mask0 = np.asarray(init.mask, bool)
        cache = PrepassCache(f"ff3d/{self.model}", init.clip_id, self.variant, root=self.cache_root)
        self.prepass = cache

        depth, depth_info = reference_depth(init, "depthpro")
        self._mesh = build_fixed_surface(init, depth=depth)
        r0 = self.renderer.render(self._mesh, np.eye(4), self._K)
        self._depth0 = np.where(r0.hit & mask0, r0.depth, np.nan)   # pnp's frame-0 visibility

        load, align_info, loader_name = _pose_loader(self.model)
        self._c2w = {int(t): np.asarray(T, np.float64) for t, T in load(cache).items()}
        _check_rigid(self._c2w, str(cache.dir))

        eroded = erode_mask(mask0, self.erode_px)
        if cache.has(0):
            z_model = cache.load(0).get("depth")
            if z_model is None:
                raise ValueError(f"{cache.dir}: frame 0 has no 'depth' for the scale alignment")
            scale = translation_scale(depth, z_model, eroded)
        else:
            scale = {"s": None, "n_px": 0, "n_mask_px": int(eroded.sum()),
                     "z_ref_median": None, "z_model_median": None}
        s = scale["s"]
        self._s = s if s is not None and np.isfinite(s) and s > 0 else None
        self.init_info = {
            **depth_info, "mesh_vertices": len(self._mesh.vertices),
            "mesh_faces": len(self._mesh.faces), "pose_loader": loader_name,
            "scale_s": self._s, "scale": scale,
            "scale_status": "ok" if self._s is not None else (
                "unavailable: frame 0 missing from the cache" if not cache.has(0) else
                "unavailable: no eroded-mask pixel with finite positive depth in both maps"),
            "frame0_mask_fraction_in_view": cache.meta.get("frame0_mask_fraction_in_view"),
            "n_cached_poses": len(self._c2w), "cache_dir": str(cache.dir),
        }
        self.run_params.update(
            scale_s=self._s, scale=scale, scale_status=self.init_info["scale_status"],
            pose_loader=loader_name,
            alignment=align_info(cache) if align_info is not None else None,
            frame0_mask_fraction_in_view=self.init_info["frame0_mask_fraction_in_view"])
        print(f"[{self.name}] {init.clip_id} {self.variant}: scale s = {self._s} "
              f"({scale['n_px']} px of {scale['n_mask_px']} in the eroded frame-0 mask); "
              f"{len(self._c2w)} cached poses via {loader_name}", flush=True)
        if cache.last_attempt_error is not None:
            print(f"[{self.name}] WARNING prepass_last_attempt_failed for {cache.dir}: "
                  f"{cache.last_attempt_error.get('error')}", flush=True)
        self._first = True

    # --- per frame ----------------------------------------------------------------

    def _lost(self, shape, diag: dict, reason: str) -> WrapOutput:
        diag["lost_reason"] = reason
        return WrapOutput.invalid(*shape, diagnostics=diag, lost=True)

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        mask = np.asarray(mask, bool)
        shape = frame.shape[:2]
        t = self._init.frame_index(timestamp)
        timings = {"pose": 0.0, "render": 0.0}
        diag = {"t": t, "cache_frame": t in self._c2w, "lost_reason": None,
                "timings_ms": timings}
        if self.prepass.has_ms(t):
            diag["prepass_ms"] = self.prepass.ms(t)
        if self._first:
            diag["init"] = self.init_info
            self._first = False

        p0 = time.perf_counter()
        if t not in self._c2w:
            return self._lost(shape, diag, "missing_cache_frame")
        if 0 not in self._c2w:
            return self._lost(shape, diag, "missing_cache_frame_0")
        if t != 0 and self._s is None:
            return self._lost(shape, diag, "no_scale")
        T = relative_pose(self._c2w[t], self._c2w[0], self._s if self._s is not None else 1.0)
        timings["pose"] = (time.perf_counter() - p0) * 1e3
        if not np.isfinite(T).all():
            return self._lost(shape, diag, "nonfinite_pose")

        r0 = time.perf_counter()
        r = self.renderer.render(self._mesh, T, self._K)
        timings["render"] = (time.perf_counter() - r0) * 1e3
        out, diag["n_nan_normals"] = fixed_render_output(r, mask, self._K, self._placement,
                                                         self._depth0, "projection")
        out.pose = T
        out.diagnostics = diag
        return out
