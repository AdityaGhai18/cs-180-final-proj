"""Method interface (spec 5.1). Every wrapping method implements ``WrapMethod``.

The offline runner calls ``initialize`` on frame 0, then ``update`` on every frame
(including frame 0). Privileged inputs (ground-truth depth, mesh, pose) reach a
method only through ``InitData.controls``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from ..camera import Intrinsics
from ..texture import Placement

if TYPE_CHECKING:
    from ..depth import DepthResult, FrameDepthProvider


@dataclass
class InitData:
    frame: np.ndarray            # H x W x 3 uint8, original
    mask: np.ndarray             # H x W bool
    timestamp: float
    K: Intrinsics | None         # None only for methods with needs_K = False
    placement: Placement
    controls: dict = field(default_factory=dict)   # privileged inputs; empty by default
    depth: DepthResult | None = None   # method's own depth-model output; not privileged
    clip_id: str | None = None
    _frame_indices: dict[float, int] | None = field(default=None, repr=False)
    # per-frame depth, ``frame_depth(source, t)``, in frame-0 Depth Pro units at ``K``;
    # not privileged (no ground truth reachable); None when the run has no ``K``
    frame_depth: FrameDepthProvider | None = field(default=None, repr=False)

    def frame_index(self, timestamp: float) -> int:
        """Source clip index for an update timestamp supplied by the runner."""
        if self._frame_indices is None:
            raise ValueError("source timestamp lookup is unavailable for this InitData")
        try:
            return self._frame_indices[float(timestamp)]
        except KeyError:
            raise ValueError(f"{self.clip_id}: unknown source timestamp {timestamp!r}") from None


@dataclass
class WrapOutput:
    uv: np.ndarray                       # H x W x 2 float32, unwrapped; may be NaN in object mode
    valid: np.ndarray                    # H x W bool, subset of the input mask if supplied
    obj_xyz: np.ndarray | None = None    # H x W x 3 (3D methods)
    normals_obj: np.ndarray | None = None
    pose: np.ndarray | None = None       # 4 x 4 T_cam_obj (3D methods)
    lost: bool = False
    diagnostics: dict = field(default_factory=dict)
    silhouette: np.ndarray | None = None  # H x W bool model coverage before masking
    coord_kind: Literal["uv", "obj"] = "uv"
    tile_world: float | None = None        # length of a tile in object space
    tile_origin: np.ndarray | None = None  # frame-0 centroid in object coordinates
    events: list[str] = field(default_factory=list)
    aux: dict = field(default_factory=dict)  # per-frame data excluded from logs

    @classmethod
    def invalid(cls, height: int, width: int, diagnostics: dict | None = None,
                lost: bool = False) -> "WrapOutput":
        return cls(uv=np.full((height, width, 2), np.nan, np.float32),
                   valid=np.zeros((height, width), bool),
                   lost=lost, diagnostics=dict(diagnostics or {}))


class WrapMethod(Protocol):
    name: str
    needs_K: bool
    supports_maskless: bool = False

    def initialize(self, init: InitData) -> None: ...

    def update(self, frame: np.ndarray, mask: np.ndarray | None, timestamp: float) -> WrapOutput: ...


def coord_map(out: WrapOutput) -> np.ndarray:
    """Texture coordinates for slip and dense errors, in units of tiles."""
    if out.coord_kind == "obj":
        return out.obj_xyz / out.tile_world
    return out.uv


def validate_output(out: WrapOutput, mask: np.ndarray | None, *,
                    frame_shape: tuple[int, int] | None = None) -> None:
    """Validate against the input mask or, for a maskless update, the frame shape."""
    if mask is not None:
        mask = np.asarray(mask, bool)
        h, w = mask.shape
        expected = "mask"
    else:
        h, w = frame_shape if frame_shape is not None else out.valid.shape
        expected = "frame"
    if out.valid.shape != (h, w):
        raise ValueError(f"valid shape {out.valid.shape} does not match {expected} {(h, w)}")
    if out.uv.shape != (h, w, 2):
        raise ValueError(f"uv shape {out.uv.shape} does not match {expected} {(h, w, 2)}")
    if out.silhouette is not None and np.shape(out.silhouette) != (h, w):
        raise ValueError(f"silhouette shape {np.shape(out.silhouette)} does not match {expected} {(h, w)}")
    if mask is not None:
        outside = out.valid & ~mask
        if outside.any():
            raise ValueError(f"valid pixels outside the input mask: {int(outside.sum())}")
    elif out.silhouette is not None:
        outside = out.valid & ~np.asarray(out.silhouette, bool)
        if outside.any():
            raise ValueError(f"valid pixels outside the silhouette: {int(outside.sum())}")
    if out.coord_kind == "uv":
        bad = out.valid & ~np.isfinite(out.uv).all(axis=-1)
        if bad.any():
            raise ValueError(f"non-finite uv at {int(bad.sum())} valid pixels")
        return
    if out.coord_kind != "obj":
        raise ValueError(f"unknown coord_kind {out.coord_kind!r}")
    if (out.tile_world is None or not np.isscalar(out.tile_world)
            or not np.isfinite(out.tile_world) or out.tile_world <= 0):
        raise ValueError("tile_world must be finite and positive in object mode")
    origin = np.asarray(out.tile_origin)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("tile_origin must be a finite 3-vector in object mode")
    for name, values in (("obj_xyz", out.obj_xyz), ("normals_obj", out.normals_obj)):
        if np.shape(values) != (h, w, 3):
            raise ValueError(f"{name} must have shape {(h, w, 3)} in object mode")
        bad = out.valid & ~np.isfinite(values).all(axis=-1)
        if bad.any():
            raise ValueError(f"non-finite {name} at {int(bad.sum())} valid pixels")


class OracleMethod:
    """Test helper: replays ground-truth uv from ``controls["gt_uv_frames"]``.

    Runner initialization supplies the source index lookup. Direct legacy
    initialization uses a call count starting at 0.
    """

    name = "oracle"
    needs_K = False

    def __init__(self) -> None:
        self._init = None
        self._t_index = 0

    def initialize(self, init: InitData) -> None:
        self._init = init
        self._gt_uv_frames = init.controls["gt_uv_frames"]
        self._t_index = 0

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        mask = np.asarray(mask, bool)
        if self._init._frame_indices is None:
            t = self._t_index
            self._t_index += 1
        else:
            t = self._init.frame_index(timestamp)
        uv = np.asarray(self._gt_uv_frames(t), np.float32)
        valid = mask & np.isfinite(uv).all(axis=-1)
        out_uv = np.where(valid[..., None], uv, np.float32(np.nan)).astype(np.float32)
        return WrapOutput(uv=out_uv, valid=valid)
