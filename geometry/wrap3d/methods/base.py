"""Method interface (spec 5.1). Every wrapping method implements ``WrapMethod``.

The offline runner calls ``initialize`` on frame 0, then ``update`` on every frame
(including frame 0). Privileged inputs (ground-truth depth, mesh, pose) reach a
method only through ``InitData.controls``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ..camera import Intrinsics
from ..texture import Placement

if TYPE_CHECKING:
    from ..depth import DepthResult


@dataclass
class InitData:
    frame: np.ndarray            # H x W x 3 uint8, original
    mask: np.ndarray             # H x W bool
    timestamp: float
    K: Intrinsics | None         # None only for methods with needs_K = False
    placement: Placement
    controls: dict = field(default_factory=dict)   # privileged inputs; empty by default
    depth: DepthResult | None = None   # method's own depth-model output; not privileged


@dataclass
class WrapOutput:
    uv: np.ndarray                       # H x W x 2 float32, unwrapped; NaN where invalid
    valid: np.ndarray                    # H x W bool, subset of the input mask
    obj_xyz: np.ndarray | None = None    # H x W x 3 (3D methods)
    normals_obj: np.ndarray | None = None
    pose: np.ndarray | None = None       # 4 x 4 T_cam_obj (3D methods)
    lost: bool = False
    diagnostics: dict = field(default_factory=dict)

    @classmethod
    def invalid(cls, height: int, width: int, diagnostics: dict | None = None,
                lost: bool = False) -> "WrapOutput":
        return cls(uv=np.full((height, width, 2), np.nan, np.float32),
                   valid=np.zeros((height, width), bool),
                   lost=lost, diagnostics=dict(diagnostics or {}))


class WrapMethod(Protocol):
    name: str
    needs_K: bool

    def initialize(self, init: InitData) -> None: ...

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput: ...


def validate_output(out: WrapOutput, mask: np.ndarray) -> None:
    """Raise ValueError if ``out`` violates the WrapOutput contract for ``mask``."""
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    if out.valid.shape != (h, w):
        raise ValueError(f"valid shape {out.valid.shape} does not match mask {(h, w)}")
    if out.uv.shape != (h, w, 2):
        raise ValueError(f"uv shape {out.uv.shape} does not match mask {(h, w, 2)}")
    outside = out.valid & ~mask
    if outside.any():
        raise ValueError(f"valid pixels outside the input mask: {int(outside.sum())}")
    bad = out.valid & ~np.isfinite(out.uv).all(axis=-1)
    if bad.any():
        raise ValueError(f"non-finite uv at {int(bad.sum())} valid pixels")


class OracleMethod:
    """Test helper: replays ground-truth uv from ``controls["gt_uv_frames"]``.

    ``update`` has no frame index, so it counts its own calls; ``initialize``
    resets the counter, and the first ``update`` (frame 0) uses index 0.
    """

    name = "oracle"
    needs_K = False

    def __init__(self) -> None:
        self._gt_uv_frames = None
        self._t_index = 0

    def initialize(self, init: InitData) -> None:
        self._gt_uv_frames = init.controls["gt_uv_frames"]
        self._t_index = 0

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        mask = np.asarray(mask, bool)
        t = self._t_index
        self._t_index += 1
        uv = np.asarray(self._gt_uv_frames(t), np.float32)
        valid = mask & np.isfinite(uv).all(axis=-1)
        out_uv = np.where(valid[..., None], uv, np.float32(np.nan)).astype(np.float32)
        return WrapOutput(uv=out_uv, valid=valid)
