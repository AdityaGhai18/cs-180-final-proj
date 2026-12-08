import numpy as np
import pytest

from wrap3d.methods.base import InitData, OracleMethod, WrapOutput, validate_output
from wrap3d.texture import Placement


def _init(mask, controls):
    h, w = mask.shape
    return InitData(frame=np.zeros((h, w, 3), np.uint8), mask=mask, timestamp=0.0,
                    K=None, placement=Placement(anchor=(0.0, 0.0), tile_px=10.0),
                    controls=controls)


def test_invalid_output_shapes():
    out = WrapOutput.invalid(5, 7, diagnostics={"why": "x"}, lost=True)
    assert out.uv.shape == (5, 7, 2) and out.uv.dtype == np.float32
    assert np.isnan(out.uv).all()
    assert out.valid.shape == (5, 7) and out.valid.dtype == bool and not out.valid.any()
    assert out.obj_xyz is None and out.normals_obj is None and out.pose is None
    assert out.lost is True and out.diagnostics == {"why": "x"}
    validate_output(out, np.zeros((5, 7), bool))


def test_validate_rejects_valid_outside_mask():
    out = WrapOutput.invalid(4, 4)
    out.valid[1, 1] = True
    out.uv[1, 1] = (0.0, 0.0)
    with pytest.raises(ValueError, match="outside"):
        validate_output(out, np.zeros((4, 4), bool))


def test_validate_rejects_nan_valid():
    mask = np.ones((4, 4), bool)
    out = WrapOutput.invalid(4, 4)
    out.valid[2, 2] = True  # uv still NaN there
    with pytest.raises(ValueError, match="non-finite"):
        validate_output(out, mask)


def test_oracle_empty_mask_returns_invalid():
    uv = np.random.default_rng(0).random((6, 6, 2)).astype(np.float32)
    m = OracleMethod()
    m.initialize(_init(np.ones((6, 6), bool), {"gt_uv_frames": lambda t: uv}))
    empty = np.zeros((6, 6), bool)
    out = m.update(np.zeros((6, 6, 3), np.uint8), empty, 0.0)
    assert out.valid.sum() == 0
    assert np.isnan(out.uv).all()
    validate_output(out, empty)
