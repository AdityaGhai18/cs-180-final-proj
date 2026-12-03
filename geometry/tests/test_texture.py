import numpy as np
import pytest

from wrap3d.camera import Intrinsics, pixel_grid, unproject
from wrap3d.texture import (Placement, checkerboard, composite, lookup,
                            numbered_grid, shade, triplanar)


def _rect_mask():
    m = np.zeros((60, 80), bool)
    m[20:40, 10:50] = True
    return m


def test_placement_from_mask():
    p = Placement.from_mask(_rect_mask())
    assert p.anchor == pytest.approx((29.5, 29.5))
    assert p.tile_px == pytest.approx(np.hypot(39, 19) / 4)
    assert p.repeats == 4
    with pytest.raises(ValueError, match="empty"):
        Placement.from_mask(np.zeros((5, 5), bool))


def test_anchor_maps_to_origin():
    p = Placement.from_mask(_rect_mask())
    uv = p.uv_of_pixels(np.array([[29.5, 29.5], [29.5 + p.tile_px, 29.5]]))
    np.testing.assert_allclose(uv, [[0, 0], [1, 0]], atol=1e-12)


def test_uv_from_points_matches_pixels():
    K = Intrinsics(fx=500, fy=480, cx=40, cy=30, width=80, height=60)
    p = Placement.from_mask(_rect_mask())
    pix = pixel_grid(60, 80).reshape(-1, 2).astype(float)
    P = unproject(K, pix, np.full(len(pix), 3.0))
    np.testing.assert_allclose(p.uv_from_points(K, P), p.uv_of_pixels(pix), atol=1e-6)


def test_lookup_wraps_continuously():
    # smooth periodic texture: gradient per unit u is at most 2*pi*127.5/255 ~ pi
    x = np.arange(64)
    row = (127.5 + 127.5 * np.cos(2 * np.pi * (x + 0.5) / 64)).round().astype(np.uint8)
    tex = np.tile(row[None, :, None], (64, 1, 3))
    uv2 = np.random.default_rng(0).uniform(-2, 2, (5, 7, 2))
    np.testing.assert_allclose(lookup(tex, uv2 + [3, -2]), lookup(tex, uv2), atol=1e-4)
    # continuity across the seam: 0.999 vs 1.001 differ by < gradient bound * 0.002
    s = lookup(tex, np.array([[[0.999, 0.5], [1.001, 0.5]]]))
    assert np.abs(s[0, 0] - s[0, 1]).max() < 0.002 * np.pi * 1.05 + 2 / 255


def test_lookup_nan_is_zero():
    tex = np.full((8, 8, 3), 200, np.uint8)
    uv = np.array([[[np.nan, 0.2], [0.2, np.inf], [0.3, 0.3]]])
    out = lookup(tex, uv)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out[0, :2], 0)
    np.testing.assert_allclose(out[0, 2], 200 / 255, atol=1e-6)


def test_triplanar_axis_aligned():
    tex = np.random.default_rng(1).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    q = np.random.default_rng(2).uniform(-1, 1, (4, 5, 3))
    n = np.zeros((4, 5, 3))
    n[..., 2] = 1
    np.testing.assert_array_equal(triplanar(tex, q, n), lookup(tex, q[..., [0, 1]]))
    n = np.zeros((4, 5, 3))
    n[..., 0] = -1
    np.testing.assert_array_equal(triplanar(tex, q, n), lookup(tex, q[..., [1, 2]]))


def test_shade_identity_on_flat_luma():
    rng = np.random.default_rng(3)
    layer = rng.uniform(0, 1, (10, 10, 3)).astype(np.float32)
    frame = np.full((10, 10, 3), 128, np.uint8)
    mask = np.ones((10, 10), bool)
    np.testing.assert_allclose(shade(layer, frame, mask), layer, atol=1e-6)


def test_composite_preserves_outside():
    rng = np.random.default_rng(4)
    frame = rng.integers(0, 255, (20, 20, 3), dtype=np.uint8)
    shaded = rng.uniform(0, 1, (20, 20, 3)).astype(np.float32)
    valid = np.zeros((20, 20), bool)
    valid[5:12, 5:12] = True
    out = composite(frame, shaded, valid)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out[~valid], frame[~valid])
    np.testing.assert_array_equal(out[valid], (shaded[valid] * 255).astype(np.uint8))


def test_numbered_grid_shape():
    g = numbered_grid()
    assert g.shape == (512, 512, 3) and g.dtype == np.uint8
    assert len(np.unique(g.reshape(-1, 3), axis=0)) > 1
    c = checkerboard(64, 8)
    assert c.shape == (64, 64, 3) and c.dtype == np.uint8
    assert c[0, 0, 0] != c[0, 8, 0]


def test_placement_from_one_pixel_mask_raises():
    # Final review item 9: a one-pixel mask has zero extent, so tile_px would be 0.
    mask = np.zeros((10, 10), bool)
    mask[4, 6] = True
    with pytest.raises(ValueError, match="tile_px"):
        Placement.from_mask(mask)
