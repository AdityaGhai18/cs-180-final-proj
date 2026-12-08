import math

import numpy as np
import pytest

from wrap3d.camera import (
    Intrinsics,
    invert_pose,
    make_pose,
    pixel_grid,
    project,
    rotation_angle_deg,
    transform,
    unproject,
)


def test_project_unproject_roundtrip():
    rng = np.random.default_rng(0)
    K = Intrinsics(600, 610, 319.5, 239.5, 640, 480)
    pts = np.column_stack([rng.uniform(-1, 1, 50), rng.uniform(-1, 1, 50), rng.uniform(1, 5, 50)])
    uv = project(K, pts)
    back = unproject(K, uv, pts[:, 2])
    assert np.abs(back - pts).max() < 1e-9


def test_scale_to():
    K = Intrinsics(600, 600, 319.5, 239.5, 640, 480).scale_to(320, 240)
    assert K.fx == 300
    assert K.cx == pytest.approx(159.5)
    assert (K.width, K.height) == (320, 240)


def test_guess_hfov60():
    K = Intrinsics.guess_hfov60(640, 480)
    assert K.fx == pytest.approx(320 / math.tan(math.radians(30)))
    assert K.fx == K.fy
    assert K.cx == 319.5
    assert K.cy == 239.5
    assert K.source == "guess:hfov60"


def test_perturb():
    K = Intrinsics(600, 600, 319.5, 239.5, 640, 480, source="dataset")
    P = K.perturb(1.2)
    assert P.fx == pytest.approx(720) and P.fy == pytest.approx(720)
    assert P.cx == K.cx
    assert "perturb×1.2" in P.source


def test_json_roundtrip(tmp_path):
    K = Intrinsics(600, 610, 319.5, 239.5, 640, 480, dist=(0.1, -0.2, 0, 0), source="dataset", note="n")
    p = tmp_path / "k.json"
    K.to_json(p)
    assert Intrinsics.from_json(p) == K


def test_invert_pose():
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    T = make_pose(R, [1, 2, 3])
    assert np.allclose(T @ invert_pose(T), np.eye(4))
    pts = np.random.default_rng(1).normal(size=(5, 3))
    assert np.allclose(transform(invert_pose(T), transform(T, pts)), pts)


def test_rotation_angle_deg():
    a = math.radians(30)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    assert rotation_angle_deg(R) == pytest.approx(30)


def test_pixel_grid_order():
    g = pixel_grid(3, 4)
    assert g.shape == (3, 4, 2)
    assert tuple(g[2, 1]) == (1, 2)
