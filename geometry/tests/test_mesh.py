import numpy as np
import pytest
from scipy.spatial import cKDTree

from wrap3d.camera import Intrinsics
from wrap3d.mesh import (
    Mesh,
    make_asymmetric,
    make_cylinder,
    make_plane,
    mesh_from_depth,
)

K = Intrinsics.guess_hfov60(64, 48)


def _block(depth_value=2.0, shape=(48, 64), r0=10, r1=30, c0=20, c1=40):
    depth = np.full(shape, depth_value, dtype=float)
    mask = np.zeros(shape, dtype=bool)
    mask[r0:r1, c0:c1] = True
    return depth, mask


def _face_normals(m):
    v = m.vertices[m.faces]
    return np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])


def test_mesh_from_depth_plane():
    depth, mask = _block()
    m = mesh_from_depth(depth, mask, K, erode_px=1)
    assert m.vertices.shape == (324, 3)
    assert m.faces.shape == (2 * 17 * 17, 3)
    assert m.faces.dtype == np.int32
    assert np.allclose(m.vertices[:, 2], 2.0)
    px = m.attributes["pixel"]
    assert px.shape == (324, 2)
    assert px[:, 0].min() == 21 and px[:, 0].max() == 38  # u = column
    assert px[:, 1].min() == 11 and px[:, 1].max() == 28  # v = row
    # faces point toward the camera (-z in OpenCV axes)
    assert np.all(_face_normals(m)[:, 2] < 0)


def test_drops_depth_jump():
    depth, mask = _block()
    depth[:, 30:] = 3.0
    m = mesh_from_depth(depth, mask, K, erode_px=1)
    u = m.attributes["pixel"][:, 0][m.faces]
    assert len(m.faces) > 0
    assert not np.any((u.min(axis=1) < 30) & (u.max(axis=1) >= 30))


def test_drops_nonfinite_depth():
    depth, mask = _block()
    depth[15, 25] = np.nan
    depth[20, 30] = 0.0
    depth[25, 35] = -1.0
    m = mesh_from_depth(depth, mask, K, erode_px=1)
    assert np.all(np.isfinite(m.vertices))
    assert np.all(m.vertices[:, 2] > 0)
    px = {tuple(p) for p in m.attributes["pixel"].astype(int)}
    for bad in [(25, 15), (30, 20), (35, 25)]:
        assert bad not in px
    # empty mask does not raise
    e = mesh_from_depth(depth, np.zeros_like(mask), K)
    assert e.vertices.shape == (0, 3) and e.faces.shape == (0, 3)


def test_stride():
    depth, mask = _block(r0=5, r1=45, c0=5, c1=60)
    full = mesh_from_depth(depth, mask, K, stride=1)
    sub = mesh_from_depth(depth, mask, K, stride=2)
    ratio = len(sub.faces) / len(full.faces)
    assert 0.15 < ratio < 0.35


def test_asymmetric_has_no_symmetry():
    m = make_asymmetric()
    v = m.vertices
    ev = np.sort(np.linalg.eigvalsh(np.cov(v.T)))
    assert ev[1] / ev[0] > 1.05 and ev[2] / ev[1] > 1.05 and ev[2] / ev[0] > 1.05
    tree = cKDTree(v)
    for axis in range(3):
        mirrored = v.copy()
        mirrored[:, axis] *= -1
        d, _ = tree.query(mirrored)
        assert d.mean() > 2e-3, f"mirror-symmetric about axis {axis}"
    assert v[:, 0].min() >= -0.08 - 1e-12
    assert m.attributes["uv_mesh"].shape == (len(v), 2)
    assert np.all(np.isfinite(m.attributes["uv_mesh"]))
    # outward orientation
    centers = v[m.faces].mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", _face_normals(m), centers) > 0)


def test_cylinder_vertices_on_surface():
    m = make_cylinder(0.05, 0.2)
    v = m.vertices
    assert np.allclose(v[:, 0] ** 2 + v[:, 2] ** 2, 0.05**2)
    assert np.isclose(v[:, 1].min(), -0.1) and np.isclose(v[:, 1].max(), 0.1)
    assert m.attributes["uv_mesh"].shape == (len(v), 2)
    centers = m.vertices[m.faces].mean(axis=1)
    radial = np.stack([centers[:, 0], np.zeros(len(centers)), centers[:, 2]], axis=1)
    assert np.all(np.einsum("ij,ij->i", _face_normals(m), radial) > 0)


def test_plane():
    m = make_plane(0.4, 0.2, n=8)
    assert np.allclose(m.vertices[:, 2], 0)
    assert np.allclose(m.vertices.mean(axis=0), 0)
    assert np.all(_face_normals(m)[:, 2] > 0)
    uv = m.attributes["uv_mesh"]
    assert np.allclose(uv, m.vertices[:, :2] / 0.4)


def test_merged():
    a = make_plane(1, 1, n=2)
    b = make_cylinder(0.1, 0.2, n_theta=8, n_h=2)
    a.attributes["only_a"] = np.ones(len(a.vertices))
    m = Mesh.merged([a, b])
    assert len(m.vertices) == len(a.vertices) + len(b.vertices)
    assert len(m.faces) == len(a.faces) + len(b.faces)
    assert np.array_equal(m.faces[len(a.faces):], b.faces + len(a.vertices))
    assert np.all(np.isnan(m.attributes["only_a"][len(a.vertices):]))
    assert m.attributes["uv_mesh"].shape == (len(m.vertices), 2)
    assert len({m.uid, a.uid, b.uid}) == 3
    with pytest.raises(AttributeError):
        m.uid = "x"
