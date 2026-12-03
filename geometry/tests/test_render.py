import time

import numpy as np
import pytest

from wrap3d.camera import Intrinsics, invert_pose, make_pose, pixel_grid, transform, unproject
from wrap3d.mesh import Mesh, make_cylinder, make_plane
from wrap3d.render import Open3DRaycastRenderer, RenderOutput

K = Intrinsics(600, 600, 319.5, 239.5, 640, 480)


def _ray_dirs(K):
    uv = pixel_grid(K.height, K.width).reshape(-1, 2)
    return unproject(K, uv, np.ones(len(uv))).reshape(K.height, K.width, 3)


def test_plane_exact():
    mesh = make_plane(8.0, 6.0, 16)  # normal +z; camera looks along +z
    # plane at z = 2 in the camera frame, normal facing the camera (flip about y)
    R = np.diag([-1.0, 1.0, -1.0])
    T = make_pose(R, [0, 0, 2.0])
    out = Open3DRaycastRenderer().render(mesh, T, K)
    assert isinstance(out, RenderOutput)
    assert out.hit.sum() > 1000
    assert np.max(np.abs(out.depth[out.hit] - 2.0)) / 2.0 < 1e-5
    uv = pixel_grid(K.height, K.width)[out.hit]
    expected = transform(invert_pose(T), unproject(K, uv, np.full(len(uv), 2.0)))
    assert np.max(np.abs(out.obj_xyz[out.hit] - expected)) < 1e-5 * 2.0
    assert out.depth.dtype == np.float32 and out.tri_id.dtype == np.int32
    assert (out.tri_id[~out.hit] == -1).all()
    assert out.ms > 0


def test_cylinder_surface_and_normals():
    r, n_theta = 1.0, 128
    mesh = make_cylinder(r, 2.0, n_theta, 16)
    T = make_pose(np.eye(3), [0, 0, 4.0])
    out = Open3DRaycastRenderer().render(mesh, T, K)
    h = out.hit
    assert h.sum() > 1000
    p = out.obj_xyz[h]
    # vertices lie on the circle; interior hit points lie on a chord (sagitta)
    # so the radial error is bounded by the tessellation, not float precision.
    # Barycentric points of the float64 triangle are on the chord plane:
    sag = r * (1 - np.cos(np.pi / n_theta))
    rad = np.hypot(p[:, 0], p[:, 2])
    assert np.all(rad <= r + 1e-6 * r) and np.all(rad >= r - sag - 1e-6 * r)
    # Face normals are radial at the face centre; deviation at any hit point
    # is at most half a facet (360/n_theta/2 degrees).
    n = out.normal_obj[h]
    radial = np.stack([p[:, 0], np.zeros(len(p)), p[:, 2]], axis=1)
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(np.sum(n * radial, axis=1), -1, 1)))
    assert ang.max() < 360.0 / n_theta
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-9)
    # normals face the camera
    d = _ray_dirs(K)[h]
    assert np.all(np.sum(out.normal_cam[h] * d, axis=1) < 0)


def test_attribute_interpolation():
    mesh = make_cylinder(1.0, 2.0, 64, 8)
    mesh.attributes["pos"] = mesh.vertices.copy()
    T = make_pose(np.eye(3), [0, 0, 4.0])
    out = Open3DRaycastRenderer().render(mesh, T, K, attributes=["pos"])
    h = out.hit
    assert out.attrs["pos"].shape == (K.height, K.width, 3)
    assert np.max(np.abs(out.attrs["pos"][h] - out.obj_xyz[h])) < 1e-6
    assert np.isnan(out.attrs["pos"][~h]).all()
    assert Open3DRaycastRenderer().render(mesh, T, K).attrs == {}


def test_barycentric_convention():
    # bary = (1-u-v, u, v) for (v0, v1, v2): check against a direct solve
    mesh = make_plane(4.0, 4.0, 4)
    T = make_pose(np.diag([-1.0, 1.0, -1.0]), [0.1, 0.2, 3.0])
    out = Open3DRaycastRenderer().render(mesh, T, K)
    h = out.hit
    tri = mesh.vertices[mesh.faces[out.tri_id[h]]]  # (N,3,3)
    b = out.bary[h]
    w = np.concatenate([1 - b.sum(1, keepdims=True), b], axis=1)
    np.testing.assert_allclose(np.einsum("nk,nkc->nc", w, tri), out.obj_xyz[h], atol=1e-9)
    assert (w > -1e-6).all()


def test_camera_vs_object_motion():
    mesh = make_cylinder(1.0, 2.0, 64, 8)
    th = 0.3
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    T = make_pose(R, [0.2, -0.1, 4.0])
    a = Open3DRaycastRenderer().render(mesh, T, K)
    moved = Mesh(transform(T, mesh.vertices), mesh.faces)
    b = Open3DRaycastRenderer().render(moved, np.eye(4), K)
    assert (a.hit == b.hit).mean() > 0.9995
    both = a.hit & b.hit
    assert np.max(np.abs(a.depth[both] - b.depth[both])) < 1e-4
    assert np.max(np.abs(transform(T, a.obj_xyz[both].reshape(-1, 3)) - b.obj_xyz[both])) < 1e-4


def test_miss_is_nan():
    mesh = make_plane(1.0, 1.0, 4)
    T = make_pose(np.diag([-1.0, 1.0, -1.0]), [100.0, 0, 2.0])
    out = Open3DRaycastRenderer().render(mesh, T, K)
    assert not out.hit.any()
    assert np.isnan(out.depth).all()
    assert (out.tri_id == -1).all()


def test_scene_cache_reused():
    r = Open3DRaycastRenderer()
    mesh = make_plane(2.0, 2.0, 4)
    T = make_pose(np.diag([-1.0, 1.0, -1.0]), [0, 0, 2.0])
    r.render(mesh, T, K)
    r.render(mesh, T, K)
    assert r._builds == 1
    r.render(make_plane(2.0, 2.0, 4), T, K)
    assert r._builds == 2


def test_cache_eviction():
    r = Open3DRaycastRenderer(cache_size=1)
    a, b = make_plane(2.0, 2.0, 2), make_plane(2.0, 2.0, 2)
    T = make_pose(np.diag([-1.0, 1.0, -1.0]), [0, 0, 2.0])
    for m in (a, b, a):
        r.render(m, T, K)
    assert r._builds == 3


@pytest.mark.slow
def test_benchmark():
    mesh = make_cylinder(1.0, 2.0, 500, 50)  # 50k triangles
    assert 45_000 < len(mesh.faces) < 55_000
    T = make_pose(np.eye(3), [0, 0, 4.0])
    r = Open3DRaycastRenderer()
    r.render(mesh, T, K)  # build scene
    ms = [r.render(mesh, T, K).ms for _ in range(10)]
    print(f"\nRenderer timing: {len(mesh.faces)} tris, 640x480, median {np.median(ms):.1f} ms")
