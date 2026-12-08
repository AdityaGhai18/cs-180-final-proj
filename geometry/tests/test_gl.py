"""GPU renderer and shading (wrap3d.gl) against the CPU reference path."""
import numpy as np
import pytest

from wrap3d.camera import Intrinsics, make_pose
from wrap3d.mesh import make_cylinder, make_plane
from wrap3d.render import Open3DRaycastRenderer
from wrap3d.texture import composite, numbered_grid, shade, triplanar

gl = pytest.importorskip("wrap3d.gl")
try:
    gl.context()
except Exception as exc:  # no OpenGL 4.1 here
    pytest.skip(f"no OpenGL context: {exc}", allow_module_level=True)

K = Intrinsics(600, 600, 319.5, 239.5, 640, 480)


def _rot(deg_y, deg_x=0.0):
    a, b = np.deg2rad(deg_y), np.deg2rad(deg_x)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Rx @ Ry


@pytest.mark.parametrize("mesh_kind", ["plane", "cylinder"])
@pytest.mark.parametrize("crop", [True, False])
def test_render_matches_raycast(mesh_kind, crop):
    mesh = make_plane(2.0, 1.5, 24) if mesh_kind == "plane" else make_cylinder(0.4, 1.2, 48, 12)
    T = make_pose(_rot(160 if mesh_kind == "plane" else 25, 12), [0.1, -0.05, 3.0])
    a = Open3DRaycastRenderer().render(mesh, T, K)
    b = gl.GLRenderer(crop=crop).render(mesh, T, K)
    assert a.hit.sum() > 2000
    assert (a.hit ^ b.hit).sum() <= 0.002 * a.hit.sum()       # edge tie-breaks only
    both = a.hit & b.hit
    assert np.max(np.abs(a.depth[both] - b.depth[both]) / a.depth[both]) < 1e-4
    same = a.tri_id[both] == b.tri_id[both]
    assert same.mean() > 0.99
    # float32 rasterization: ~5e-5 relative at 3 m
    assert np.max(np.abs(a.obj_xyz[both][same] - b.obj_xyz[both][same])) < 3e-4
    cos = np.sum(a.normal_obj[both][same] * b.normal_obj[both][same], axis=1)
    assert cos.min() > 0.9999
    assert np.max(np.abs(a.normal_cam[both][same] - b.normal_cam[both][same])) < 1e-4
    # weights come from the float32 point: ~1e-4 m error over ~5 cm triangles
    assert np.max(np.abs(a.bary[both][same] - b.bary[both][same])) < 5e-3
    assert not b.hit[~np.isfinite(b.depth) & b.hit].any()
    assert b.depth.dtype == np.float32 and b.tri_id.dtype == np.int32
    assert (b.tri_id[~b.hit] == -1).all() and np.isnan(b.obj_xyz[~b.hit]).all()


def test_render_attributes_and_offscreen():
    mesh = make_plane(2.0, 1.5, 8)
    mesh.attributes["uv_ref"] = mesh.vertices[:, :2].copy()
    T = make_pose(_rot(180), [0, 0, 3.0])
    a = Open3DRaycastRenderer().render(mesh, T, K, attributes=["uv_ref"])
    b = gl.GLRenderer().render(mesh, T, K, attributes=["uv_ref"])
    both = a.hit & b.hit
    assert np.max(np.abs(a.attrs["uv_ref"][both] - b.attrs["uv_ref"][both])) < 1e-4
    behind = gl.GLRenderer().render(mesh, make_pose(np.eye(3), [0, 0, -3.0]), K)
    assert not behind.hit.any()


def test_shade_and_composite_matches_cpu():
    rng = np.random.default_rng(0)
    frame = (rng.random((K.height, K.width, 3)) * 255).astype(np.uint8)
    mesh = make_cylinder(0.4, 1.2, 48, 12)
    r = Open3DRaycastRenderer().render(mesh, make_pose(_rot(25, 12), [0.1, -0.05, 3.0]), K)
    valid = r.hit
    coord = np.where(valid[..., None], r.obj_xyz / 0.3, np.nan)
    normals = np.where(valid[..., None], r.normal_obj, 0.0)
    tex = numbered_grid()
    ref = composite(frame, shade(triplanar(tex, coord, normals), frame, valid), valid)
    out, r_ms, c_ms = gl.gl_shade_and_composite(tex, frame, valid, coord, valid, normals)
    assert np.array_equal(out[~valid], frame[~valid])
    diff = np.abs(out.astype(int) - ref.astype(int)).max(-1)[valid]
    assert diff.max() <= 2 and diff.mean() < 1.0
    assert r_ms is not None and c_ms is not None


def test_make_renderer_flag(monkeypatch):
    monkeypatch.delenv("WRAP3D_GPU", raising=False)
    assert isinstance(gl.make_renderer(), Open3DRaycastRenderer)
    monkeypatch.setenv("WRAP3D_GPU", "1")
    assert gl.make_renderer() is gl.make_renderer()
    assert isinstance(gl.make_renderer(), gl.GLRenderer)
