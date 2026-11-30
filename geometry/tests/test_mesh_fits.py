import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wrap3d.mesh import fit_cylinder, fit_ellipsoid, fit_plane

N_TOTAL = 2000
N_OUT = N_TOTAL // 5  # 20% outliers


def _angle_deg(a, b):
    c = abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return np.degrees(np.arccos(min(c, 1.0)))


def _with_outliers(rng, pts):
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return np.concatenate([pts, rng.uniform(lo, hi, (N_OUT, 3))], axis=0)


def _face_normals(m):
    v = m.vertices[m.faces]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True), v.mean(axis=1)


def test_fit_plane():
    rng = np.random.default_rng(1)
    R = Rotation.from_rotvec([0.3, -0.2, 0.1]).as_matrix()
    n_true = R[:, 2] * -1  # faces -z, i.e. towards a camera at the origin
    origin = np.array([0.1, -0.2, 2.0])
    st = rng.uniform(-0.5, 0.5, (N_TOTAL - N_OUT, 2))
    pts = origin + st[:, :1] * R[:, 0] + st[:, 1:] * R[:, 1] + rng.normal(0, 0.01, (len(st), 1)) * n_true
    fit = fit_plane(_with_outliers(rng, pts), seed=0)
    assert _angle_deg(fit.normal, n_true) < 1.0
    # normal points towards the camera at the origin
    assert fit.normal @ n_true > 0 and fit.d > 0
    assert fit.inliers.dtype == bool and fit.inliers.sum() > 0.7 * (N_TOTAL - N_OUT)

    mesh = fit.to_mesh(pts)
    fn, _ = _face_normals(mesh)
    assert np.all(fn @ fit.normal > 0.99)
    assert "uv_mesh" in mesh.attributes and len(mesh.attributes["uv_mesh"]) == len(mesh.vertices)
    # clipped to the in-plane bounding box of the observed (inlier) points
    e1 = mesh.vertices[1] - mesh.vertices[0]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(fit.normal, e1)
    for e in (e1, e2):
        s_mesh, s_obs = mesh.vertices @ e, pts @ e
        assert s_mesh.min() >= s_obs.min() - 1e-6 and s_mesh.max() <= s_obs.max() + 1e-6
        assert s_mesh.max() - s_mesh.min() > 0.9 * (s_obs.max() - s_obs.min())


def test_fit_cylinder():
    rng = np.random.default_rng(2)
    radius, height = 0.3, 1.0
    R = Rotation.from_rotvec([0.4, 0.1, -0.3]).as_matrix()
    axis_true = R[:, 1]
    centre = np.array([0.05, 0.1, 2.5])
    theta = rng.uniform(0, 1.5 * np.pi, N_TOTAL - N_OUT)  # a 270 degree arc
    t = rng.uniform(-height / 2, height / 2, len(theta))
    local = np.stack([radius * np.cos(theta), t, radius * np.sin(theta)], axis=1)
    pts = centre + local @ R.T + rng.normal(0, 0.01 * height, (len(theta), 3))
    fit = fit_cylinder(_with_outliers(rng, pts), seed=0)
    assert abs(fit.radius - radius) / radius < 0.02
    assert _angle_deg(fit.axis, axis_true) < 2.0

    mesh = fit.to_mesh(pts)
    fn, fc = _face_normals(mesh)
    radial = fc - fit.point
    radial -= np.outer(radial @ fit.axis, fit.axis)
    assert np.all(np.einsum("ij,ij->i", fn, radial) > 0)  # outward normals
    assert "uv_mesh" in mesh.attributes and len(mesh.attributes["uv_mesh"]) == len(mesh.vertices)
    # clipped: axial extent of the observed points, and the unobserved 90 degree gap left open
    loc = (mesh.vertices - centre) @ R
    assert loc[:, 1].min() > -height / 2 - 0.03 and loc[:, 1].max() < height / 2 + 0.03
    ang = np.mod(np.arctan2(loc[:, 2], loc[:, 0]), 2 * np.pi)
    assert not np.any((ang > 1.5 * np.pi + 0.2) & (ang < 2 * np.pi - 0.2))
    assert ang.max() - ang.min() > 1.5 * np.pi * 0.9


def test_fit_ellipsoid():
    rng = np.random.default_rng(3)
    axes_true = np.array([0.4, 0.3, 0.2])
    R = Rotation.from_rotvec([0.5, -0.4, 0.2]).as_matrix()
    centre = np.array([0.1, -0.05, 2.0])
    d = rng.normal(size=(N_TOTAL, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pts = centre + (d * axes_true) @ R.T + rng.normal(0, 0.01 * 0.8, (N_TOTAL, 3))
    fit = fit_ellipsoid(pts)
    np.testing.assert_allclose(np.sort(fit.axes), np.sort(axes_true), rtol=0.03)
    np.testing.assert_allclose(fit.center, centre, atol=0.02)
    assert np.isclose(np.linalg.det(fit.R), 1.0)

    mesh = fit.to_mesh(pts, n=32)
    fn, fc = _face_normals(mesh)
    assert np.all(np.einsum("ij,ij->i", fn, fc - fit.center) > 0)  # outward normals
    assert "uv_mesh" in mesh.attributes and len(mesh.attributes["uv_mesh"]) == len(mesh.vertices)

    # half of the ellipsoid observed: the mesh is clipped to that half
    half = pts[((pts - fit.center) @ fit.R)[:, 2] > 0]
    mesh_half = fit.to_mesh(half, n=32)
    assert ((mesh_half.vertices - fit.center) @ fit.R)[:, 2].min() > -0.05
    assert len(mesh_half.vertices) <= len(mesh.vertices)


def test_fit_ellipsoid_degenerate_raises():
    rng = np.random.default_rng(4)
    flat = np.concatenate([rng.uniform(-1, 1, (500, 2)), np.zeros((500, 1))], axis=1)
    with pytest.raises(ValueError):
        fit_ellipsoid(flat)
    tilted = flat @ Rotation.from_rotvec([0.3, 0.2, 0.1]).as_matrix().T + [0.0, 0.0, 2.0]
    with pytest.raises(ValueError):
        fit_ellipsoid(tilted)


def _arc_cylinder_error(deg, seed):
    rng = np.random.default_rng(seed)
    radius = 0.3
    R = Rotation.from_rotvec([0.4, 0.1, -0.3]).as_matrix()
    th = rng.uniform(0, np.radians(deg), N_TOTAL - N_OUT)
    loc = np.stack([radius * np.cos(th), rng.uniform(-0.5, 0.5, len(th)), radius * np.sin(th)], axis=1)
    pts = np.array([0.05, 0.1, 2.5]) + loc @ R.T + rng.normal(0, 0.01, loc.shape)
    fit = fit_cylinder(_with_outliers(rng, pts), seed=0)
    return abs(fit.radius - radius) / radius, _angle_deg(fit.axis, R[:, 1])


def test_fit_cylinder_partial_arc_120():
    # measured over these seeds: radius error 0.1..3.0%, axis error < 0.2 degrees
    errs = [_arc_cylinder_error(120, s) for s in range(8)]
    assert max(e[0] for e in errs) < 0.04
    assert max(e[1] for e in errs) < 1.0


def test_to_mesh_inliers_vs_explicit_points():
    rng = np.random.default_rng(5)
    st = rng.uniform(-0.5, 0.5, (400, 2))
    pts = np.concatenate([np.c_[st, np.full(400, 2.0)], [[5.0, 5.0, 3.0], [-5.0, 4.0, 3.0]]])
    fit = fit_plane(pts, seed=0)
    assert not fit.inliers[-2:].any()
    default = fit.to_mesh()  # own inliers: outliers ignored
    assert np.abs(default.vertices[:, :2]).max() < 0.6
    other = np.array([[0.0, 0.0, 2.0], [3.0, 0.0, 2.0], [0.0, 3.0, 2.0]])  # not the fitted set
    explicit = fit.to_mesh(other)
    assert np.abs(explicit.vertices[:, :2]).max() > 2.9
    with pytest.raises(ValueError):
        type(fit)(fit.normal, fit.d, fit.inliers).to_mesh()
