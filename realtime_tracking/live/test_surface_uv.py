"""Surface texture coordinates: conformal flattening, the coarse-grid shortcut, grown pieces
placed on the old coordinates, and the edge-on growth filter."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "geometry"))

import fast_grow as fg  # noqa: E402
import surface_uv as su  # noqa: E402
from wrap3d.camera import Intrinsics  # noqa: E402
from wrap3d.mesh import mesh_from_depth  # noqa: E402

H, W = 240, 320
K = Intrinsics(300.0, 300.0, (W - 1) / 2, (H - 1) / 2, W, H)


def box(y0=40, y1=200, x0=60, x1=260):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def cylinder_depth(R=0.3, z0=1.5):
    """Depth of the front of a vertical cylinder (axis along y) of radius R at distance z0."""
    xs = (np.arange(W) - K.cx) / K.fx
    a, b, c = xs ** 2 + 1, -2 * z0, z0 ** 2 - R ** 2
    disc = b * b - 4 * a * c
    z = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.nan)
    return np.tile(z, (H, 1)).astype(np.float32)


def squash(V, F, uv):
    """Per-face ratio of the texture map's two stretch factors (1 = squares stay square) and
    each face's share of the surface area."""
    F = F[:, [0, 2, 1]]
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    n = np.cross(e1, e2)
    A = np.linalg.norm(n, axis=1)
    xh = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    yh = np.cross(n / A[:, None], xh)
    Q = np.stack([np.stack([(e1 * xh).sum(1), (e2 * xh).sum(1)], 1),
                  np.stack([(e1 * yh).sum(1), (e2 * yh).sum(1)], 1)], 1)
    U = np.stack([uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]], 2)
    J = U @ np.linalg.inv(Q)
    s = np.linalg.svd(J, compute_uv=False)
    return s[:, 0] / s[:, 1], A / A.sum(), np.linalg.det(J)


class LscmTest(unittest.TestCase):
    def test_camera_facing_plane_is_its_own_xy_not_mirrored(self):
        m = mesh_from_depth(np.ones((H, W), np.float32), box(), K, erode_px=0)
        V = m.vertices
        uv = su.rescale_to_area(su.lscm(V, m.faces, V[:, :2]), V, m.faces)
        A = np.column_stack([V[:, :2], np.ones(len(V))])
        coef, *_ = np.linalg.lstsq(A, uv, rcond=None)
        np.testing.assert_allclose(coef[:2], np.eye(2), atol=1e-3)

    def test_cylinder_unrolls_to_arc_length(self):
        z = cylinder_depth()
        m = mesh_from_depth(z, box() & np.isfinite(z), K, erode_px=0)
        V = m.vertices
        uv = su.rescale_to_area(su.lscm(V, m.faces, V[:, :2]), V, m.faces)
        arc = 0.3 * np.arcsin(np.clip(V[:, 0] / 0.3, -1, 1))
        A = np.column_stack([arc, V[:, 1], np.ones(len(V))])
        coef, *_ = np.linalg.lstsq(A, uv, rcond=None)
        np.testing.assert_allclose(np.diag(coef[:2]), [1.0, 1.0], atol=0.05)
        ratio, w, det = squash(V, m.faces, uv)
        self.assertGreater(w[ratio < 1.2].sum(), 0.95)
        self.assertTrue((det > 0).all())

    def test_anchors_are_honoured(self):
        m = mesh_from_depth(np.ones((H, W), np.float32), box(), K, erode_px=0, stride=4)
        V = m.vertices
        idx = np.array([0, len(V) // 2, len(V) - 1])
        target = V[idx, :2] + [0.5, -0.25]
        uv = su.lscm(V, m.faces, V[:, :2], idx, target, anchor_weight=1e4)
        np.testing.assert_allclose(uv[idx], target, atol=1e-3)


class GridUvTest(unittest.TestCase):
    def test_coarse_solve_keeps_squares_square_on_steep_sides(self):
        """Interpolating by pixel position would squash the steep sides of the cylinder."""
        z = cylinder_depth(R=0.3, z0=0.8)
        m = mesh_from_depth(z, np.isfinite(z) & box(10, 230, 0, W), K, erode_px=0)
        V = m.vertices
        uv = su.grid_uv(V, m.faces, m.attributes["pixel"], V[:, :2], max_vertices=2000)
        self.assertTrue(np.isfinite(uv).all())
        ratio, w, _ = squash(V, m.faces, uv)
        self.assertGreater(w[ratio < 1.5].sum(), 0.95)
        # and the plain pixel-linear projection does not
        ratio_p, w_p, _ = squash(V, m.faces, V[:, :2])
        self.assertLess(w_p[ratio_p < 1.5].sum(), 0.8)

    def test_strided_meshes(self):
        z = cylinder_depth()
        m = mesh_from_depth(z, box() & np.isfinite(z), K, erode_px=0, stride=2)
        V = m.vertices
        uv = su.grid_uv(V, m.faces, m.attributes["pixel"], V[:, :2], max_vertices=800)
        ratio, w, _ = squash(V, m.faces, uv)
        self.assertGreater(w[ratio < 1.5].sum(), 0.9)


class HelpersTest(unittest.TestCase):
    def test_fit_rigid_2d(self):
        rng = np.random.default_rng(0)
        src = rng.random((30, 2))
        a = 0.7
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        Rf, t = su.fit_rigid_2d(src, src @ R.T + [1.0, 2.0])
        np.testing.assert_allclose(Rf, R, atol=1e-9)
        np.testing.assert_allclose(t, [1.0, 2.0], atol=1e-9)

    def test_fade_from_seam(self):
        seam = np.column_stack([np.zeros(20), np.linspace(0, 1, 20), np.zeros(20)])
        pts = np.array([seam[10], seam[10] + [0.05, 0, 0], seam[10] + [1.0, 0, 0]])
        corr = su.fade_from_seam(np.tile([0.1, -0.2], (20, 1)), seam, pts, sigma=0.05)
        np.testing.assert_allclose(corr[0], [0.1, -0.2], atol=1e-9)
        self.assertTrue(0 < corr[1, 0] < 0.1)
        np.testing.assert_allclose(corr[2], 0.0)

    def test_pixel_uv_blends_the_hit_face(self):
        F = np.array([[0, 1, 2]])
        uvv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
        tri = np.full((2, 2), -1, np.int32)
        tri[0, 0] = 0
        bary = np.zeros((2, 2, 2), np.float32)
        bary[0, 0] = [0.25, 0.5]
        hit = tri >= 0
        out = su.pixel_uv(su.face_uv(uvv, F), tri, bary, hit)
        np.testing.assert_allclose(out[0, 0], [0.25, 1.0], atol=1e-6)
        self.assertTrue(np.isnan(out[~hit]).all())


class GrowthTest(unittest.TestCase):
    def test_facing_cos(self):
        flat = np.full((H, W), 2.0, np.float32)
        inner = box(60, 180, 80, 240)
        c = fg.facing_cos(flat, K, box())
        ys, xs = np.nonzero(inner)
        ray = np.column_stack([(xs - K.cx) / K.fx, (ys - K.cy) / K.fy, np.ones(len(xs))])
        np.testing.assert_allclose(c[inner], 1 / np.linalg.norm(ray, axis=1), atol=1e-3)
        # a plane turned ~80 degrees away: z grows fast to the right
        xs = (np.arange(W) - K.cx) / K.fx
        t = np.tan(np.radians(80))
        steep = np.tile(2.0 / (1 - xs * t), (H, 1)).astype(np.float32)  # z = 2 + t x
        where = box(60, 180, 140, 180) & (steep > 0)
        self.assertLess(np.median(fg.facing_cos(steep, K, where)[where]), 0.3)

    def test_grown_piece_continues_the_old_coordinates(self):
        """A piece of the same plane next to the old surface (overlapping it by a few
        columns) gets the old coordinates continued, not its own."""
        m = fg.FastGrowMethod.__new__(fg.FastGrowMethod)
        m.size = 1.0
        z = np.ones((H, W), np.float32)
        old = box(40, 200, 60, 170)
        ys, xs = np.mgrid[:H, :W]
        offset = np.array([3.0, -1.0])  # old surface coordinates: xy shifted
        uv_model = np.full((H, W, 2), np.nan, np.float32)
        uv_model[old] = (np.dstack([(xs - K.cx) / K.fx, (ys - K.cy) / K.fy])[old] + offset)
        new = box(40, 200, 164, 260)  # 6 px of overlap
        cam = mesh_from_depth(z, new, K, erode_px=0, stride=2)
        ext = fg.Mesh(cam.vertices, cam.faces, dict(cam.attributes))
        uv = m._piece_uv(ext, uv_model, np.eye(4))
        np.testing.assert_allclose(uv, ext.vertices[:, :2] + offset, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
