"""The clean texture layer: smoothed normals, seam-safe footprints, mipmaps, the edge-on rim,
and the GPU pass matching the NumPy one."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "geometry"))

import live_texture as lt  # noqa: E402
from wrap3d.camera import Intrinsics  # noqa: E402

H, W = 96, 128
K = Intrinsics(120.0, 120.0, (W - 1) / 2, (H - 1) / 2, W, H)


def checker(n=256, cells=8):
    yy, xx = np.mgrid[:n, :n] // (n // cells)
    return np.where(((xx + yy) % 2 == 1)[..., None], 17, 245).astype(np.uint8).repeat(3, 2)


def box_mask(pad=10):
    m = np.zeros((H, W), bool)
    m[pad:-pad, pad:-pad] = True
    return m


def plane(scale):
    """Object coordinates of a camera-facing plane: ``scale`` object units per pixel."""
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    return np.dstack([xx * scale, yy * scale, np.zeros((H, W))])


def facing(valid):
    n = np.zeros((H, W, 3))
    n[..., 2] = 1.0
    n[~valid] = np.nan
    return n


class SmoothNormalsTest(unittest.TestCase):
    def test_noise_averages_out_and_outside_stays_empty(self):
        m = box_mask()
        rng = np.random.default_rng(0)
        n = np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.6, (H, W, 3))
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        s = lt.smooth_normals(n, m)
        inner = box_mask(20)
        self.assertGreater(np.median(s[inner][:, 2]), 0.97)
        self.assertLess(np.median(n[inner][:, 2]), 0.9)
        np.testing.assert_allclose(np.linalg.norm(s[m], axis=1), 1.0, atol=1e-5)
        self.assertTrue(np.isnan(s[~m]).all())


class FootprintTest(unittest.TestCase):
    def test_is_the_step_per_pixel_and_ignores_a_seam(self):
        m = box_mask()
        q = plane(0.01).astype(np.float32)
        q[:, W // 2:, 0] += 5.0  # two merged pieces whose coordinates jump at a column
        q[~m] = np.nan
        rho = lt.footprint(q)
        np.testing.assert_allclose(rho[m], 0.01, rtol=1e-3)  # the seam column included
        self.assertTrue((rho[~m] == 0).all())


class MipTextureTest(unittest.TestCase):
    def test_full_size_matches_and_far_away_is_the_average(self):
        tex = checker()
        mip = lt.MipTexture(tex)
        uv = (np.array([[40.0, 40.0], [100.0, 72.0]]) + 0.5) / 256
        near = mip.sample(uv, np.zeros(2))  # premultiplied RGBA; an RGB texture has alpha 1
        np.testing.assert_allclose(near[:, :3] * 255, tex[[40, 72], [40, 100]], atol=1)
        np.testing.assert_allclose(near[:, 3], 1.0)
        far = mip.sample(np.random.default_rng(1).random((50, 2)), np.full(50, 20.0))
        np.testing.assert_allclose(far[:, :3], tex.mean() / 255, atol=1e-3)

    def test_transparent_parts_stay_clear_without_dark_fringes(self):
        tex = np.zeros((64, 64, 4), np.uint8)
        tex[:32] = (255, 60, 0, 255)  # opaque orange top half, fully clear bottom half
        mip = lt.MipTexture(tex)
        top, bottom = mip.sample(np.array([[0.5, 0.2], [0.5, 0.8]]), np.zeros(2))
        self.assertAlmostEqual(top[3], 1.0, places=3)
        self.assertAlmostEqual(bottom[3], 0.0, places=3)
        far = mip.sample(np.array([[0.3, 0.3]]), np.array([20.0]))[0]  # fully blurred: half clear
        self.assertAlmostEqual(far[3], 0.5, places=2)
        np.testing.assert_allclose(far[:3] / far[3], (1.0, 60 / 255, 0.0), atol=0.02)  # still orange

    def test_layer_alpha_is_the_texture_alpha(self):
        tex = np.zeros((64, 64, 4), np.uint8)
        tex[:, :32] = (255, 255, 255, 255)  # left half opaque white, right half clear
        m = box_mask()
        layer = lt.triplanar_layer(lt.MipTexture(tex), plane(1 / W), None, m, np.zeros(3), 1.0, feather=0)  # u spans 0..1
        a = layer[..., 3][m]
        self.assertGreater((a > 200).mean(), 0.2)
        self.assertGreater((a < 50).mean(), 0.2)


    def test_logo_is_one_centred_copy_clear_outside(self):
        tex = np.full((64, 64, 4), 255, np.uint8)  # an all-opaque image, so its extent is visible
        m = box_mask()
        # coordinates centred on the object: -1..1 tiles across, so one copy covers the middle half
        q = plane(2 / W) - np.array([1.0, H / W, 0.0])
        layer = lt.triplanar_layer(lt.MipTexture(tex), q, None, m, np.zeros(3), 1.0, feather=0, logo=True)
        a = layer[..., 3]
        self.assertEqual(a[H // 2, W // 2], 255)              # centre: the image
        self.assertEqual(a[H // 2, 12], 0)                    # far left: clear, not a second copy
        self.assertEqual(a[H // 2, W - 13], 0)                # far right: clear
        tiled = lt.triplanar_layer(lt.MipTexture(tex), q, None, m, np.zeros(3), 1.0, feather=0)
        self.assertEqual(tiled[H // 2, 12, 3], 255)           # a pattern tiles there instead


class TriplanarLayerTest(unittest.TestCase):
    def test_zoomed_out_pattern_is_filtered_not_aliased(self):
        m = box_mask()
        mip = lt.MipTexture(checker())
        # 3 tiles per pixel: point sampling would give a random black/white speckle
        far = lt.triplanar_layer(mip, plane(3.0), facing(m), m, np.zeros(3), 1.0, m)
        self.assertLess(far[m][:, 0].astype(float).std(), 8)
        # 1/200 tile per pixel: the checker cells (1/8 tile) stay crisp black and white
        near = lt.triplanar_layer(mip, plane(1 / 200), facing(m), m, np.zeros(3), 1.0, m)
        g = near[box_mask(14)][:, 0].astype(int)
        self.assertGreater(((g < 40) | (g > 220)).mean(), 0.85)

    def test_alpha_is_soft_only_on_the_outline(self):
        m = box_mask()
        lay = lt.triplanar_layer(lt.MipTexture(checker()), plane(0.01), facing(m), m, np.zeros(3), 1.0, m)
        self.assertTrue((lay[box_mask(11)][:, 3] == 255).all())
        rim = m & ~box_mask(11)
        self.assertTrue((lay[rim][:, 3] < 255).all() and (lay[rim][:, 3] > 0).all())
        self.assertTrue((lay[~m] == 0).all())

    def test_one_dominant_plane_per_face(self):
        """With sharp blending a 45-degree-off normal mostly picks one plane, not a grey mix."""
        m = box_mask()
        n = np.zeros((H, W, 3))
        n[..., 1], n[..., 2] = 0.55, 0.835  # between the y- and z-facing planes, nearer z
        w = lt._pow(np.abs(n[m][:1]), lt.TRIPLANAR_K)
        w /= w.sum()
        self.assertGreater(w[0, 2], 0.99)


class EdgeOnOutlineTest(unittest.TestCase):
    def test_flags_only_oblique_pixels_near_the_outline(self):
        m = box_mask()
        n = facing(m)
        side = np.zeros((H, W), bool)
        side[:, W - 16:] = True  # the right side turns away: the surface is edge-on there
        n[side & m] = [0.0, 1.0, 0.0]  # edge-on to every ray of this camera (|ray_y| is small)
        rim = lt.edge_on_outline(n, m, m, np.eye(4), K)
        self.assertTrue(rim.any())
        self.assertFalse((rim & ~side).any())  # facing pixels are never flagged
        dist_to_outline = np.minimum.reduce([np.arange(W)[None, :] - 10 + 1 + np.zeros((H, 1)),
                                             W - 10 - np.arange(W)[None, :] + np.zeros((H, 1)),
                                             np.arange(H)[:, None] - 10 + 1 + np.zeros((1, W)),
                                             H - 10 - np.arange(H)[:, None] + np.zeros((1, W))])
        self.assertTrue((dist_to_outline[rim] <= lt.EDGE_ON_BAND_PX + 1).all())


class GLTriplanarTest(unittest.TestCase):
    def test_gpu_layer_matches_numpy(self):
        try:
            g = lt.GLTriplanar()
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"no OpenGL here: {e}")
        m = box_mask()
        rng = np.random.default_rng(2)
        # a plane at 2 texels per pixel, tilted a little; noisy facing normals
        obj = plane(0.004) + np.dstack([np.zeros((H, W, 2)), 0.001 * np.arange(W)[None, :] + np.zeros((H, 1))])
        n = lt.smooth_normals(facing(m) + rng.normal(0, 0.2, (H, W, 3)), m)
        tex = checker()
        args = (obj, n, m, np.zeros(3), 0.5, m)
        a = lt.triplanar_layer(lt.MipTexture(tex), *args)
        b = g.layer(tex, *args)
        g.release()
        np.testing.assert_array_equal(a[..., 3] > 0, b[..., 3] > 0)
        np.testing.assert_allclose(a[..., 3][m], b[..., 3][m], atol=2)
        self.assertLess(np.abs(a[..., :3].astype(int) - b[..., :3]).mean(-1)[m].mean(), 8)


if __name__ == "__main__":
    unittest.main()
