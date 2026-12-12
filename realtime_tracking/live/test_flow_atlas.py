"""Flow-carried texture coordinates (``flow_atlas``). No models are loaded."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "geometry"))

import flow_atlas as fa  # noqa: E402
from wrap3d.camera import Intrinsics  # noqa: E402

H, W = 120, 160
TILE = 1.0


def scene(shift=0):
    """A textured frame (random blobs, so optical flow has something to lock onto) moved
    ``shift`` pixels right, and a square mask that moves with it."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.uniform(0, 255, (H, W + 40)).astype(np.float32), (0, 0), 2.0)
    img = base[:, 20 - shift:20 - shift + W]
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    mask = np.zeros((H, W), bool)
    mask[30:90, 40 + shift:110 + shift] = True
    return np.dstack([img] * 3), mask


def linear_uv(shift=0):
    """Coordinates that move with the object: one tile per 40 px."""
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return np.dstack([(xx - shift) / 40, yy / 40]).astype(np.float32)


def run(atlas, frame, mask, model, trust):
    uv = atlas.update(frame, mask, model, trust, TILE)
    atlas.keep(uv)
    return uv


class FlowAtlasTest(unittest.TestCase):
    def test_first_frame_takes_trusted_model_coordinates(self):
        f, m = scene()
        trust = np.where(m, 1.0, 0.0).astype(np.float32)
        uv = fa.FlowAtlas().update(f, m, linear_uv(), trust, TILE)
        inner = cv2.erode(m.astype(np.uint8), np.ones((21, 21))) > 0
        self.assertTrue(np.isfinite(uv[inner]).all())
        np.testing.assert_allclose(uv[inner], linear_uv()[inner], atol=1e-5)
        self.assertTrue(np.isnan(uv[~m]).all())

    def test_coordinates_follow_the_image_without_a_model(self):
        a = fa.FlowAtlas()
        f0, m0 = scene(0)
        run(a, f0, m0, linear_uv(0), np.where(m0, 1.0, 0.0).astype(np.float32))
        f1, m1 = scene(3)
        none = np.full((H, W, 2), np.nan, np.float32)
        uv = run(a, f1, m1, none, np.zeros((H, W), np.float32))
        inner = cv2.erode(m1.astype(np.uint8), np.ones((31, 31))) > 0
        err = np.linalg.norm(uv[inner] - linear_uv(3)[inner], axis=-1)
        self.assertLess(np.median(err), 0.02)  # under 1 px of a 40 px tile

    def test_shards_in_the_model_are_ignored(self):
        a = fa.FlowAtlas()
        f, m = scene()
        trust = np.where(m, 1.0, 0.0).astype(np.float32)
        run(a, f, m, linear_uv(), trust)
        bad = linear_uv().copy()
        rng = np.random.default_rng(1)
        bad[50:70, 60:90] += rng.uniform(-2, 2, (20, 30, 2)).astype(np.float32)
        for _ in range(5):
            uv = run(a, f, m, bad, trust)
        err = np.linalg.norm(uv[55:65, 65:85] - linear_uv()[55:65, 65:85], axis=-1)
        self.assertLess(np.median(err), 0.1)

    def test_drift_is_pulled_back_to_a_trusted_model(self):
        a = fa.FlowAtlas()
        f, m = scene()
        trust = np.where(m, 1.0, 0.0).astype(np.float32)
        run(a, f, m, linear_uv(), trust)
        a.prev_uv = a.prev_uv + 0.2  # drifted a fifth of a tile
        for _ in range(30):
            uv = run(a, f, m, linear_uv(), trust)
        inner = cv2.erode(m.astype(np.uint8), np.ones((21, 21))) > 0
        err = np.linalg.norm(uv[inner] - linear_uv()[inner], axis=-1)
        self.assertLess(np.median(err), 0.02)

    def test_a_still_object_stops_sliding_within_a_few_frames(self):
        """After motion the drawn texture may lag the model; once the object is held still it
        must settle in a few frames, not visibly glide into place (0.15 a frame took ~1 s)."""
        a = fa.FlowAtlas()
        f, m = scene()
        trust = np.where(m, 1.0, 0.0).astype(np.float32)
        run(a, f, m, linear_uv(), trust)
        a.prev_uv = a.prev_uv + 0.2  # lagging a fifth of a tile
        for _ in range(3):
            uv = run(a, f, m, linear_uv(), trust)
        inner = cv2.erode(m.astype(np.uint8), np.ones((21, 21))) > 0
        err = np.linalg.norm(uv[inner] - linear_uv()[inner], axis=-1)
        self.assertLess(np.median(err), 0.03)

    def test_unconfirmed_coordinates_snap_to_the_model(self):
        """Gap-filled coordinates (a guess) move to a now-trusted model at once; confirmed ones
        only follow it slowly (the model jitters with the pose)."""
        f, m = scene()
        trust = np.where(m, 1.0, 0.0).astype(np.float32)
        inner = cv2.erode(m.astype(np.uint8), np.ones((21, 21))) > 0
        errs = {}
        for confirmed in (False, True):
            a = fa.FlowAtlas()
            run(a, f, m, linear_uv(), trust)
            a.prev_uv = a.prev_uv + 0.3
            if not confirmed:
                a.prev_conf = np.zeros((H, W), np.float32)  # as if it came from the gap fill
            uv = run(a, f, m, linear_uv(), trust)
            errs[confirmed] = np.median(np.linalg.norm(uv[inner] - linear_uv()[inner], axis=-1))
        self.assertLess(errs[False], 0.03)
        expect = 0.3 * np.sqrt(2) * (1 - fa.MODEL_WEIGHT)  # moved MODEL_WEIGHT of the way
        self.assertGreater(errs[True], 0.5 * expect)
        self.assertGreater(errs[True], 2 * errs[False])

    def test_without_a_model_the_coordinates_are_carried(self):
        """Pose lost: no model at all this frame, the texture still moves with the image."""
        a = fa.FlowAtlas()
        f0, m0 = scene(0)
        run(a, f0, m0, linear_uv(0), np.where(m0, 1.0, 0.0).astype(np.float32))
        f1, m1 = scene(3)
        uv = run(a, f1, m1, None, None)
        inner = cv2.erode(m1.astype(np.uint8), np.ones((31, 31))) > 0
        err = np.linalg.norm(uv[inner] - linear_uv(3)[inner], axis=-1)
        self.assertLess(np.median(err), 0.02)

    def test_a_rebuilt_model_is_lined_up_with_the_carried_coordinates(self):
        a = fa.FlowAtlas()
        f, m = scene()
        trust = np.where(m, 1.0, 0.0).astype(np.float32)
        run(a, f, m, linear_uv(), trust)
        # the rebuilt model lays the surface out turned 40 deg, 1.3x and shifted
        th = np.radians(40)
        R = 1.3 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
        fresh = (linear_uv() @ R.T + np.float32([5.0, -2.0])).astype(np.float32)
        uv = a.update(f, m, fresh, trust, TILE, align=True)
        self.assertIsNotNone(a.last_align)
        inner = cv2.erode(m.astype(np.uint8), np.ones((21, 21))) > 0
        err = np.linalg.norm(uv[inner] - linear_uv()[inner], axis=-1)
        self.assertLess(np.median(err), 0.02)  # no jump to the new layout
        np.testing.assert_allclose(a.last_align(fresh[60, 70]), linear_uv()[60, 70], atol=0.02)
        self.assertAlmostEqual(a.last_align.scale, 1 / 1.3, places=2)

    def test_alignment_ignores_a_bent_part(self):
        """Carried coordinates bent in one corner (a fold) do not tilt the fit."""
        rng = np.random.default_rng(2)
        p = rng.uniform(0, 3, (800, 2))
        q = p + np.float64([1.0, 2.0])
        bent = p[:, 0] > 2.4
        q[bent, 1] += 0.8 * (p[bent, 0] - 2.4)
        f, inside = fa.UVMap.similarity(p, q, 0.1)
        np.testing.assert_allclose(f.R, np.eye(2), atol=0.01)
        self.assertAlmostEqual(f.scale, 1.0, places=2)
        np.testing.assert_allclose(f.t, [1.0, 2.0], atol=0.02)
        self.assertGreater(inside, 0.75)

    def test_alignment_scale_is_limited(self):
        p = np.random.default_rng(3).uniform(0, 3, (400, 2))
        f, _ = fa.UVMap.similarity(p, 3 * p, 0.1)
        self.assertAlmostEqual(f.scale, fa.ALIGN_MAX_SCALE)

    def test_untrusted_new_pixels_are_left_for_the_gap_fill(self):
        f, m = scene()
        uv = fa.FlowAtlas().update(f, m, linear_uv(), np.zeros((H, W), np.float32), TILE)
        self.assertTrue(np.isnan(uv).all())


class FacingTrustTest(unittest.TestCase):
    def test_facing_is_trusted_and_edge_on_is_not(self):
        K = Intrinsics(150.0, 150.0, (W - 1) / 2, (H - 1) / 2, W, H)
        n = np.zeros((H, W, 3), np.float32)
        n[:, : W // 2] = (0, 0, -1)   # facing the camera
        n[:, W // 2:] = (1, 0, 0)     # edge-on
        n[0, 0] = np.nan
        t = fa.facing_trust(n, np.eye(4), K)
        self.assertGreater(t[H // 2, W // 2 - 5], 0.99)
        self.assertLess(t[H // 2, W // 2 + 5], 0.2)
        self.assertEqual(t[0, 0], 0)


if __name__ == "__main__":
    unittest.main()
