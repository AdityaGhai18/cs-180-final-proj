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
        self.assertGreater(errs[True], 0.3)  # 0.42 off, moved ~15% of the way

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
