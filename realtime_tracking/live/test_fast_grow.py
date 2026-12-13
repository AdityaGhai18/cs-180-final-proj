"""Fast surface growth: the depth fit, the seam stitch, the gap fill and the depth thread.
No models are loaded (depth comes from a fake backend)."""
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "geometry"))

import fast_grow as fg  # noqa: E402
from depth_service import AsyncDepth  # noqa: E402
from wrap3d.camera import Intrinsics, transform  # noqa: E402
from wrap3d.depth import DepthResult  # noqa: E402

H, W = 120, 160
K = Intrinsics(150.0, 150.0, (W - 1) / 2, (H - 1) / 2, W, H)


def tilted_plane(slope=0.004, z0=2.0):
    """Depth of a plane tilted left-right, in metres."""
    return (z0 + slope * (np.arange(W)[None, :] - W / 2) + np.zeros((H, 1))).astype(np.float32)


class FitScaleTest(unittest.TestCase):
    def test_recovers_scale_on_a_narrow_band(self):
        z = tilted_plane()
        near = np.zeros((H, W), bool)
        near[:, 90:100] = True  # a 10 px band spans almost no depth: an affine slope is ill-posed there
        overlap = np.zeros((H, W), bool)
        overlap[:, 20:100] = True
        rng = np.random.default_rng(0)
        z_new = z / 1.3 + rng.normal(0, 0.003, z.shape).astype(np.float32)
        a, b, res = fg.fit_scale(z_new, z, near, overlap)
        self.assertAlmostEqual(a * float(np.median(z_new[near])) + b, float(np.median(z[near])), delta=0.02)
        self.assertGreater(a, 1.1)
        self.assertLess(res, 0.02)


class StitchTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((H, W), bool)
        self.mask[20:100, 20:140] = True
        self.hit = self.mask.copy()
        self.hit[:, 90:] = False  # the model covers the left part; the right part is new
        self.z_true = tilted_plane()
        self.z_model = np.where(self.hit, self.z_true, np.nan).astype(np.float32)

    def test_new_region_meets_the_model_at_the_seam(self):
        # the depth model's scale is off by 20% and it has a 5 cm offset of its own
        z_new = (self.z_true / 1.2 + 0.05).astype(np.float32)
        z, region, info = fg.stitch_depth(z_new, self.z_model, self.hit, self.mask, size=1.6)  # ~ the plane's width
        self.assertIsNotNone(z, info)
        self.assertTrue(region[:, 95:135].any(axis=0).all(), "the uncovered strip is meshed")
        self.assertTrue(region[30:90, 88:90].all(), "the new piece overlaps the old one at the seam")
        seam = (slice(30, 90), slice(90, 94))
        err = np.abs(z[seam] - self.z_true[seam])
        self.assertLess(float(np.median(err)), 0.01, "no step at the seam")

    def test_thin_outline_strip_is_left_to_the_gap_fill(self):
        hit = self.mask.copy()
        hit[:, 137:140] = False  # a 3 px strip along the outline
        z, region, info = fg.stitch_depth(self.z_true, np.where(hit, self.z_true, np.nan), hit, self.mask, 0.5)
        self.assertIsNone(z)
        self.assertEqual(info["skip"], "nothing new")

    def test_rejects_depth_unrelated_to_the_model(self):
        z_new = np.full((H, W), np.nan, np.float32)
        z_new[self.mask] = np.random.default_rng(1).uniform(0.1, 50, int(self.mask.sum()))
        z, _, info = fg.stitch_depth(z_new, self.z_model, self.hit, self.mask, size=0.5)
        self.assertIsNone(z)
        self.assertEqual(info["skip"], "fit")

    def test_mesh_lands_in_object_coordinates(self):
        pose = np.eye(4)
        pose[:3, 3] = [0.1, -0.2, 0.3]  # T_cam_obj
        region = np.zeros((H, W), bool)
        region[40:60, 100:120] = True
        mesh = fg.new_surface_mesh(self.z_true, region, K, pose, room=10_000)
        self.assertIsNotNone(mesh)
        cam = transform(pose, mesh.vertices)  # back into the camera: on the plane again
        u = np.rint(K.fx * cam[:, 0] / cam[:, 2] + K.cx).astype(int)
        v = np.rint(K.fy * cam[:, 1] / cam[:, 2] + K.cy).astype(int)
        np.testing.assert_allclose(cam[:, 2], self.z_true[v, u], atol=1e-4)
        self.assertTrue(np.isnan(mesh.attributes["uv_ref"]).all())
        np.testing.assert_allclose(mesh.attributes["obj_ref"], mesh.vertices)


class FillGapsTest(unittest.TestCase):
    def test_extrapolates_a_linear_surface_exactly(self):
        yy, xx = np.mgrid[0:H, 0:W].astype(float)
        obj_true = np.stack([0.01 * xx, 0.02 * yy, 1 + 0 * xx], -1)
        valid = np.zeros((H, W), bool)
        valid[30:90, 30:100] = True
        mask = np.zeros((H, W), bool)
        mask[25:95, 25:110] = True
        obj = np.where(valid[..., None], obj_true, np.nan)
        nrm = np.where(valid[..., None], [0, 0, 1.0], np.nan)
        filled = fg.fill_gaps(obj, nrm, valid, mask, size=10.0, px=12)
        self.assertTrue(filled[mask & ~valid].all())
        self.assertFalse(filled[~mask].any())
        np.testing.assert_allclose(obj[filled], obj_true[filled], atol=1e-9)
        np.testing.assert_allclose(nrm[filled], np.tile([0, 0, 1.0], (int(filled.sum()), 1)))

    def test_leaves_far_pixels_alone(self):
        valid = np.zeros((H, W), bool)
        valid[50:60, 10:20] = True
        mask = np.ones((H, W), bool)
        obj = np.where(valid[..., None], 1.0, np.nan)
        nrm = obj.copy()
        filled = fg.fill_gaps(obj, nrm, valid, mask, size=1.0, px=5)
        self.assertFalse(filled[0, W - 1])
        self.assertTrue(np.isnan(obj[0, W - 1]).all())


class FakeBackend:
    name = "fake"

    def __init__(self, delay=0.05):
        self.delay, self.calls, self.thread = delay, 0, None

    def load(self):
        self.thread = threading.current_thread()

    def predict(self, frame):
        assert threading.current_thread() is self.thread, "the model is only driven from its own thread"
        self.calls += 1
        time.sleep(self.delay)
        return DepthResult(depth=np.full(frame.shape[:2], 2.0, np.float32), kind="metric_Z",
                           model_id="fake", focal_px=100.0, device="cpu", ms=self.delay * 1e3)


class WantsGrowthTest(unittest.TestCase):
    def test_a_still_object_does_not_keep_asking_for_depth(self):
        n = 20000
        self.assertTrue(fg.wants_growth(int(0.05 * n), n, None))   # first request
        self.assertFalse(fg.wants_growth(int(0.05 * n), n, 1.0))   # outline jitter, not turning
        self.assertTrue(fg.wants_growth(int(0.05 * n), n, 10.0))   # turned new surface into view

    def test_a_big_hole_is_filled_without_turning(self):
        n = 20000
        self.assertTrue(fg.wants_growth(int(0.3 * n), n, 0.0))

    def test_specks_are_never_worth_a_request(self):
        n = 20000
        self.assertFalse(fg.wants_growth(int(0.01 * n), n, 30.0))
        self.assertFalse(fg.wants_growth(100, 1000, 30.0))  # under the pixel minimum


class AsyncDepthTest(unittest.TestCase):
    def test_one_request_at_a_time_and_poll(self):
        d = AsyncDepth(FakeBackend())
        d.ready.wait(5)
        frame = np.zeros((8, 8, 3), np.uint8)
        self.assertTrue(d.submit("a", frame))
        self.assertFalse(d.submit("b", frame), "refused while one is in flight")
        deadline = time.time() + 5
        done = []
        while not done and time.time() < deadline:
            done = d.poll()
            time.sleep(0.01)
        self.assertEqual([k for k, _, _ in done], ["a"])
        self.assertEqual(d.poll(), [])
        d.close()

    def test_blocking_predict_waits_for_the_request_in_flight(self):
        backend = FakeBackend(delay=0.1)
        d = AsyncDepth(backend)
        frame = np.zeros((8, 8, 3), np.uint8)
        d.ready.wait(5)
        d.submit("bg", frame)
        r = d.predict(frame)
        self.assertEqual(r.focal_px, 100.0)
        self.assertEqual(backend.calls, 2)
        self.assertEqual([k for k, _, _ in d.poll()], ["bg"], "the background result is not swallowed")
        d.close()

    def test_load_failure_is_reported(self):
        class Broken(FakeBackend):
            def load(self):
                raise OSError("no weights")
        d = AsyncDepth(Broken())
        d.ready.wait(5)
        self.assertFalse(d.submit("x", np.zeros((2, 2, 3), np.uint8)))
        with self.assertRaises(RuntimeError):
            d.predict(np.zeros((2, 2, 3), np.uint8))


class ObjectCropTest(unittest.TestCase):
    """Depth on a zoomed-in crop around a small object, mapped back to the frame."""

    def setUp(self):
        self.mask = np.zeros((H, W), bool)
        self.mask[50:70, 60:80] = True   # 20 px: the crop zooms in
        self.frame = np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)

    def test_big_objects_use_the_whole_frame(self):
        m = np.zeros((H, W), bool)
        m[10:110, 10:150] = True
        self.assertIsNone(fg.object_crop(self.frame, m))

    def test_crop_pixels_map_back_to_frame_pixels(self):
        img, A, sc = fg.object_crop(self.frame, self.mask)
        self.assertEqual(img.shape, (fg.CROP_PX, fg.CROP_PX, 3))
        self.assertAlmostEqual(sc, fg.CROP_PX / (19 * fg.OBJECT_CROP), places=3)
        # "depth" that equals the frame x coordinate of each crop pixel, from a model whose
        # focal guess is the crop's own focal (no rescale)
        u = np.arange(fg.CROP_PX, dtype=np.float32)
        xs = (u - A[0, 2]) / sc
        res = DepthResult(depth=np.tile(xs, (fg.CROP_PX, 1)), kind="metric_Z", model_id="fake",
                          focal_px=K.fx * sc, device="cpu", ms=0.0)
        z = fg.uncrop_depth(res, A, sc, K).depth
        np.testing.assert_allclose(z[60, 60:80], np.arange(60, 80), atol=0.05)
        self.assertTrue(np.isnan(z[5, 5]))  # outside the crop

    def test_depth_follows_the_crop_focal(self):
        """A model that guessed half the crop's focal had its depth halved: it is doubled back."""
        img, A, sc = fg.object_crop(self.frame, self.mask)
        res = DepthResult(depth=np.full((fg.CROP_PX, fg.CROP_PX), 1.0, np.float32), kind="metric_Z",
                          model_id="fake", focal_px=K.fx * sc / 2, device="cpu", ms=0.0)
        d = fg.uncrop_depth(res, A, sc, K)
        self.assertAlmostEqual(float(d.depth[60, 70]), 2.0, places=4)
        self.assertEqual(d.focal_px, K.fx)


class CameraFocalTest(unittest.TestCase):
    """The camera's focal turns depth into 3D: a wrong one stretches the object front-to-back
    (Depth Pro's guess was 2x too long on the synthetic clips), so a given field of view wins
    over the guess and the depth is rescaled to it."""

    def _init(self, **kw):
        H, W = 48, 64
        d = AsyncDepth(FakeBackend(delay=0))  # constant depth 2.0 that assumes focal 100
        w = fg.LiveFastGrow(d, **kw)
        mask = np.zeros((H, W), bool)
        mask[8:40, 12:52] = True
        w.start(np.zeros((H, W, 3), np.uint8), mask)
        w._init()
        K = w.method._K
        z = float(np.median(np.asarray(w.method._mesh.vertices)[:, 2]))
        d.close()
        return K, z, w.timings

    def test_field_of_view_beats_the_depth_models_guess(self):
        K, z, t = self._init(hfov_deg=60.0)
        f = 32 / np.tan(np.radians(30))
        self.assertAlmostEqual(K.fx, f, places=3)
        self.assertAlmostEqual(z, 2.0 * f / 100.0, places=2)  # depth scales with the focal it assumes
        self.assertEqual(t["fov"], 60.0)
        self.assertAlmostEqual(t["fov_guess"], np.degrees(2 * np.arctan(32 / 100.0)), places=0)

    def test_auto_uses_the_guess(self):
        K, z, _ = self._init(hfov_deg=None)
        self.assertAlmostEqual(K.fx, 100.0)
        self.assertAlmostEqual(z, 2.0, places=2)

    def test_known_focal(self):
        K, _, _ = self._init(focal_px=80.0)
        self.assertAlmostEqual(K.fx, 80.0)


if __name__ == "__main__":
    unittest.main()
