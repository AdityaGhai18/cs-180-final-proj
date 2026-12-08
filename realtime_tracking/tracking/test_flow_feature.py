"""Focused checks for the flow-plus-feature experiment; no model downloads required."""
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from tracking.methods import FlowFeatureTracker


class FakeEncoder:
    device = torch.device("cpu")
    gh = gw = 4

    def __init__(self):
        self.calls = 0

    def _features(self, frame):
        self.calls += 1
        features = torch.zeros((4, 4, 2))
        features[:, :, 1] = 1
        features[1:3, 1:3, :] = torch.tensor([1.0, 0.0])
        return features.reshape(-1, 2)

    def _down(self, mask):
        return F.adaptive_avg_pool2d(torch.from_numpy(mask.astype(np.float32))[None, None], (4, 4)).flatten()


class FakeFlow:
    def __init__(self, mask):
        self.mask = mask.copy()
        self.error = None

    def start(self, frame_idx, frame, mask):
        self.mask = mask.copy()
        return self.mask, 0.0

    def step(self, frame_idx, frame):
        return self.mask.copy(), 0.001

    def correct(self, mask):
        self.mask = mask.copy()
        self.error = None if mask.any() else "empty mask"


class FlowFeatureTrackerTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((64, 64, 3), dtype=np.uint8)
        self.mask = np.zeros((64, 64), dtype=bool)
        self.mask[16:48, 16:48] = True
        self.tracker = FlowFeatureTracker(FakeEncoder())
        self.tracker.flow = FakeFlow(self.mask)

    def test_memory_and_spatial_gate(self):
        initial, _ = self.tracker.start(0, self.frame, self.mask)
        self.assertTrue(np.array_equal(initial, self.mask))
        self.assertGreater(len(self.tracker.foreground), 0)
        self.assertGreater(len(self.tracker.background), 0)
        result, duration = self.tracker.step(1, self.frame)
        self.assertEqual(result.shape, self.mask.shape)
        self.assertTrue(result[32, 32])
        self.assertFalse(result[0, 0])
        self.assertGreaterEqual(duration, 0)
        self.assertEqual(set(self.tracker.last_timings), {"flow_s", "feature_s", "fusion_s", "feature_computed"})
        self.assertTrue(np.array_equal(self.tracker.flow.mask, result))

    def test_no_foreground_memory_falls_back_to_flow(self):
        empty = np.zeros_like(self.mask)
        self.tracker.start(0, self.frame, empty)
        self.tracker.flow.mask = self.mask.copy()
        result, _ = self.tracker.step(1, self.frame)
        self.assertTrue(np.array_equal(result, self.mask))
        self.assertIn("insufficient", self.tracker.error)

    def test_empty_flow_mask_is_not_reacquired(self):
        self.tracker.start(0, self.frame, self.mask)
        self.tracker.flow.mask[:] = False
        result, _ = self.tracker.step(1, self.frame)
        self.assertFalse(result.any())
        self.assertEqual(self.tracker.last_timings["feature_s"], 0.0)

    def test_sparse_features_count_processed_steps(self):
        self.tracker.feature_interval = 5
        self.tracker.start(0, self.frame, self.mask)
        self.assertEqual(self.tracker.encoder.calls, 1)  # frame-0 memory
        # Source-frame indices may skip: the cadence follows processed steps, not video indices.
        for idx in (1, 4, 9, 10):
            self.tracker.step(idx, self.frame)
            self.assertFalse(self.tracker.last_timings["feature_computed"])
        self.assertEqual(self.tracker.encoder.calls, 1)
        self.tracker.step(20, self.frame)
        self.assertTrue(self.tracker.last_timings["feature_computed"])
        self.assertEqual(self.tracker.encoder.calls, 2)


if __name__ == "__main__":
    unittest.main()
