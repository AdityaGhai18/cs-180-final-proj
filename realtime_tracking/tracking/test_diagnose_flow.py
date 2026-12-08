"""Tests for current-to-previous mask sampling and the existing DIS implementation."""
import unittest

import cv2
import numpy as np

from tracking.diagnose_flow import backward_warp
from tracking.methods import FlowPropagator


class FlowWarpTest(unittest.TestCase):
    def test_known_translation_and_out_of_bounds(self):
        mask = np.zeros((8, 10), dtype=bool)
        mask[2:5, 3:6] = True
        flow = np.zeros((8, 10, 2), dtype=np.float32)
        # Object moved right 2 and down 1: destination samples from (x-2, y-1).
        flow[..., 0] = -2
        flow[..., 1] = -1
        expected = np.zeros_like(mask)
        expected[3:6, 5:8] = True
        self.assertTrue(np.array_equal(backward_warp(mask, flow), expected))
        self.assertTrue(np.allclose(backward_warp(mask, flow, soft=True), expected))

    def test_soft_warp_preserves_fractional_values(self):
        mask = np.zeros((8, 10), dtype=np.float32)
        mask[:, 3:6] = 1.0
        flow = np.zeros((8, 10, 2), dtype=np.float32)
        flow[..., 0] = -0.5
        warped = backward_warp(mask, flow, soft=True)
        self.assertTrue(np.any((warped > 0) & (warped < 1)))

    def test_matches_existing_dis_step(self):
        rng = np.random.default_rng(42)
        frame = rng.integers(0, 256, (80, 96, 3), dtype=np.uint8)
        shifted = cv2.warpAffine(frame, np.float32([[1, 0, 3], [0, 1, 2]]), (96, 80))
        mask = np.zeros((80, 96), dtype=bool)
        mask[20:60, 20:70] = True
        tracker = FlowPropagator("dis")
        tracker.start(0, frame, mask)
        actual, _ = tracker.step(1, shifted)
        prev_gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        gray = cv2.cvtColor(shifted, cv2.COLOR_RGB2GRAY)
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(gray, prev_gray, None)
        self.assertTrue(np.array_equal(actual, backward_warp(mask, flow)))


if __name__ == "__main__":
    unittest.main()
