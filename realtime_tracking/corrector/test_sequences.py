import unittest

import torch

from corrector.sequences import torch_backward_warp


class SequenceWarpTest(unittest.TestCase):
    def test_integer_translation_and_gradient(self):
        mask = torch.zeros((1, 1, 8, 10), requires_grad=True)
        with torch.no_grad():
            mask[:, :, 2:5, 3:6] = 1
        flow = torch.zeros((1, 8, 10, 2))
        flow[..., 0] = -2
        flow[..., 1] = -1
        result = torch_backward_warp(mask, flow)
        expected = torch.zeros_like(mask)
        expected[:, :, 3:6, 5:8] = 1
        self.assertTrue(torch.allclose(result, expected, atol=1e-6))
        result.sum().backward()
        self.assertIsNotNone(mask.grad)
        self.assertGreater(mask.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
