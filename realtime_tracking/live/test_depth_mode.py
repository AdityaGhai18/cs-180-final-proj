import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import coreml_exp12 as module


class InitialDepthTest(unittest.TestCase):
    def setUp(self):
        self.obj = module.CoreMLExp12()
        self.obj.frame0 = np.zeros((32, 32, 3), np.uint8)
        self.obj.mask0 = np.ones((32, 32), bool)
        self.raw = np.linspace(1, 2, 1024, dtype=np.float32).reshape(32, 32)
        self.obj._predict = lambda frame: self.raw

    def run_init(self):
        with patch.object(module, 'RelativeDepthFit') as factory, patch.object(module, 'ThreadWorker'):
            factory.return_value = MagicMock()
            self.obj._init()
            return factory.return_value.initialize.call_args.args[0]

    def test_original_relative_mode(self):
        self.obj.npz = None
        init = self.run_init()
        self.assertEqual(init.K.source, 'guess:hfov60')
        self.assertAlmostEqual(float(self.obj.a * (np.percentile(self.raw, 95) - np.percentile(self.raw, 5))), 0.15)
        self.assertIn('0.15', self.obj.timings['depth'])

    def test_depthpro_initial_depth_and_coreml_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            depth = 1.0 / (0.25 * self.raw + 0.75)
            self.obj.npz = Path(tmp) / 'depth.npz'
            np.savez(self.obj.npz, depth=depth, focal_px=100.0)
            init = self.run_init()
            self.assertEqual(init.K.source, 'depthpro')
            np.testing.assert_allclose(init.depth.depth, depth)
            np.testing.assert_allclose(self.obj._convert(self.raw).depth, depth, rtol=1e-5)
            self.assertIn('Depth Pro', self.obj.timings['depth'])

    def test_depth_selection_is_explicit(self):
        self.obj.use_depth('depthpro')
        self.assertEqual(self.obj.initial_depth, 'depthpro')
        self.obj.use_depth('dav2')
        self.assertEqual(self.obj.initial_depth, 'dav2')
        with self.assertRaises(ValueError):
            self.obj.use_depth('unknown')


if __name__ == '__main__':
    unittest.main()
