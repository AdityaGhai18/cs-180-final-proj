"""Small end-to-end training and recursive-evaluation smoke test."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from corrector.data import DEV_VIDEOS
from corrector.evaluate import evaluate_checkpoint
from corrector.train import train


class TrainingSmokeTest(unittest.TestCase):
    def test_training_and_recursive_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "DAVIS"
            lists = root / "ImageSets/2017"
            lists.mkdir(parents=True)
            videos = [*DEV_VIDEOS, "fit-video"]
            (lists / "train.txt").write_text("\n".join(videos))
            (lists / "val.txt").write_text("official-val\n")
            rng = np.random.default_rng(42)
            for video in videos:
                images = root / "JPEGImages/480p" / video
                masks = root / "Annotations/480p" / video
                images.mkdir(parents=True)
                masks.mkdir(parents=True)
                for i in range(3):
                    image = rng.integers(0, 255, (32, 40, 3), dtype=np.uint8)
                    label = np.zeros((32, 40), dtype=np.uint8)
                    label[8:24, 8+i:24+i] = 1
                    Image.fromarray(image).save(images / f"{i:05}.jpg")
                    Image.fromarray(label).save(masks / f"{i:05}.png")
            out = Path(tmp) / "results"
            result = train(root, out, steps=1, batch_size=1, size=32, workers=0,
                           dev_pairs_per_video=1, device_name="cpu")
            self.assertTrue((out / "latest.pt").is_file())
            self.assertTrue((out / "metrics.json").is_file())
            self.assertEqual(result["single_step_dev"]["samples"], 5)
            self.assertEqual(len(result["recursive_dev"]["videos"]), 5)
            self.assertIn("mean_soft_dis_iou", result["recursive_dev"])
            self.assertIn("soft_dis_iou", result["recursive_dev"]["videos"][0]["per_frame"][0])
            self.assertNotIn("official-val", json.loads((out / "config.json").read_text())["train_videos"])
            evaluation = evaluate_checkpoint(root, out / "latest.pt", Path(tmp) / "evaluation",
                                             device_name="cpu", workers=0, dev_pairs_per_video=1)
            self.assertEqual(evaluation["checkpoint_step"], 1)
            self.assertAlmostEqual(evaluation["single_step_dev"]["corrected_mean_iou"],
                                   result["single_step_dev"]["corrected_mean_iou"])
            accumulated = Path(tmp) / "accumulated"
            train(root, accumulated, steps=1, batch_size=1, size=32, workers=0, dev_pairs_per_video=1,
                  device_name="cpu", stage="accumulated", initial_checkpoint=out / "latest.pt")
            recurrent = Path(tmp) / "recursive"
            train(root, recurrent, steps=1, batch_size=1, size=32, workers=0, dev_pairs_per_video=1,
                  device_name="cpu", stage="recursive", sequence_length=2,
                  initial_checkpoint=accumulated / "latest.pt", mixed_weight=0.5, eval_interval=1)
            self.assertTrue((recurrent / "latest.pt").is_file())
            self.assertTrue((recurrent / "step-000001.pt").is_file())
            self.assertTrue((recurrent / "metrics-step-000001.json").is_file())
            self.assertEqual(json.loads((recurrent / "config.json").read_text())["stage"], "recursive")
            large = Path(tmp) / "large"
            train(root, large, steps=1, batch_size=1, size=32, workers=0,
                  dev_pairs_per_video=1, device_name="cpu", width=24)
            large_eval = evaluate_checkpoint(root, large / "latest.pt", Path(tmp) / "large-eval",
                                             device_name="cpu", workers=0, dev_pairs_per_video=1)
            self.assertEqual(large_eval["training_config"]["width"], 24)


if __name__ == "__main__":
    unittest.main()
