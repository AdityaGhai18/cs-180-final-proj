"""Video-level split safety checks; no dataset download or training required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from corrector.data import DEV_VIDEOS, DavisPairs, split_videos


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        lists = self.root / "ImageSets/2017"
        lists.mkdir(parents=True)
        (lists / "train.txt").write_text("\n".join([*DEV_VIDEOS, "training-video"]))
        (lists / "val.txt").write_text("validation-video\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_disjoint_splits_and_illegal_dataset_roles(self):
        train, dev = split_videos(self.root)
        self.assertEqual(train, ["training-video"])
        self.assertEqual(set(dev), set(DEV_VIDEOS))
        with self.assertRaises(ValueError):
            DavisPairs(self.root, ["validation-video"])
        with self.assertRaises(ValueError):
            DavisPairs(self.root, [DEV_VIDEOS[0]])
        with self.assertRaises(ValueError):
            DavisPairs(self.root, ["training-video"], role="dev")
        with patch("corrector.data.pairs_for_videos", return_value=[("sample",)]):
            self.assertEqual(len(DavisPairs(self.root, ["training-video"])), 1)
            self.assertEqual(len(DavisPairs(self.root, [DEV_VIDEOS[0]], role="dev")), 1)

    def test_overlapping_official_lists_fail(self):
        (self.root / "ImageSets/2017/val.txt").write_text("training-video\n")
        with self.assertRaises(ValueError):
            split_videos(self.root)


if __name__ == "__main__":
    unittest.main()
