"""cache_edgetam_masks and scripts/cache_masks.py with fake SAM 3 / EdgeTAM models."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from wrap3d.data.clip import Clip
from wrap3d.data.masks import EDGETAM_SOURCE, cache_edgetam_masks, load_masks

H, W, T = 20, 30, 4


def _box(y0, x0, y1, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


class FakeDetector:
    def __init__(self):
        self.calls = []

    def detect(self, frame, prompt):
        self.calls.append(prompt)
        # Instance 0 scores higher but is not the gt object; instance 1 overlaps gt.
        return np.stack([_box(0, 0, 5, 5), _box(10, 10, 18, 20)]), np.array([0.9, 0.6]), 0.01


class FakeTracker:
    def __init__(self):
        self.started_with = None
        self.steps = []

    def start(self, frame_idx, frame, mask):
        self.started_with = (frame_idx, mask.copy())
        return mask, 0.002

    def step(self, frame_idx, frame):
        self.steps.append(frame_idx)
        return _box(10, 10 + frame_idx, 18, 20 + frame_idx), 0.001


def _clip(with_gt=True):
    frames = [np.full((H, W, 3), 20 * t, np.uint8) for t in range(T)]
    masks = {"gt": [_box(10, 11, 18, 21)] * T} if with_gt else {}
    return Clip(id="davis/fake#2", frames=frames, timestamps=np.arange(T) / 30.0, K=None,
                masks=masks, meta={"scene_type": "outdoor"})


def test_cache_edgetam_masks_mocked(tmp_path):
    det, trk = FakeDetector(), FakeTracker()
    masks = cache_edgetam_masks(_clip(), "a thing", device="cpu", detector=det, tracker=trk,
                                root=tmp_path)
    assert det.calls == ["a thing"]
    assert trk.started_with[0] == 0
    np.testing.assert_array_equal(trk.started_with[1], _box(10, 10, 18, 20))  # max IoU, not max score
    assert trk.steps == [1, 2, 3]
    assert len(masks) == T
    back = load_masks("davis/fake#2", EDGETAM_SOURCE, root=tmp_path)
    for a, b in zip(masks, back):
        np.testing.assert_array_equal(a, b)
    out = tmp_path / "davis__fake#2"
    assert sorted(p.name for p in (out / "edgetam_overlay").iterdir()) == [
        f"{t:06d}.png" for t in range(T)]
    meta = json.loads((out / "edgetam_meta.json").read_text())
    assert meta["picked"] == 1 and meta["pick_rule"] == "max IoU to gt frame 0"
    with np.load(out / f"{EDGETAM_SOURCE}.npz") as z:
        np.testing.assert_allclose(z["ms"], [2.0, 1.0, 1.0, 1.0])

    cache_edgetam_masks(_clip(with_gt=False), "a thing", detector=FakeDetector(),
                        tracker=(trk2 := FakeTracker()), root=tmp_path / "nogt")
    np.testing.assert_array_equal(trk2.started_with[1], _box(0, 0, 5, 5))  # max score


def test_cache_masks_script_mocked(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "cache_masks_script", Path(__file__).parents[1] / "scripts" / "cache_masks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "DAVIS_TARGETS", {"fake": [(2, "a thing")]})
    monkeypatch.setattr(mod, "load_davis", lambda name, k: _clip())
    seen = []

    def fake_cache(clip, prompt, **kw):
        seen.append((clip.id, prompt, kw["device"]))
        return cache_edgetam_masks(clip, prompt, detector=kw["detector"], tracker=kw["tracker"],
                                   root=tmp_path)

    monkeypatch.setattr(mod, "cache_edgetam_masks", fake_cache)
    mod.main(["davis", "--all"], models=(FakeDetector(), FakeTracker(), "cpu"))
    assert seen == [("davis/fake#2", "a thing", "cpu")]
    assert f"davis/fake#2 ('a thing'): {T} masks" in capsys.readouterr().out
