"""cache_edgetam_masks and scripts/cache_masks.py with fake SAM 3 / EdgeTAM models."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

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


class OffsetDetector(FakeDetector):
    """Returns one instance with a chosen overlap to the gt box (10:18, 11:21)."""

    def __init__(self, box):
        super().__init__()
        self.box = box

    def detect(self, frame, prompt):
        return np.stack([_box(*self.box)]), np.array([0.8]), 0.01


def test_weak_iou_pick_is_flagged(tmp_path, caplog):


    # Box rows 14:20 (clipped at H=20) x cols 17:25 = 48 px; IoU 16 / (80 + 48 - 16) = 1/7.
    with caplog.at_level("WARNING", logger="wrap3d.data.masks"):
        cache_edgetam_masks(_clip(), "a thing", detector=OffsetDetector((14, 17, 22, 25)),
                            tracker=FakeTracker(), root=tmp_path)
    assert any("weak SAM 3 pick" in r.getMessage() for r in caplog.records)
    meta = json.loads((tmp_path / "davis__fake#2" / "edgetam_meta.json").read_text())
    assert meta["weak_pick"] is True
    assert meta["pick_iou"] == pytest.approx(16 / 112)

    # A strong pick is recorded as not weak.
    cache_edgetam_masks(_clip(), "a thing", detector=FakeDetector(), tracker=FakeTracker(),
                        root=tmp_path / "strong")
    meta = json.loads((tmp_path / "strong" / "davis__fake#2" / "edgetam_meta.json").read_text())
    assert meta["weak_pick"] is False and meta["pick_iou"] > 0.5

    # No overlap at all: refuse rather than cache the wrong object.
    with pytest.raises(RuntimeError, match="no SAM 3 instance overlaps"):
        cache_edgetam_masks(_clip(), "a thing", detector=OffsetDetector((0, 0, 5, 5)),
                            tracker=FakeTracker(), root=tmp_path / "none")
    assert not (tmp_path / "none" / "davis__fake#2" / f"{EDGETAM_SOURCE}.npz").exists()


def test_layer1_models_refuses_uncached_download(monkeypatch):


    from wrap3d.data import masks as masks_mod

    monkeypatch.delenv("WRAP3D_ALLOW_DOWNLOAD", raising=False)
    monkeypatch.setattr(masks_mod, "try_to_load_from_cache", lambda repo, filename: None)
    assert masks_mod.missing_layer1_models() == ["facebook/sam3", "yonigozlan/EdgeTAM-hf"]
    with pytest.raises(RuntimeError) as e:
        masks_mod.layer1_models(None)
    msg = str(e.value)
    for needle in ("facebook/sam3", "3.44 GB", "https://huggingface.co/facebook/sam3",
                   "yonigozlan/EdgeTAM-hf", "WRAP3D_ALLOW_DOWNLOAD=1"):
        assert needle in msg


def _quad_clip(clip_id):
    """A TMT/POT-like clip: no gt mask, only the corner quad as a labelled control."""
    c = _clip(with_gt=False)
    c.id = clip_id
    c.masks = {"quad_from_corners": [_box(10, 10, 18, 20)] * T}
    c.meta["scene_type"] = "indoor"
    return c


def test_cache_edgetam_masks_iou_ref_is_the_quad(tmp_path):
    # Without a gt mask the default is max score (instance 0); the quad reference picks instance 1.
    cache_edgetam_masks(_quad_clip("tmt/fake"), "a book", detector=FakeDetector(),
                        tracker=(trk := FakeTracker()), root=tmp_path, iou_ref="quad_from_corners")
    np.testing.assert_array_equal(trk.started_with[1], _box(10, 10, 18, 20))
    meta = json.loads((tmp_path / "tmt__fake" / "edgetam_meta.json").read_text())
    assert meta["pick_rule"] == "max IoU to quad_from_corners frame 0" and meta["picked"] == 1


def test_cache_masks_script_tmt_pot_mocked(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "cache_masks_script2", Path(__file__).parents[1] / "scripts" / "cache_masks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    loaded = []
    monkeypatch.setattr(mod, "load_tmt", lambda name: loaded.append(("tmt", name)) or _quad_clip(f"tmt/{name}"))
    monkeypatch.setattr(mod, "load_pot", lambda seq: loaded.append(("pot", seq)) or _quad_clip(f"pot/{seq}"))
    seen = []

    def fake_cache(clip, prompt, **kw):
        seen.append((clip.id, prompt, kw["iou_ref"]))
        return cache_edgetam_masks(clip, prompt, detector=kw["detector"], tracker=kw["tracker"],
                                   root=tmp_path, iou_ref=kw["iou_ref"])

    monkeypatch.setattr(mod, "cache_edgetam_masks", fake_cache)
    models = (FakeDetector(), FakeTracker(), "cpu")
    mod.main(["tmt", "--all"], models=models)
    assert loaded == [("tmt", "dl_bookI_s1"), ("tmt", "dl_mugIII_s1"), ("tmt", "dl_bookIII_s1")]
    assert seen == [("tmt/dl_bookI_s1", "a book", "quad_from_corners"),
                    ("tmt/dl_mugIII_s1", "a mug", "quad_from_corners"),
                    ("tmt/dl_bookIII_s1", "a book", "quad_from_corners")]
    seen.clear()
    mod.main(["pot", "V06_5"], models=models)
    assert seen == [("pot/V06_5", "a poster", "quad_from_corners")]
    mod.main(["pot", "--all"], models=models)
    assert [s[0] for s in seen[1:]] == ["pot/V06_2", "pot/V06_5"]   # the two chosen variants
    with pytest.raises(SystemExit):
        mod.main(["tmt", "dl_nope_s1"], models=models)
