"""Pre-pass cache format, input export and recorded-time replay (Plan 2 Task A11)."""
import json

import cv2
import numpy as np
import pytest

from wrap3d.methods.base import WrapOutput
from wrap3d.prepass import (CACHE_ROOT, LABEL, PrepassCache, PrepassWriter, cache_dir,
                            export_inputs, run_replay_recorded)
from wrap3d.runner.replay import replay_schedule
from wrap3d.runner.offline import RunConfig, run_offline


def _write(tmp_path, n_expected, present, model="ff3d/cut3r", clip_id="ycbv/s1_w0", variant="full",
           ms=lambda t: 10.0 + t):
    w = PrepassWriter(model, clip_id, variant, root=tmp_path,
                      meta={"commit": "abc123", "python_version": "3.12.1", "device": "cpu",
                            "input_mode": variant, "n_frames_expected": n_expected})
    for t in present:
        w.write_frame(t, ms=ms(t), uv=np.full((3, 4, 2), float(t), np.float32))
    w.finish(peak_mem_mb=123.0)
    return w


def test_cache_paths_follow_spec():
    assert cache_dir("ff3d/cut3r", "ycbv/s1_w0", "masked") == (
        CACHE_ROOT / "ff3d" / "cut3r" / "ycbv__s1_w0" / "masked")
    assert cache_dir("densepose", "davis/dance-twirl", "default") == (
        CACHE_ROOT / "densepose" / "davis__dance-twirl" / "default")


def test_cache_roundtrip(tmp_path):
    _write(tmp_path, 6, range(6))
    d = cache_dir("ff3d/cut3r", "ycbv/s1_w0", "full", tmp_path)
    assert (d / "frames" / "000003.npz").is_file()
    assert (d / "meta.json").is_file() and (d / "timing.json").is_file()
    c = PrepassCache("ff3d/cut3r", "ycbv/s1_w0", "full", root=tmp_path)
    assert c.complete and c.n_expected == 6
    assert c.meta["commit"] == "abc123" and c.meta["input_mode"] == "full"
    assert c.meta["model"] == "ff3d/cut3r"
    assert all(c.has(t) for t in range(6)) and not c.has(6) and not c.has(-1)
    np.testing.assert_array_equal(c.load(3)["uv"], np.full((3, 4, 2), 3.0, np.float32))
    assert c.ms(2) == pytest.approx(12.0)
    assert c.peak_mem_mb == pytest.approx(123.0)
    with pytest.raises(KeyError):
        c.load(9)
    with pytest.raises(KeyError):
        c.ms(9)


def test_missing_cache_is_incomplete_not_an_error(tmp_path):
    c = PrepassCache("ff3d/cut3r", "nope/clip", "full", root=tmp_path)
    assert not c.complete and not c.has(0) and c.n_expected is None and c.meta == {}
    assert c.missing() is None


def test_partial_cache_reports_missing(tmp_path):
    _write(tmp_path, 10, range(5))
    c = PrepassCache("ff3d/cut3r", "ycbv/s1_w0", "full", root=tmp_path)
    assert not c.complete and c.missing() == [5, 6, 7, 8, 9]
    assert c.provenance()["n_present"] == 5 and c.provenance()["n_expected"] == 10


class CacheReader:
    """Test method: texture coordinates straight from a pre-pass cache; missing frame -> lost."""
    name = "cache_reader"
    needs_K = False

    def __init__(self, cache):
        self.prepass = cache

    def initialize(self, init):
        self._init = init

    def update(self, frame, mask, timestamp):
        mask = np.asarray(mask, bool)
        h, w = mask.shape
        t = self._init.frame_index(timestamp)
        if not self.prepass.has(t):
            return WrapOutput.invalid(h, w, {"reason": "prepass_missing"}, lost=True)
        uv = np.zeros((h, w, 2), np.float32) + np.float32(t)
        return WrapOutput(uv=np.where(mask[..., None], uv, np.float32(np.nan)), valid=mask)


def test_incomplete_cache_flags_and_lost(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    n = clip.n_frames
    _write(tmp_path, n, range(5), clip_id=clip.id)
    cache = PrepassCache("ff3d/cut3r", clip.id, "full", root=tmp_path)
    cfg = RunConfig(experiment="a11", mask_source="gt", landmark_source=None, write_videos=False)
    run_dir = run_offline(clip, CacheReader(cache), cfg, out_root=tmp_path / "runs")
    run = json.loads((run_dir / "run.json").read_text())
    assert run["prepass_incomplete"] is True
    assert run["prepass"]["n_present"] == 5 and run["prepass"]["n_expected"] == n
    rows = [json.loads(line) for line in (run_dir / "per_frame.jsonl").read_text().splitlines()]
    assert [r["lost"] for r in rows] == [False] * 5 + [True] * (n - 5)
    assert all(r["coverage"] == 0 for r in rows[5:])       # nothing interpolated
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["lost_frac"] == pytest.approx((n - 5) / n)


def test_complete_cache_not_flagged_and_plain_method_has_no_key(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    _write(tmp_path, clip.n_frames, range(clip.n_frames), clip_id=clip.id)
    cache = PrepassCache("ff3d/cut3r", clip.id, "full", root=tmp_path)
    cfg = RunConfig(experiment="a11", mask_source="gt", landmark_source=None, write_videos=False)
    run = json.loads((run_offline(clip, CacheReader(cache), cfg, out_root=tmp_path / "runs")
                      / "run.json").read_text())
    assert run["prepass_incomplete"] is False and run["status"] == "complete"


def test_missing_cache_run_flags_incomplete(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    cache = PrepassCache("ff3d/cut3r", clip.id, "full", root=tmp_path)
    cfg = RunConfig(experiment="a11", mask_source="gt", landmark_source=None, write_videos=False)
    d = run_offline(clip, CacheReader(cache), cfg, out_root=tmp_path / "runs")
    assert json.loads((d / "run.json").read_text())["prepass_incomplete"] is True
    assert json.loads((d / "metrics.json").read_text())["lost_frac"] == 1.0


def test_recorded_replay_label(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    n = clip.n_frames
    _write(tmp_path, n, range(n), clip_id=clip.id, ms=lambda t: 50.0)
    cache = PrepassCache("ff3d/cut3r", clip.id, "full", root=tmp_path)
    cfg = RunConfig(experiment="a11", mask_source="gt", landmark_source=None, write_videos=False)
    d = run_replay_recorded(clip, CacheReader(cache), cfg, cache, out_root=tmp_path / "runs")
    r = json.loads((d / "replay.json").read_text())
    assert LABEL == "pre-pass timing, no contention" and r["label"] == LABEL
    assert r["timing_source"] == "recorded" and r["prepass_incomplete"] is False
    assert r["fps"] == pytest.approx(20.0)                # 50 ms per processed frame
    for key in ("clip_id", "method", "repeats", "fps_clock", "per_repeat", "resolution", "precision",
                "device", "K_source", "seed", "mask_source", "config", "git_commit", "versions",
                "latency_p50_ms", "startup_ms", "n_frames_processed", "control"):
        assert key in r
    assert r["prepass"]["model"] == "ff3d/cut3r"
    assert r["n_frames_processed"] == len(replay_schedule(lambda k: 0.05, n)) == 9  # skips frames


def test_recorded_replay_partial_cache(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    _write(tmp_path, clip.n_frames, range(6), clip_id=clip.id, ms=lambda t: 20.0)
    cache = PrepassCache("ff3d/cut3r", clip.id, "full", root=tmp_path)
    cfg = RunConfig(experiment="a11", mask_source="gt", landmark_source=None, write_videos=False)
    r = json.loads((run_replay_recorded(clip, CacheReader(cache), cfg, cache, out_root=tmp_path / "runs")
                    / "replay.json").read_text())
    assert r["prepass_incomplete"] is True
    assert r["missing_ms_imputed_median"] == pytest.approx(20.0)


def test_recorded_replay_without_any_timing_raises(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    cache = PrepassCache("ff3d/cut3r", clip.id, "full", root=tmp_path)
    cfg = RunConfig(experiment="a11", mask_source="gt", landmark_source=None, write_videos=False)
    with pytest.raises(ValueError, match="no recorded timing"):
        run_replay_recorded(clip, CacheReader(cache), cfg, cache, out_root=tmp_path / "runs")


def test_export_inputs(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    out = export_inputs(clip, tmp_path / "exp", mask_source="gt")
    assert out == tmp_path / "exp" / clip.id.replace("/", "__")
    man = json.loads((out / "manifest.json").read_text())
    assert man["clip_id"] == clip.id and man["n_frames"] == clip.n_frames
    assert man["gray"] == 128 and man["blur_sigma"] == 15 and man["erode_px"] == 5
    assert man["modes"] == ["full", "masked", "masked_blur"]
    assert man["height"] == clip.frame(0).shape[0] and len(man["timestamps"]) == clip.n_frames
    assert man["K"]["fx"] == pytest.approx(clip.K.fx)
    assert man["files"]["full"] == "full/{t:06d}.png"

    def read(p):
        return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    t = 3
    frame = clip.frame(t)
    m = cv2.erode(np.asarray(clip.masks["gt"][t], bool).astype(np.uint8), np.ones((3, 3), np.uint8),
                  iterations=5).astype(bool)
    assert m.any()
    np.testing.assert_array_equal(read(out / "full" / f"{t:06d}.png"), frame)
    masked = read(out / "masked" / f"{t:06d}.png")
    np.testing.assert_array_equal(masked[m], frame[m])
    assert (masked[~m] == 128).all()
    blur = read(out / "masked_blur" / f"{t:06d}.png")
    np.testing.assert_array_equal(blur[m], frame[m])
    expect = cv2.GaussianBlur(frame, (0, 0), 15)
    np.testing.assert_array_equal(blur[~m], expect[~m])
    em = cv2.imread(str(out / "mask" / f"{t:06d}.png"), cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(em > 0, m)


def test_export_requires_masks_for_masked_modes(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    clip = type(clip)(**{**clip.__dict__, "masks": {"gt": [None] * clip.n_frames}})
    with pytest.raises(ValueError, match="no mask"):
        export_inputs(clip, tmp_path / "exp", mask_source="gt")
