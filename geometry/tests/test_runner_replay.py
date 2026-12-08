import json

import pytest

from wrap3d.methods.base import OracleMethod
from wrap3d.runner.offline import RunConfig
from wrap3d.runner.replay import arrival, replay_schedule, run_replay


def test_schedule_constant_50ms():
    sched = replay_schedule(lambda k: 0.05, 10)
    assert [f for f, _, _ in sched] == [0, 1, 2, 4, 5, 7, 8]


def test_schedule_fast_method_every_frame():
    sched = replay_schedule(lambda k: 0.01, 10)
    assert [f for f, _, _ in sched] == list(range(10))


def test_latency_definition():
    sched = replay_schedule(lambda k: 0.05, 10)
    by_frame = {f: (arr, fin) for f, arr, fin in sched}
    assert by_frame[0] == (arrival(0), 0.0)             # startup frame, excluded from latency
    assert by_frame[1] == pytest.approx((0.0, 0.05))
    assert by_frame[2] == pytest.approx((1 / 30, 0.10))  # waited for the busy method
    lat = {f: fin - arr for f, (arr, fin) in by_frame.items()}
    assert lat[2] == pytest.approx(0.10 - 1 / 30)
    assert lat[4] == pytest.approx(0.05)                 # arrives at 0.10, the clock is there


def test_run_replay_writes_json(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    cfg = RunConfig(experiment="replay_test", mask_source="gt", landmark_source=None,
                    controls={"gt_uv_frames": lambda t: clip.dense_gt.frame(t).uv_ref},
                    write_videos=False)
    run_dir = run_replay(clip, OracleMethod(), cfg, repeats=3, out_root=tmp_path)
    r = json.loads((run_dir / "replay.json").read_text())
    assert r["label"] == "wrapping only, cached masks"
    assert len(r["per_repeat"]) == 3
    for key in ("fps", "latency_p50_ms", "latency_p95_ms", "startup_ms"):
        assert r[key] > 0 or key.startswith("latency")
    assert r["n_frames_processed"] >= 2
    for key in ("resolution", "precision", "device", "git_commit", "versions"):
        assert key in r


def test_unreported_precision_device_not_guessed(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    cfg = RunConfig(experiment="replay_test", mask_source="gt", landmark_source=None,
                    controls={"gt_uv_frames": lambda t: clip.dense_gt.frame(t).uv_ref},
                    write_videos=False)
    r = json.loads((run_replay(clip, OracleMethod(), cfg, repeats=2, out_root=tmp_path)
                    / "replay.json").read_text())
    assert r["precision"] == "unreported" and r["device"] == "unreported"


def test_reported_precision_device_logged_and_disagreement_flagged(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    cfg = RunConfig(experiment="replay_test", mask_source="gt", landmark_source=None,
                    controls={"gt_uv_frames": lambda t: clip.dense_gt.frame(t).uv_ref},
                    write_videos=False)

    class Reporting(OracleMethod):
        runs = 0

        def initialize(self, init):
            super().initialize(init)
            type(self).runs += 1

        def update(self, frame, mask, timestamp):
            out = super().update(frame, mask, timestamp)
            out.diagnostics = {"precision": "fp16", "device": f"dev{type(self).runs % 2}"}
            return out

    r = json.loads((run_replay(clip, Reporting(), cfg, repeats=2, out_root=tmp_path)
                    / "replay.json").read_text())
    assert r["precision"] == "fp16"
    assert r["device"] == "differs across repeats"
    assert [p["device"] for p in r["per_repeat"]] == ["dev1", "dev0"]


def test_replay_json_logs_depth_and_clip_meta(tiny_scene, tmp_path, monkeypatch):
    # Final review item 7: replay.json carries the depth meta and clip meta like run.json.
    import dataclasses

    import numpy as np

    import wrap3d.depth as depth_mod
    import wrap3d.intrinsics as intr_mod
    from wrap3d.depth import DepthResult, cached_depth

    class _FakeDepthPro:
        name = "depthpro"

        def predict(self, rgb):
            h, w = rgb.shape[:2]
            return DepthResult(depth=np.full((h, w), 2.0, np.float32), kind="metric_Z",
                               model_id="fake/depthpro", focal_px=100.0, device="cpu", ms=1.0)

    monkeypatch.setattr(depth_mod, "DEPTH_CACHE", tmp_path / "depth")
    monkeypatch.setattr(intr_mod, "INTRINSICS_CACHE", tmp_path / "intr")
    clip = dataclasses.replace(tiny_scene("cylinder", "turntable"), K=None)
    cached_depth(clip, "depthpro", model=_FakeDepthPro())
    cfg = RunConfig(experiment="replay_test", mask_source="gt", landmark_source=None,
                    controls={"gt_uv_frames": lambda t: clip.dense_gt.frame(t).uv_ref},
                    write_videos=False, intrinsics_mode="guess", depth_source="depthpro")
    r = json.loads((run_replay(clip, OracleMethod(), cfg, repeats=1, out_root=tmp_path)
                    / "replay.json").read_text())
    assert r["depth_model"] == "fake/depthpro"
    assert r["depth"]["kind"] == "metric_Z" and r["depth"]["focal_px"] == 100.0
    assert r["clip_meta"]["scene_type"] == "indoor"
