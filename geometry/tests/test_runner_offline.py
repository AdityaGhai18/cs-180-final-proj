import dataclasses
import json
import re

import cv2
import numpy as np
import pytest

from wrap3d.methods.base import InitData, OracleMethod, WrapOutput
from wrap3d.runner import RunConfig, run_offline


def _cfg(**kw):
    base = dict(experiment="test", mask_source="gt", landmark_source="synthetic",
                write_videos=False)
    base.update(kw)
    return RunConfig(**base)


def _gt_controls(clip):
    return {"gt_uv_frames": lambda t: clip.dense_gt.frame(t).uv_ref}


def _load(run_dir):
    run = json.loads((run_dir / "run.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "per_frame.jsonl").read_text().splitlines()]
    return run, metrics, rows


class FrozenMethod:
    """Always returns the frame-0 ground-truth uv, wherever the mask now is."""

    name = "frozen"
    needs_K = False

    def initialize(self, init: InitData) -> None:
        self._uv0 = np.asarray(init.controls["gt_uv_frames"](0), np.float32)

    def update(self, frame, mask, timestamp) -> WrapOutput:
        valid = np.asarray(mask, bool) & np.isfinite(self._uv0).all(-1)
        uv = np.where(valid[..., None], self._uv0, np.float32(np.nan)).astype(np.float32)
        return WrapOutput(uv=uv, valid=valid)


def test_oracle_run_zero_slip(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    run_dir = run_offline(clip, OracleMethod(), _cfg(controls=_gt_controls(clip)),
                          out_root=tmp_path)
    run, metrics, rows = _load(run_dir)
    assert run_dir.parent.parent.name == clip.id.replace("/", "__")
    assert run_dir.parent.name == "oracle"
    assert metrics["slip"]["median"] < 1e-3
    assert metrics["slip"]["n_obs"] > 0
    assert metrics["coverage_gt"]["mean"] > 0.99
    assert metrics["preservation_changed_px"] == 0
    assert "gt_uv_frames" in run["controls_used"]
    assert run["control"] is True
    assert len(rows) == clip.n_frames
    assert metrics["jumps"]["count"] == 0
    assert metrics["distortion"]["logdet_median"] < 1e-6
    assert metrics["pose"] is None  # the oracle returns no pose
    assert (run_dir / "failures").is_dir()


def test_frozen_method_has_slip(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    run_dir = run_offline(clip, FrozenMethod(), _cfg(controls=_gt_controls(clip)),
                          out_root=tmp_path)
    _, metrics, _ = _load(run_dir)
    assert metrics["slip"]["median"] > 0.05
    assert len(list((run_dir / "failures").glob("*.png"))) == 5


def test_empty_mask_frame_coverage_zero(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    masks = [np.asarray(m, bool) for m in clip.masks["gt"]]
    masks[5] = np.zeros_like(masks[5])
    clip = dataclasses.replace(clip, masks={"gt": masks})
    run_dir = run_offline(clip, OracleMethod(), _cfg(controls=_gt_controls(clip)),
                          out_root=tmp_path)
    _, metrics, rows = _load(run_dir)
    assert rows[5]["t"] == 5
    assert rows[5]["coverage"] == 0
    assert rows[5]["composite_ms"] is None  # nothing to shade or composite
    assert rows[4]["coverage_gt"] > 0.99
    assert metrics["preservation_changed_px"] == 0
    assert (run_dir / "metrics.json").exists()


def test_run_json_provenance_keys(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    cfg = _cfg(controls=_gt_controls(clip), seed=7, label="prov")
    run_dir = run_offline(clip, OracleMethod(), cfg, out_root=tmp_path)
    run, metrics, rows = _load(run_dir)
    for key in ("config", "git_commit", "git_dirty", "versions", "device", "K", "K_source",
                "mask_source", "landmark_source", "landmark_strength", "controls_used",
                "seed", "clip_meta", "placement", "run_id"):
        assert key in run, key
    assert set(run["versions"]) >= {"numpy", "opencv", "open3d", "torch", "transformers"}
    assert run["versions"]["numpy"] == np.__version__
    assert isinstance(run["git_commit"], str) and len(run["git_commit"]) == 40
    assert isinstance(run["git_dirty"], bool)
    assert run["device"] is None  # the oracle declares no device
    assert run["seed"] == 7 and run["config"]["seed"] == 7
    assert run["config"]["label"] == "prov"
    assert run["config"]["controls"] == ["gt_uv_frames"]
    for field in ("experiment", "mask_source", "landmark_source", "texture", "seed",
                  "write_videos", "label", "intrinsics_mode", "focal_perturb", "depth_source"):
        assert field in run["config"], field
    assert run["mask_source"] == "gt"
    assert run["landmark_source"] == "synthetic"
    assert run["landmark_strength"] == "exact"
    assert run["K"] is None and run["K_source"] is None  # oracle does not need K
    assert run["placement"]["tile_px"] == pytest.approx(clip.dense_gt.placement.tile_px)
    assert run["clip_meta"]["scene_type"] == "indoor"
    for key in ("slip", "image_slip_px", "distortion", "coverage", "coverage_gt", "jumps",
                "pose", "lost_frac", "preservation_changed_px", "timing_ms", "startup_ms"):
        assert key in metrics, key
    assert "n_excluded" in metrics["distortion"]
    assert set(metrics["timing_ms"]) >= {"update_p50", "update_p95", "render_p50",
                                         "composite_p50"}
    assert set(rows[0]) >= {"t", "coverage", "coverage_gt", "lost", "update_ms",
                            "composite_ms", "diagnostics"}
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", run_dir.name)


class _NeedsK(FrozenMethod):
    name = "needs_k"
    needs_K = True

    def initialize(self, init):
        self.K = init.K
        super().initialize(init)


def test_needs_k_gets_dataset_K_and_logs_source(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    m = _NeedsK()
    run_dir = run_offline(clip, m, _cfg(controls=_gt_controls(clip)), out_root=tmp_path)
    run, _, _ = _load(run_dir)
    assert m.K == clip.K
    assert run["K_source"] == "dataset" and run["K"]["fx"] == clip.K.fx


@pytest.mark.parametrize("kw", [{"intrinsics_mode": "estimated"}, {"focal_perturb": 1.1},
                                {"depth_source": "depthpro"}])
def test_task14_modes_not_implemented(tiny_scene, tmp_path, kw):
    clip = tiny_scene("cylinder", "turntable")
    with pytest.raises(NotImplementedError, match="Task 14"):
        run_offline(clip, _NeedsK(), _cfg(controls=_gt_controls(clip), **kw), out_root=tmp_path)


def test_writes_videos(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    run_dir = run_offline(clip, OracleMethod(),
                          _cfg(controls=_gt_controls(clip), write_videos=True),
                          out_root=tmp_path)
    for name in ("grid.mp4", "material.mp4"):
        path = run_dir / name
        assert path.exists() and path.stat().st_size > 0, name
    cap = cv2.VideoCapture(str(run_dir / "material.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == clip.n_frames
    cap.release()


class _PoseOracle:
    """Returns ground-truth uv, object points and pose from ``controls["gt_frame"]``."""

    name = "pose_oracle"
    needs_K = False

    def initialize(self, init):
        self._gt = init.controls["gt_frame"]
        self._t = 0

    def update(self, frame, mask, timestamp):
        f = self._gt(self._t)
        self._t += 1
        valid = np.asarray(mask, bool) & f.visible & np.isfinite(f.uv_ref).all(-1)
        uv = np.where(valid[..., None], f.uv_ref, np.float32(np.nan)).astype(np.float32)
        return WrapOutput(uv=uv, valid=valid, obj_xyz=f.obj_xyz, pose=f.T_cam_obj)


def test_pose_metrics_with_gt_pose(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    run_dir = run_offline(clip, _PoseOracle(), _cfg(controls={"gt_frame": clip.dense_gt.frame}),
                          out_root=tmp_path)
    _, metrics, _ = _load(run_dir)
    pose = metrics["pose"]
    assert pose["rot_deg_median"] < 1e-6 and pose["trans_frac_median"] < 1e-6
    assert pose["s"] == pytest.approx(1.0, abs=1e-4)
    assert pose["s_source"].startswith("depth_scale")


class _PoseNoDepthOverlap(_PoseOracle):
    """GT pose, but object points are all NaN so depth_scale has nothing to compare."""

    name = "pose_nan_depth"

    def update(self, frame, mask, timestamp):
        out = super().update(frame, mask, timestamp)
        out.obj_xyz = np.full(out.uv.shape[:2] + (3,), np.nan)
        return out


def test_nonfinite_depth_scale_falls_back_explicitly(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    run_dir = run_offline(clip, _PoseNoDepthOverlap(),
                          _cfg(controls={"gt_frame": clip.dense_gt.frame}), out_root=tmp_path)
    _, metrics, _ = _load(run_dir)
    pose = metrics["pose"]
    assert pose["s"] == 1.0
    assert pose["s_source"].startswith("fallback:1.0 (depth_scale non-finite")
    assert pose["trans_frac_median"] is not None


class _DeviceMethod(FrozenMethod):
    name = "device_method"
    device = "mps"


def test_device_logged_from_method(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    run_dir = run_offline(clip, _DeviceMethod(), _cfg(controls=_gt_controls(clip)),
                          out_root=tmp_path)
    run, _, _ = _load(run_dir)
    assert run["device"] == "mps"
