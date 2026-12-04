"""Experiment 9 ``ff3d_pose`` (Task G3): pose from a feed-forward model's pre-pass cache.

Fixture caches are written in ``tmp_path`` with ``PrepassWriter`` on the tiny synthetic scene;
the model's frame-0 depth is the true depth divided by ``K_MODEL`` (so ``s`` should be
``K_MODEL``) and its poses are built from the scene's true motion in model units.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from wrap3d.camera import invert_pose, rotation_angle_deg
from wrap3d.depth import MODEL_IDS, DepthResult
from wrap3d.methods import FF3DPoseMethod
from wrap3d.methods.base import validate_output
from wrap3d.methods.ff3d import relative_pose
from wrap3d.prepass import PrepassCache, PrepassWriter
from wrap3d.runner import offline
from wrap3d.runner.offline import RunConfig, build_init, run_offline

K_MODEL = 2.5          # Depth Pro units per model unit in the fixtures
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
HAS_ALIGN = importlib.util.find_spec("wrap3d.ff3d_align") is not None


def _cfg(mask="gt"):
    return RunConfig(experiment="exp9", mask_source=mask, landmark_source="synthetic",
                     write_videos=False, depth_source="depthpro")


def _depthpro(clip, K):
    """A Depth Pro result equal to the true frame-0 depth at the run's focal."""
    return DepthResult(depth=clip.dense_gt.frame(0).depth.astype(np.float32), kind="metric_Z",
                       model_id=MODEL_IDS["depthpro"], focal_px=float(K.fx), device="cpu", ms=0.0)


def _true_rel(clip, t):
    """True T_{C_t <- C_0} (metric) from the scene's ground-truth object poses."""
    T0, Tt = clip.dense_gt.frame(0).T_cam_obj, clip.dense_gt.frame(t).T_cam_obj
    return Tt @ invert_pose(T0)


def _write_cache(root, clip, variant, c2w, *, present=None, depth0=None, input_mode=None,
                 mask_source=None, model="ff3d/cut3r"):
    n = clip.n_frames
    mode = input_mode or variant.split("@")[0]
    meta = {"input_mode": mode, "mask_source": mask_source, "n_frames_expected": n,
            "device": "cpu", "frame0_mask_fraction_in_view": 0.75}
    w = PrepassWriter(model, clip.id, variant, meta, root=root)
    if depth0 is None:
        depth0 = clip.dense_gt.frame(0).depth / K_MODEL
    for t in (range(n) if present is None else present):
        arrays = {"cam2world": np.asarray(c2w(t), np.float32)}
        if t == 0:
            arrays["depth"] = np.asarray(depth0, np.float32)
        w.write_frame(t, 300.0 + t, **arrays)
    w.finish(1234.0)
    return PrepassCache(model, clip.id, variant, root=root)


def _init(clip, method, mask="gt"):
    init = build_init(clip, method, RunConfig(experiment="exp9", mask_source=mask,
                                              landmark_source=None, write_videos=False))
    init.depth = _depthpro(clip, init.K)
    return init


def _run_frames(clip, method, init):
    method.initialize(init)
    masks = clip.input_masks("gt")
    outs = []
    for t in range(clip.n_frames):
        mask = np.asarray(masks[t], bool)
        out = method.update(clip.frame(t), mask, float(clip.timestamps[t]))
        validate_output(out, mask, frame_shape=mask.shape)
        outs.append(out)
    return outs


@pytest.fixture
def clip(tiny_scene):
    return tiny_scene("asymmetric", "turntable")


@pytest.fixture
def patched_depth(monkeypatch, clip):
    """run_offline's Depth Pro lookup returns the true depth (no model, no cache)."""
    monkeypatch.setattr(offline, "resolve_depth",
                        lambda c, cfg: _depthpro(c, offline.resolve_K(c, cfg, True)))


# --- the brief's four tests ----------------------------------------------------------------

def test_full_mode_static_object_identity(clip, tmp_path):
    """Identity camera motion: every frame gets the frame-0 pose (the identity, O = C_0)."""
    _write_cache(tmp_path, clip, "full", lambda t: np.eye(4))
    method = FF3DPoseMethod("cut3r", "full", cache_root=tmp_path)
    assert method.name == "ff3d_cut3r_full" and method.needs_K
    outs = _run_frames(clip, method, _init(clip, method))
    for t, out in enumerate(outs):
        assert not out.lost and out.diagnostics["cache_frame"]
        np.testing.assert_allclose(out.pose, np.eye(4), atol=1e-12)
    assert all(out.valid.any() for out in outs)
    assert method.run_params["static_object_only"] is True
    assert "static object" in method.run_params["assumption"]


def test_masked_mode_uses_camera_as_object_pose(clip, tmp_path):
    """The model sees only the object: its camera motion relative to frame 0 is the object pose.

    The model's world is arbitrary (here a fixed offset W, so cam2world(0) is not the identity)
    and in model units (translations / K_MODEL). With the object moving by T_rel(t) in a static
    camera, the masked model sees a camera at cam2world(t) = W @ inv(T_rel(t)) / K_MODEL.
    """
    W = np.eye(4)
    W[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    W[:3, 3] = (0.3, -0.2, 1.0)

    def c2w(t):
        cam = invert_pose(_true_rel(clip, t))
        cam[:3, 3] /= K_MODEL
        return W @ cam

    _write_cache(tmp_path, clip, "masked@gt", c2w, mask_source="gt")
    method = FF3DPoseMethod("cut3r", "masked", mask_source="gt", cache_root=tmp_path)
    assert method.variant == "masked@gt" and method.run_params["static_object_only"] is False
    outs = _run_frames(clip, method, _init(clip, method))
    assert method.run_params["scale_s"] == pytest.approx(K_MODEL, rel=1e-5)
    for t in range(1, clip.n_frames):
        true = _true_rel(clip, t)
        # the cache stores float32 poses: agreement to float32 precision
        assert rotation_angle_deg(outs[t].pose[:3, :3].T @ true[:3, :3]) < 0.02
        np.testing.assert_allclose(outs[t].pose[:3, 3], true[:3, 3], atol=1e-5 * K_MODEL * 10)
        assert not outs[t].lost and outs[t].valid.any()


def test_scale_alignment_logged(clip, tmp_path, patched_depth, capsys):
    """s = median(Z_depthpro / Z_model) on the eroded mask, NaN (out of view) pixels ignored."""
    depth0 = clip.dense_gt.frame(0).depth / K_MODEL
    depth0[: depth0.shape[0] // 3] = np.nan           # rows the model did not see
    _write_cache(tmp_path, clip, "full", lambda t: np.eye(4), depth0=depth0)
    method = FF3DPoseMethod("cut3r", "full", cache_root=tmp_path)
    run_dir = run_offline(clip, method, _cfg(), out_root=tmp_path / "runs")

    run = json.loads((run_dir / "run.json").read_text())
    params = run["method_params"]
    assert params["scale_s"] == pytest.approx(K_MODEL, rel=1e-5)
    assert params["scale_status"] == "ok"
    assert 0 < params["scale"]["n_px"] < params["scale"]["n_mask_px"]
    assert params["frame0_mask_fraction_in_view"] == 0.75
    assert run["prepass"]["variant"] == "full" and run["prepass_incomplete"] is False
    assert run["prepass_last_attempt_failed"] is False and not run["control"]
    frame0 = json.loads((run_dir / "per_frame.jsonl").read_text().splitlines()[0])
    assert frame0["diagnostics"]["init"]["scale_s"] == pytest.approx(K_MODEL, rel=1e-5)
    assert "scale s = 2.5" in capsys.readouterr().out


def test_missing_frames_lost(clip, tmp_path, patched_depth):
    """Absent frames are lost (nothing interpolated); the run records prepass_incomplete."""
    def c2w(t):
        cam = invert_pose(_true_rel(clip, t))
        cam[:3, 3] /= K_MODEL
        return cam

    missing = {3, 7}
    present = [t for t in range(clip.n_frames) if t not in missing]
    _write_cache(tmp_path, clip, "masked@gt", c2w, present=present, mask_source="gt")
    method = FF3DPoseMethod("cut3r", "masked", mask_source="gt", cache_root=tmp_path)
    outs = _run_frames(clip, method, _init(clip, method))
    for t, out in enumerate(outs):
        if t in missing:
            assert out.lost and out.pose is None and not out.valid.any()
            assert out.diagnostics["lost_reason"] == "missing_cache_frame"
        else:
            assert not out.lost and out.pose is not None

    run_dir = run_offline(clip, FF3DPoseMethod("cut3r", "masked", mask_source="gt",
                                               cache_root=tmp_path), _cfg(),
                          out_root=tmp_path / "runs")
    run = json.loads((run_dir / "run.json").read_text())
    assert run["prepass_incomplete"] is True
    assert run["prepass"]["n_present"] == clip.n_frames - len(missing)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["lost_frac"] == pytest.approx(len(missing) / clip.n_frames)


# --- edge cases ------------------------------------------------------------------------------

def test_missing_frame0_loses_every_frame(clip, tmp_path):
    _write_cache(tmp_path, clip, "full", lambda t: np.eye(4), present=range(1, clip.n_frames))
    method = FF3DPoseMethod("cut3r", "full", cache_root=tmp_path)
    outs = _run_frames(clip, method, _init(clip, method))
    assert all(o.lost for o in outs)
    assert outs[0].diagnostics["lost_reason"] == "missing_cache_frame"
    assert outs[1].diagnostics["lost_reason"] == "missing_cache_frame_0"
    assert "frame 0 missing" in method.run_params["scale_status"]


def test_no_scale_is_lost_not_guessed(clip, tmp_path):
    """No eroded-mask pixel in the model's view: frames after 0 are lost, never scale 1."""
    depth0 = np.full(clip.frame(0).shape[:2], np.nan)
    _write_cache(tmp_path, clip, "full", lambda t: np.eye(4), depth0=depth0)
    method = FF3DPoseMethod("cut3r", "full", cache_root=tmp_path)
    outs = _run_frames(clip, method, _init(clip, method))
    assert not outs[0].lost
    assert all(o.lost and o.diagnostics["lost_reason"] == "no_scale" for o in outs[1:])
    assert method.run_params["scale_s"] is None
    assert method.run_params["scale_status"].startswith("unavailable")


def test_variant_follows_mask_source():
    assert FF3DPoseMethod("cut3r", "full", mask_source="gt").variant == "full"
    assert FF3DPoseMethod("cut3r", "masked_blur",
                          mask_source="edgetam_cached").variant == "masked_blur@edgetam_cached"
    assert FF3DPoseMethod("vggt", "masked", mask_source="gt").name == "ff3d_vggt_masked"
    with pytest.raises(ValueError, match="needs a mask source"):
        FF3DPoseMethod("cut3r", "masked")
    with pytest.raises(ValueError, match="unknown ff3d model"):
        FF3DPoseMethod("mast3r_slam", "full")


def test_relative_pose_composition():
    """Worked check: camera moves 0.1 model units along +x; object points shift by -0.1*s."""
    c2w0, c2w1 = np.eye(4), np.eye(4)
    c2w1[0, 3] = 0.1
    T = relative_pose(c2w1, c2w0, s=2.0)
    np.testing.assert_allclose(T[:3, 3], (-0.2, 0.0, 0.0))
    np.testing.assert_allclose(T[:3, :3], np.eye(3))


def test_non_rigid_pose_rejected(clip, tmp_path):
    def c2w(t):
        T = np.eye(4)
        T[:3, :3] *= 1.5 if t == 2 else 1.0             # a similarity left in the pose
        return T
    _write_cache(tmp_path, clip, "full", c2w)
    method = FF3DPoseMethod("cut3r", "full", cache_root=tmp_path)
    with pytest.raises(ValueError, match="not a rigid transform"):
        method.initialize(_init(clip, method))


@pytest.mark.skipif(HAS_ALIGN, reason="wrap3d.ff3d_align is installed")
def test_vggt_needs_alignment_module(clip, tmp_path):
    _write_cache(tmp_path, clip, "full", lambda t: np.eye(4), model="ff3d/vggt")
    method = FF3DPoseMethod("vggt", "full", cache_root=tmp_path)
    with pytest.raises(RuntimeError, match="ff3d_align"):
        method.initialize(_init(clip, method))


# --- runner and report -----------------------------------------------------------------------

def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sweep(clip, tmp_path, patched_depth, monkeypatch):
    """run_exp9 on the tiny clip: CUT3R full complete, masked complete but with a failed latest
    attempt, masked_blur partial; no VGGT cache; MASt3R-SLAM 'not attempted'."""
    from wrap3d.runner.matrix import ClipSpec
    runner = _load_script("run_exp9")
    cache_root = tmp_path / "cache"
    _write_cache(cache_root, clip, "full", lambda t: np.eye(4))
    masked = _write_cache(cache_root, clip, "masked@gt", lambda t: np.eye(4), mask_source="gt")
    (masked.dir / "error.json").write_text(json.dumps({"error": "OSError: export moved",
                                                       "error_stage": "prepare"}))
    _write_cache(cache_root, clip, "masked_blur@gt", lambda t: np.eye(4), mask_source="gt",
                 present=range(clip.n_frames - 2))
    (cache_root / "ff3d" / "cut3r" / "_runnable.json").write_text(
        json.dumps({"runnable": True, "device": "cpu"}))
    (cache_root / "ff3d" / "mast3r_slam").mkdir(parents=True)
    (cache_root / "ff3d" / "mast3r_slam" / "meta.json").write_text(
        json.dumps({"status": "not attempted", "runnable": None,
                    "error": "install not approved"}))
    name = clip.id.split("/", 1)[1]
    spec = ClipSpec("synthetic", {"name": name}, ["gt"], "synthetic", False)
    monkeypatch.setattr(runner, "_matrix_specs", lambda clips: [spec])
    monkeypatch.setattr(runner, "load_spec", lambda s: (clip, []))
    root = tmp_path / "runs"

    def run(*extra):
        return runner.main(["--all", "--root", str(root), "--cache-root", str(cache_root),
                            *extra])
    return runner, root, cache_root, spec, run


def test_run_exp9_rows_statuses_and_skip_done(sweep, clip):
    runner, root, cache_root, spec, run = sweep
    assert run() == 0
    manifest = json.loads(sorted((root / "exp9").glob("manifest_*.json"))[-1].read_text())
    rows = {r["method"]: r for r in manifest["runs"]}
    assert set(rows) == {f"ff3d_{m}_{x}" for m in ("cut3r", "vggt")
                         for x in ("full", "masked", "masked_blur")}
    for m in ("ff3d_cut3r_full", "ff3d_cut3r_masked"):
        assert rows[m]["quality_status"] == rows[m]["timing_status"] == "complete"
    assert rows["ff3d_cut3r_masked"]["prepass_last_attempt_failed"] is True
    assert rows["ff3d_cut3r_full"]["prepass_last_attempt_failed"] is False
    assert rows["ff3d_cut3r_masked_blur"]["cache_status"].startswith("cache incomplete")
    assert rows["ff3d_cut3r_masked_blur"]["quality_status"] == "not run"
    assert rows["ff3d_vggt_full"]["cache_status"] == "cache missing"
    assert rows["ff3d_vggt_masked_blur"]["cache_status"].startswith("not run by design")
    assert rows["ff3d_vggt_full"]["timing_label"] == "offline reference"
    assert rows["ff3d_cut3r_full"]["timing_label"] == "pre-pass timing, no contention"
    assert manifest["model_status"]["mast3r_slam"]["status"] == "not attempted"
    run_json = json.loads((Path(rows["ff3d_cut3r_masked"]["quality_run_dir"]) / "run.json")
                          .read_text())
    assert run_json["prepass_last_attempt_failed"] is True
    replay = json.loads((Path(rows["ff3d_cut3r_full"]["timing_run_dir"]) / "replay.json")
                        .read_text())
    assert replay["timing_source"] == "recorded" and replay["repeats"] == runner.REPLAY_REPEATS

    assert run() == 0                                   # skip-done: same label, same cache
    again = json.loads(sorted((root / "exp9").glob("manifest_*.json"))[-1].read_text())
    again_rows = {r["method"]: r for r in again["runs"]}
    assert again_rows["ff3d_cut3r_full"]["quality_reused"] is True
    assert again_rows["ff3d_cut3r_full"]["quality_run_dir"] == rows["ff3d_cut3r_full"][
        "quality_run_dir"]


def test_report_exp9_tables(sweep, clip, monkeypatch):
    runner, root, cache_root, spec, run = sweep
    assert run() == 0
    monkeypatch.syspath_prepend(str(SCRIPTS))          # report imports run_exp3 / run_exp4
    report = _load_script("report")
    from wrap3d.runner import matrix
    monkeypatch.setitem(matrix.EVAL_MATRIX, "exp9", [spec])
    doc, n_rows = report.exp9_report(root, compare_root=root, cache_root=cache_root)
    assert n_rows == 6 + 1                              # 6 ff3d conditions + the Exp 3 slot
    assert "Exp 4 rows unavailable" in doc              # no Exp 4 manifest under this root
    assert "| mast3r_slam | not attempted |" in doc
    assert "## prepass_last_attempt_failed" in doc and "OSError: export moved" in doc
    assert "not run by design (ruling Q51)" in doc
    assert "cache incomplete" in doc and "cache missing" in doc
    assert "clip not in the Exp 3 matrix" in doc       # the tiny clip is not an Exp 3 clip
    scale_line = next(line for line in doc.splitlines()
                      if line.startswith(f"| {clip.id} | gt | ff3d_cut3r_full | full |"))
    assert "| 0.75 | 2.5 |" in scale_line               # mask fraction in view, then s
