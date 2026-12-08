"""Runner scripts (scripts/run_exp1.py, scripts/run_exp3.py): control labelling."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod      # dataclasses look the module up while it executes
    spec.loader.exec_module(mod)
    return mod


def test_run_exp1_quad_mask_runs_logged_as_control(tiny_scene, tmp_path, monkeypatch):
    # Final review item 2: Exp 1 runs on quad_from_corners masks log control=true.
    exp1 = _script("run_exp1")
    clip = tiny_scene("plane", "translate")
    clip.masks["quad_from_corners"] = clip.masks["gt"]
    spec = SimpleNamespace(clip_id=clip.id, landmark_source="synthetic",
                           mask_sources=["quad_from_corners", "gt"])
    monkeypatch.setattr(exp1, "select", lambda args: [spec])
    monkeypatch.setattr(exp1, "iter_clips", lambda exp, specs, skipped: iter([(clip, spec)]))
    monkeypatch.setattr(exp1, "available_mask_sources", lambda c, s: ["quad_from_corners", "gt"])
    args = SimpleNamespace(root=tmp_path, exp="exp1", lk_win=None, lk_levels=None, skip_done=False,
                           replay=False, masks=[], methods=["bbox"], videos="none", repeats=1,
                           dev=False, clips=[])
    exp1.run(args)
    runs = {}
    for f in (tmp_path / "exp1").glob("*/*/*/run.json"):
        doc = json.loads(f.read_text())
        runs[doc["mask_source"]] = doc
    assert runs["quad_from_corners"]["control"] is True
    assert runs["quad_from_corners"]["config"]["mask_control"] is True
    assert runs["gt"]["control"] is False


def test_run_exp3_ycbv_gt_depth_is_labelled_sensor():
    # Final review item 8: YCB-V's "gt_depth" is Kinect sensor depth, not rendered depth.
    exp3 = _script("run_exp3")
    sensor = np.full((4, 5), 0.8, np.float32)
    ycbv = SimpleNamespace(meta={"sensor_depth": [sensor]}, dense_gt=None)
    controls = exp3.geometry_control(ycbv, "gt_depth")
    assert controls["gt_depth_kind"] == "sensor"
    np.testing.assert_array_equal(controls["gt_depth"], sensor)
    rendered = np.full((4, 5), 1.5, np.float32)
    synth = SimpleNamespace(meta={}, dense_gt=SimpleNamespace(frame=lambda t: SimpleNamespace(depth=rendered)))
    assert exp3.geometry_control(synth, "gt_depth")["gt_depth_kind"] == "rendered"


def test_string_controls_logged_by_value():
    from wrap3d.runner import RunConfig

    cfg = RunConfig(experiment="t", mask_source="gt", landmark_source=None,
                    controls={"gt_depth": np.zeros((2, 2)), "gt_depth_kind": "sensor"})
    log = cfg.to_log()
    assert log["controls"] == ["gt_depth", "gt_depth_kind"]
    assert log["control_values"] == {"gt_depth_kind": "sensor"}
