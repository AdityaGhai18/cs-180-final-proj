import importlib.util
import json
from pathlib import Path
import sys

import pytest


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_exp6.py"
    spec = importlib.util.spec_from_file_location("run_exp6_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_exp6_quality_grid_has_49_unique_conditions():
    exp6 = _script()
    conditions = list(exp6.quality_conditions())

    assert len(conditions) == 49
    assert len({item.method_name for item in conditions}) == 49
    assert sum(item.condition == "none" for item in conditions) == 1
    assert sum(item.condition == "pose_window" for item in conditions) == 12
    assert sum(item.condition == "joint" for item in conditions) == 36


def test_exp6_timing_grid_is_scoped_and_covers_every_quality_condition():
    exp6 = _script()
    quality = list(exp6.quality_conditions())
    timing = list(exp6.timing_conditions())
    timed_names = {item.method_name for item in timing}

    assert len(timing) == 7
    assert all(exp6.timing_source(item).method_name in timed_names for item in quality)
    assert all(item.condition != "joint" or item.w_d == 0 for item in timing)
    assert all(item.condition == "none" or (item.W == 5 and item.every == 1)
               for item in timing)


def _realtime_doc(*repeats):
    """A realtime.json-shaped dict: one ``per_job`` list per repeat."""
    return {"per_repeat": [{"per_job": list(jobs)} for jobs in repeats]}


def _bundle_job(nfev, stopped_by, **extra):
    return {"kind": "bundle", "ms": 60.0, "error": None,
            "result": {"source_frame": 3, "nfev": nfev, "stopped_by": stopped_by,
                       "solver_ms": 50.0}, **extra}


def test_nfev_calibration_is_median_of_time_capped_solves_over_repeats():
    exp6 = _script()
    doc = _realtime_doc(
        [_bundle_job(31, "time_cap"), _bundle_job(90, "converged"),
         {"kind": "depth_keyframe", "ms": 80.0, "error": None}],
        [_bundle_job(27, "time_cap"), _bundle_job(40, "time_cap")],
        [_bundle_job(33, "time_cap"), _bundle_job(5, "time_cap", error="RuntimeError: x")],
    )

    calibration = exp6.nfev_calibration(doc)

    # Capped: 27, 31, 33, 40 -> median_low 31 (an observed count); errors are ignored.
    assert calibration == {"nfev_budget": 31, "n_bundle_solves": 5, "n_time_capped": 4,
                           "n_unrecorded": 0}


def test_nfev_calibration_spec_default_when_cap_never_binds():
    exp6 = _script()
    doc = _realtime_doc([_bundle_job(120, "converged")], [_bundle_job(300, "max_nfev")])

    assert exp6.nfev_calibration(doc)["nfev_budget"] == "spec_default"
    assert exp6.nfev_calibration(_realtime_doc([], []))["nfev_budget"] == "spec_default"


def test_nfev_calibration_rejects_unlogged_bundle_jobs():
    exp6 = _script()
    old = _realtime_doc([{"kind": "bundle", "ms": 50.0, "error": None}])

    with pytest.raises(ValueError, match="nfev"):
        exp6.nfev_calibration(old)


def test_quality_budget_sources(tmp_path):
    exp6 = _script()
    joint = exp6.Condition("joint", 3, 2, 50, 0.1)
    label = "gt / synthetic / depthpro / K=dataset / Experiment 6 / " + exp6.PROTOCOL
    assert exp6.PROTOCOL == "q17-seven-timing-conditions-v2"

    assert exp6._quality_budget(tmp_path, "synthetic/a", exp6.quality_conditions()[0],
                                label) == (None, {})
    budget, provenance = exp6._quality_budget(tmp_path, "synthetic/a", joint, label)
    assert budget == "spec_default" and provenance["nfev_kind"] == "unavailable"

    source = exp6.timing_source(joint)
    run_dir = tmp_path / "exp6" / "synthetic__a" / source.method_name / "rt-1"
    run_dir.mkdir(parents=True)
    (run_dir / "realtime.json").write_text(json.dumps({
        "method": source.method_name, "clip_id": "synthetic/a", "repeats": exp6.REPEATS,
        "worker_kind": "thread", "config": {"label": label, "depth_source": "depthpro"},
        **_realtime_doc([_bundle_job(22, "time_cap"), _bundle_job(26, "time_cap")])}))

    budget, provenance = exp6._quality_budget(tmp_path, "synthetic/a", joint, label)
    assert budget == 22
    assert provenance["nfev_kind"] == "derived" and provenance["nfev_source_run_id"] == "rt-1"
    budget, provenance = exp6._quality_budget(tmp_path, "synthetic/a", source, label)
    assert (budget, provenance["nfev_kind"]) == (22, "measured")
    method = source.method(budget, provenance)
    assert method.name == source.method_name
    assert method.run_params["nfev_budget"] == 22 and method.run_params["budget"] == "nfev"
    assert source.method().run_params["budget"] == "wall_clock"


def test_quality_budget_ignores_v1_labelled_timing(tmp_path):
    exp6 = _script()
    joint = exp6.Condition("joint", 5, 1, 50, 0.0)
    v2 = "gt / synthetic / depthpro / K=dataset / Experiment 6 / " + exp6.PROTOCOL
    v1 = v2.replace(exp6.PROTOCOL, "q17-seven-timing-conditions-v1")
    run_dir = tmp_path / "exp6" / "synthetic__a" / joint.method_name / "rt-old"
    run_dir.mkdir(parents=True)
    (run_dir / "realtime.json").write_text(json.dumps({
        "method": joint.method_name, "clip_id": "synthetic/a", "repeats": exp6.REPEATS,
        "worker_kind": "thread", "config": {"label": v1, "depth_source": "depthpro"},
        **_realtime_doc([_bundle_job(22, "time_cap")])}))

    budget, provenance = exp6._quality_budget(tmp_path, "synthetic/a", joint, v2)

    assert budget == "spec_default"
    assert provenance["nfev_kind"] == "unavailable" and provenance["nfev_source_run_id"] is None


def test_latest_quality_requires_matching_nfev_budget(tmp_path):
    exp6 = _script()
    joint = exp6.Condition("joint", 5, 1, 50, 0.0)
    label = "gt / synthetic / depthpro / K=dataset / Experiment 6 / " + exp6.PROTOCOL
    run_dir = tmp_path / "exp6" / "synthetic__a" / joint.method_name / "q-1"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text("{}")
    (run_dir / "run.json").write_text(json.dumps({
        "status": "complete", "method": joint.method_name, "clip_id": "synthetic/a",
        "config": {"label": label}, "method_params": {"nfev_budget": 22}}))

    assert exp6._latest_quality(tmp_path, "synthetic/a", joint, label, 22) == run_dir
    assert exp6._latest_quality(tmp_path, "synthetic/a", joint, label, 30) is None
    assert exp6._latest_quality(tmp_path, "synthetic/a", joint, label, "spec_default") is None
    assert exp6._latest_quality(tmp_path, "synthetic/a", joint, label, None) is None


def test_latest_quality_requires_matching_nominal_and_nfev_source(tmp_path):
    exp6 = _script()
    joint = exp6.Condition("joint", 5, 1, 50, 0.0)
    label = "gt / synthetic / depthpro / K=dataset / Experiment 6 / " + exp6.PROTOCOL
    run_dir = tmp_path / "exp6" / "synthetic__a" / joint.method_name / "q-1"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text("{}")
    (run_dir / "run.json").write_text(json.dumps({
        "status": "complete", "method": joint.method_name, "clip_id": "synthetic/a",
        "config": {"label": label, "nominal_ms": {"bundle": 60.0}},
        "method_params": {"nfev_budget": 22, "nfev_source_run_id": "rt-1"}}))

    def find(**kwargs):
        return exp6._latest_quality(tmp_path, "synthetic/a", joint, label, 22, **kwargs)

    assert find(nominal_ms={"bundle": 60.0}, nfev_source_run_id="rt-1") == run_dir
    assert find(nominal_ms={"bundle": 90.0}, nfev_source_run_id="rt-1") is None
    assert find(nominal_ms={}, nfev_source_run_id="rt-1") is None
    assert find(nominal_ms={"bundle": 60.0}, nfev_source_run_id="rt-2") is None
