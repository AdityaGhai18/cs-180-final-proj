"""scripts/run_exp8.py (task F3) with fake SAM 3 / EdgeTAM models; never the real ones."""
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wrap3d.data.synthetic import load_synthetic
from wrap3d.methods import maskless
from wrap3d.methods.maskless import PnPMasklessMethod
from wrap3d.methods.pnp import PnPMethod
from wrap3d.runner.mask_policy import (POLICY_MASK_SOURCE, SegEveryFrame, SilhouetteOnly,
                                       SilhouettePlusN, SilhouettePlusTriggered)
from wrap3d.runner.matrix import ClipSpec
from wrap3d.synthetic.config import tiny_config
from wrap3d.synthetic.generate import generate_scene


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_exp8.py"
    spec = importlib.util.spec_from_file_location("run_exp8_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --- fakes ------------------------------------------------------------------------------

class FakeTracker:
    """EdgeTamTracker stand-in returning the clip's GT mask; counts sessions."""

    def __init__(self, clip):
        self.clip, self.starts, self.steps = clip, [], []

    def start(self, frame_idx, frame, mask):
        self.starts.append(frame_idx)
        return np.asarray(self.clip.masks["gt"][frame_idx], bool), 0.003

    def step(self, frame_idx, frame):
        self.steps.append(frame_idx)
        return np.asarray(self.clip.masks["gt"][frame_idx], bool), 0.002


class FakeDetector:
    """Sam3Detector stand-in: the GT mask of frame 0 plus a decoy."""

    def __init__(self, clip):
        self.clip, self.calls = clip, 0

    def detect(self, frame, prompt):
        self.calls += 1
        decoy = np.zeros(frame.shape[:2], bool)
        decoy[:5, :5] = True
        return np.stack([decoy, np.asarray(self.clip.masks["gt"][0], bool)]), \
            np.array([0.9, 0.8]), 0.01


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    cfg = dataclasses.replace(tiny_config("asymmetric", "turntable"), n_frames=14, supersample=1)
    return load_synthetic(generate_scene(cfg, tmp_path_factory.mktemp("exp8_script")))


def _thresholds(tmp_path, **over):
    rec = {"tau_occ": 100.0, "tau_edge": 5.0, "mapping": "projection",
           "depth_source": "gt_depth", "git_commit": "abc", "git_dirty": False}
    rec.update(over)
    path = tmp_path / "exp8_thresholds.json"
    path.write_text(json.dumps(rec))
    return path


@pytest.fixture
def harness(tiny, tmp_path, monkeypatch):
    """The script wired to the tiny clip, fake models and GT depth (no Depth Pro cache)."""
    exp8 = _script()
    monkeypatch.setattr(maskless, "THRESHOLDS_PATH", _thresholds(tmp_path))
    monkeypatch.setattr(exp8, "DEPTH_SOURCE", "gt_depth")
    spec = ClipSpec("synthetic", {"name": tiny.id.split("/", 1)[1]}, ["gt"], "synthetic", False)
    assert spec.clip_id == tiny.id
    recording = ClipSpec("recording", {"name": "rigid_occlude_return"}, ["edgetam_cached"],
                         "recording", False, skip_reason="no recordings (decision-log row 10)")
    monkeypatch.setattr(exp8, "_matrix_specs", lambda clips, dev: [spec, recording])
    monkeypatch.setattr(exp8, "load_spec", lambda s: (tiny, []))
    original_config = exp8._config

    def config(*args, **kwargs):
        cfg = original_config(*args, **kwargs)
        return dataclasses.replace(cfg, depth_source=None,
                                   controls={"gt_depth": tiny.dense_gt.frame(0).depth})
    monkeypatch.setattr(exp8, "_config", config)
    monkeypatch.setattr(exp8, "SYNTHETIC_PROMPTS", {"asymmetric": "a toy"})
    tracker, detector = FakeTracker(tiny), FakeDetector(tiny)
    loads = []

    def load_models(sam3_in_loop=True):
        loads.append(1)
        return exp8.LiveModels(detector=detector, tracker=tracker, device="fake",
                               precision={"sam3": "fake16", "edgetam": "fake32"},
                               load={"ms": 1.0, "rss_mb": 1.0, "mps_driver_mb": None})
    monkeypatch.setattr(exp8, "_load_models", load_models)
    gates = []
    monkeypatch.setattr(exp8, "_assert_timing_host_idle", lambda: gates.append(1))
    monkeypatch.setattr(exp8, "_model_sources", lambda: _sources())
    return SimpleNamespace(exp8=exp8, root=tmp_path / "runs", tracker=tracker,
                           detector=detector, loads=loads, gates=gates, clip=tiny)


def _sources(sam3_rev="rev-sam3-a", edgetam_rev="rev-edgetam-a"):
    return {"edgetam": {"id": "yonigozlan/EdgeTAM-hf", "revision": edgetam_rev, "cached": True},
            "sam3": {"id": "facebook/sam3", "revision": sam3_rev, "cached": True}}


def _args(root, mode="all", **kw):
    base = dict(mode=mode, clips=[], root=root, skip_done=True, dev=False, smoke=False,
                sam3_out_of_loop=False)
    base.update(kw)
    return SimpleNamespace(**base)


def _manifest(root):
    paths = sorted((root / "exp8").glob("manifest_*.json"))
    return json.loads(paths[-1].read_text())


# --- conditions -------------------------------------------------------------------------

def test_six_modes_and_their_methods_and_policies():
    exp8 = _script()
    names = [m.name for m in exp8.MODES]
    assert names == ["seg_every_frame", "silhouette_only", "silhouette_plus_5",
                     "silhouette_plus_10", "silhouette_plus_30", "silhouette_plus_triggered"]
    assert [m.method_name for m in exp8.MODES] == ["pnp"] + ["pnp_maskless"] * 5
    assert [m.jobs for m in exp8.MODES] == [False, False, True, True, True, True]
    assert exp8.MAPPING == "projection" and exp8.REPEATS == 3 and exp8.FPS == 30.0


def test_policy_types_and_sam3_out_of_loop(tiny):
    exp8 = _script()
    models = exp8.LiveModels(detector=FakeDetector(tiny), tracker=FakeTracker(tiny),
                             device="fake", precision={}, load={})
    kinds = {m.name: type(m.policy(models, "a toy")) for m in exp8.MODES}
    assert kinds == {"seg_every_frame": SegEveryFrame, "silhouette_only": SilhouetteOnly,
                     "silhouette_plus_5": SilhouettePlusN, "silhouette_plus_10": SilhouettePlusN,
                     "silhouette_plus_30": SilhouettePlusN,
                     "silhouette_plus_triggered": SilhouettePlusTriggered}
    assert [m.policy(models, "a toy").n for m in exp8.MODES[2:5]] == [5, 10, 30]
    triggered = exp8.MODES[-1]
    assert "sam3_reinit" in triggered.policy(models, "a toy").run_params()["models"]
    out = triggered.policy(models, "a toy", sam3_in_loop=False).run_params()
    assert "sam3_reinit" not in out["models"] and "spec 10" in out["reinit_model"]
    # a fresh EdgeTAM wrapper per run around the one loaded tracker
    a, b = models.edgetam(), models.edgetam()
    assert a is not b and a.tracker is b.tracker


def test_label_carries_mode_protocol_and_flags():
    exp8 = _script()
    spec = ClipSpec("davis", {"name": "car-shadow", "instance_id": 1}, ["gt"], "tapvid", True)
    label = exp8._label(spec, exp8.MODES[2], "estimated")
    assert label.startswith("mask_policy=silhouette_plus_5 / tapvid / depthpro / K=estimated")
    assert "mapping=projection" in label and label.endswith(exp8.PROTOCOL)
    assert "smoke" in exp8._label(spec, exp8.MODES[2], "estimated", smoke=True)
    assert "sam3_out_of_loop" in exp8._label(spec, exp8.MODES[5], "estimated",
                                             sam3_in_loop=False)
    labels = {exp8._label(spec, m, "estimated") for m in exp8.MODES}
    assert len(labels) == 6


def test_specs_respect_the_dev_flag():
    exp8 = _script()
    evaluation = exp8._matrix_specs([], dev=False)
    dev = exp8._matrix_specs([], dev=True)
    assert evaluation and dev
    assert not any(s.dev for s in evaluation) and all(s.dev for s in dev)
    assert "davis/car-shadow" in {s.clip_id for s in dev}
    assert "synthetic/asymmetric_occlude_return_long_seed1" in {s.clip_id for s in evaluation}
    assert sum(bool(s.skip_reason) for s in evaluation) == 2
    assert [s.clip_id for s in exp8._matrix_specs(["bmx"], dev=False)] == [
        "davis/bmx-trees#1", "davis/bmx-trees#2"]


def test_prompts_follow_the_mask_cache_rule_and_explicit_synthetic(tiny):
    exp8 = _script()
    davis = SimpleNamespace(id="davis/car-shadow", meta={"dataset": "davis2017",
                                                         "sequence": "car-shadow",
                                                         "target_instance": 1})
    assert exp8._prompt(davis) == ("a white car", "DAVIS_TARGETS")
    tmt = SimpleNamespace(id="tmt/dl_bookIII_s1", meta={"dataset": "tmt",
                                                        "sequence": "dl_bookIII_s1"})
    assert exp8._prompt(tmt) == ("a book", "TMT_CLIPS")
    syn = SimpleNamespace(id="synthetic/cylinder_turntable_seed1", meta={})
    assert exp8._prompt(syn) == (exp8.SYNTHETIC_PROMPTS["cylinder"], "explicit")
    with pytest.raises(ValueError, match="no SAM 3 prompt"):
        exp8._prompt(SimpleNamespace(id="synthetic/plane_translate_seed1", meta={}))


def test_q41_thresholds_must_match_the_run_mapping_and_depth(tmp_path):
    exp8 = _script()
    exp8._check_thresholds({"mapping": "projection", "depth_source": "depthpro",
                            "tau_occ": 1.0, "tau_edge": 2.0})
    with pytest.raises(ValueError, match="mapping"):
        exp8._check_thresholds({"mapping": "triplanar", "depth_source": "depthpro"})
    with pytest.raises(ValueError, match="depth_source"):
        exp8._check_thresholds({"mapping": "projection", "depth_source": "gt_depth"})
    rec = {"mapping": "projection", "depth_source": "depthpro", "tau_occ": 100.0,
           "tau_edge": 4.0}
    exp8._check_method(PnPMasklessMethod(tau_occ=100.0, tau_edge=4.0), rec)
    with pytest.raises(ValueError, match="tau_edge"):
        exp8._check_method(PnPMasklessMethod(tau_occ=100.0, tau_edge=3.0), rec)
    with pytest.raises(ValueError, match="mapping"):
        exp8._check_method(PnPMethod(mapping="triplanar"), rec)


def test_quality_nominal_measured_none_or_unavailable():
    exp8 = _script()
    seg, plus5 = exp8.MODES[0], exp8.MODES[2]
    doc = {"per_repeat": [{"per_job": [{"kind": "segmentation", "ms": 40.0},
                                       {"kind": "segmentation", "ms": 60.0}]},
                          {"per_job": [{"kind": "segmentation", "ms": 50.0}]}]}
    assert exp8._quality_nominal(plus5, doc) == ({"segmentation": 50.0}, "measured")
    nominal, kind = exp8._quality_nominal(seg, doc)
    assert nominal == {} and kind.startswith("none")
    assert exp8._quality_nominal(plus5, None) == ({}, "unavailable: no timing run")
    nominal, kind = exp8._quality_nominal(plus5, {"per_repeat": [{"per_job": []}]})
    assert nominal == {} and kind.startswith("unavailable: no segmentation job")


# --- end to end with fakes --------------------------------------------------------------

def test_all_runs_timing_then_quality_with_measured_nominal(harness):
    h = harness
    assert h.exp8.run(_args(h.root)) == 0
    manifest = _manifest(h.root)
    assert manifest["protocol"] == h.exp8.PROTOCOL and manifest["smoke"] is False
    assert manifest["recording_skips"] == [{"clip": "recording/rigid_occlude_return",
                                            "reason": "no recordings (decision-log row 10)"}]
    assert manifest["n_complete_timing"] == 6 and manifest["n_complete_quality"] == 6
    assert manifest["errors"] == []
    assert h.loads == [1] and h.gates == [1]            # models loaded once, gate once
    assert manifest["models"]["device"] == "fake"
    assert manifest["models"]["precision"] == {"sam3": "fake16", "edgetam": "fake32"}
    assert manifest["models"]["sam3_in_live_loop"] is True
    assert manifest["thresholds"]["tau_edge"] == 5.0
    rows = {r["mode"]: r for r in manifest["runs"]}
    for name, row in rows.items():
        realtime = json.loads((Path(row["timing_run_dir"]) / "realtime.json").read_text())
        run = json.loads((Path(row["quality_run_dir"]) / "run.json").read_text())
        assert realtime["repeats"] == 3 and realtime["worker_kind"] == "thread"
        assert realtime["mask_policy"]["name"] == name == run["mask_policy"]["name"]
        assert run["config"]["mask_source"] == POLICY_MASK_SOURCE
        assert all("segmentation" in f for f in realtime["per_frame"][0])
        if row["method"] == "pnp_maskless":
            assert realtime["method_params"]["tau_edge"] == 5.0
        if name == "silhouette_plus_triggered":   # F2 carry: params written after attach
            assert realtime["mask_policy"]["trigger"]["tau_edge"] == 5.0
            assert run["mask_policy"]["trigger"]["tau_edge"] == 5.0
        if name.startswith("silhouette_plus_") and "segmentation" in realtime["nominal_ms"]:
            assert row["nominal_kind"] == "measured"
            assert run["config"]["nominal_ms"] == realtime["nominal_ms"]
            assert row["nominal_ms"]["segmentation"] == realtime["nominal_ms"]["segmentation"]
        if not name.startswith("silhouette_plus_"):
            assert row["nominal_kind"].startswith("none") and run["config"]["nominal_ms"] == {}
    assert rows["silhouette_plus_5"]["nominal_kind"] == "measured"
    assert rows["seg_every_frame"]["timing"]["fps"] > 0
    assert rows["seg_every_frame"]["quality"]["calls"]["edgetam"]["sync"] >= 1
    # every seg_every_frame run (3 repeats + 1 quality) restarts EdgeTAM at frame 0
    assert h.tracker.starts.count(0) >= 4


def test_rerun_reuses_completed_runs_and_loads_nothing(harness):
    h = harness
    assert h.exp8.run(_args(h.root)) == 0
    before = sorted(p for p in (h.root / "exp8").glob("*/*/*") if p.is_dir())
    assert h.exp8.run(_args(h.root)) == 0
    after = sorted(p for p in (h.root / "exp8").glob("*/*/*") if p.is_dir())
    assert before == after and h.loads == [1]
    manifest = _manifest(h.root)
    assert manifest["timing_gate_note"] == "all required timing artifacts reused"
    assert manifest["n_complete_quality"] == 6


def test_reuse_requires_matching_thresholds(harness, tmp_path, monkeypatch):
    h = harness
    assert h.exp8.run(_args(h.root, mode="timing")) == 0
    monkeypatch.setattr(maskless, "THRESHOLDS_PATH", _thresholds(tmp_path, tau_edge=6.0))
    assert h.exp8.run(_args(h.root, mode="timing")) == 0
    manifest = _manifest(h.root)
    # pnp has no thresholds: reused; the five maskless modes re-ran
    reused = [r["mode"] for r in manifest["runs"] if r.get("timing_reused")]
    assert reused == ["seg_every_frame"]


def test_gate_failure_skips_timing_and_quality(harness, monkeypatch):
    h = harness

    def busy():
        raise RuntimeError("R19 timing gate: 1-minute host load is 9.00 (must be < 4)")
    monkeypatch.setattr(h.exp8, "_assert_timing_host_idle", busy)
    assert h.exp8.run(_args(h.root)) == 2
    manifest = _manifest(h.root)
    assert manifest["timing_gate_passed"] is False
    assert all(r["timing_status"] == "not run" for r in manifest["runs"])
    assert all(r["quality_status"] == "not started" for r in manifest["runs"])
    assert h.loads == []


def test_quality_alone_without_timing_is_labelled_unavailable(harness):
    h = harness
    assert h.exp8.run(_args(h.root, mode="quality")) == 0
    rows = {r["mode"]: r for r in _manifest(h.root)["runs"]}
    assert rows["silhouette_plus_5"]["nominal_kind"] == "unavailable: no timing run"
    assert rows["silhouette_only"]["nominal_kind"].startswith("none")


def test_smoke_runs_one_repeat_labelled_and_never_in_the_default_root(harness):
    h = harness
    with pytest.raises(ValueError, match="smoke"):
        h.exp8.run(_args(h.exp8.RUNS_DIR, smoke=True))
    assert h.exp8.run(_args(h.root, smoke=True)) == 0
    manifest = _manifest(h.root)
    assert manifest["smoke"] is True and manifest["repeats"] == 1
    for row in manifest["runs"]:
        assert row["label"].endswith("smoke")
        doc = json.loads((Path(row["timing_run_dir"]) / "realtime.json").read_text())
        assert doc["repeats"] == 1


def test_failed_run_is_recorded_and_the_sweep_continues(harness, monkeypatch):
    h = harness
    original = h.exp8.Mode.method

    def method(self):
        if self.name == "silhouette_plus_10":
            raise RuntimeError("boom")
        return original(self)
    monkeypatch.setattr(h.exp8.Mode, "method", method)
    assert h.exp8.run(_args(h.root)) == 1
    manifest = _manifest(h.root)
    rows = {r["mode"]: r for r in manifest["runs"]}
    assert rows["silhouette_plus_10"]["timing_status"] == "error"
    assert rows["silhouette_plus_10"]["quality_status"] == "error"
    assert rows["silhouette_plus_30"]["quality_status"] == "complete"
    assert {e["phase"] for e in manifest["errors"]} == {"timing", "quality"}


def test_jobs_mode_without_a_measured_job_borrows_a_derived_nominal(harness, monkeypatch):
    """A jobs mode whose timing run completed no segmentation job (e.g. triggered never
    fired) takes the median of the same clip's measured plus_N nominals, labelled derived."""
    h = harness
    original = h.exp8.measure_nominal_ms

    def measure(doc):
        if (doc.get("mask_policy") or {}).get("name") == "silhouette_plus_triggered":
            return {}
        return original(doc)
    monkeypatch.setattr(h.exp8, "measure_nominal_ms", measure)
    assert h.exp8.run(_args(h.root)) == 0
    rows = {r["mode"]: r for r in _manifest(h.root)["runs"]}
    trig = rows["silhouette_plus_triggered"]
    measured = [rows[f"silhouette_plus_{n}"]["nominal_ms"].get("segmentation")
                for n in (5, 10, 30)]
    measured = sorted(v for v in measured if v is not None)
    assert measured, "the fake plus_N runs should have measured a nominal"
    assert trig["nominal_kind"].startswith("derived")
    assert trig["nominal_ms"]["segmentation"] == pytest.approx(
        float(np.median(measured)))
    run = json.loads((Path(trig["quality_run_dir"]) / "run.json").read_text())
    assert run["config"]["nominal_ms"] == trig["nominal_ms"]


def test_quality_alone_points_rows_at_their_timing_runs(harness):
    h = harness
    assert h.exp8.run(_args(h.root, mode="timing")) == 0
    timing = {r["mode"]: r["timing_run_dir"] for r in _manifest(h.root)["runs"]}
    assert h.exp8.run(_args(h.root, mode="quality")) == 0
    rows = _manifest(h.root)["runs"]
    assert {r["mode"]: r["timing_run_dir"] for r in rows} == timing
    assert all(r["timing_status"] == "not started" for r in rows)   # not re-run here


# --- fix round 1 ------------------------------------------------------------------------

def _new_dirs(root, before):
    return sorted(p for p in (root / "exp8").glob("*/*/*") if p.is_dir() and p not in before)


def _dirs(root):
    return set(p for p in (root / "exp8").glob("*/*/*") if p.is_dir())


def _rerun_modes(root, before, kind=None):
    """Modes with a new run dir; kind 'timing'/'quality' restricts to one run type."""
    out = set()
    for d in _new_dirs(root, before):
        timing = (d / "realtime.json").is_file()
        if kind is not None and timing != (kind == "timing"):
            continue
        doc = json.loads((d / ("realtime.json" if timing else "run.json")).read_text())
        out.add(doc["mask_policy"]["name"])
    return sorted(out)


def test_changed_prompt_forces_every_mode_to_rerun(harness, monkeypatch):
    h = harness
    assert h.exp8.run(_args(h.root)) == 0
    before = _dirs(h.root)
    monkeypatch.setattr(h.exp8, "SYNTHETIC_PROMPTS", {"asymmetric": "another toy"})
    assert h.exp8.run(_args(h.root)) == 0
    assert _rerun_modes(h.root, before) == sorted(m.name for m in h.exp8.MODES)
    run = json.loads((Path(_manifest(h.root)["runs"][0]["quality_run_dir"]) / "run.json")
                     .read_text())
    assert run["mask_policy"]["models"]["sam3_frame0"]["prompt"] == "another toy"


def test_changed_policy_or_method_parameter_forces_a_rerun(harness, monkeypatch):
    h = harness
    from wrap3d.runner import mask_policy
    assert h.exp8.run(_args(h.root)) == 0
    before = _dirs(h.root)
    nominals = {r["mode"]: r["nominal_ms"] for r in _manifest(h.root)["runs"]}
    monkeypatch.setattr(mask_policy, "TRIGGER_IOU", 0.7)        # a trigger parameter
    assert h.exp8.run(_args(h.root)) == 0
    assert _rerun_modes(h.root, before, "timing") == ["silhouette_plus_triggered"]
    # a mode whose nominal is derived from the re-timed triggered run (which modes get a
    # measured job depends on wall-clock timing) re-runs quality because its nominal moved;
    # every other mode is reused
    changed = {r["mode"] for r in _manifest(h.root)["runs"]
               if r["nominal_ms"] != nominals[r["mode"]]}
    assert _rerun_modes(h.root, before, "quality") == sorted(
        {"silhouette_plus_triggered"} | changed)
    assert "seg_every_frame" not in changed and "silhouette_only" not in changed
    before = _dirs(h.root)
    original = h.exp8.Mode.method

    def method(self):                                          # history 30 -> 20
        if self.method_name == "pnp_maskless":
            return PnPMasklessMethod(depth_source=h.exp8.DEPTH_SOURCE, mapping="projection",
                                     history=20)
        return original(self)
    monkeypatch.setattr(h.exp8.Mode, "method", method)
    assert h.exp8.run(_args(h.root)) == 0
    assert _rerun_modes(h.root, before) == sorted(m.name for m in h.exp8.MODES[1:])


def test_model_ids_and_revisions_are_recorded_and_part_of_reuse(harness, monkeypatch):
    h = harness
    assert h.exp8.run(_args(h.root)) == 0
    manifest = _manifest(h.root)
    assert manifest["models"]["model_ids"] == {"edgetam": "yonigozlan/EdgeTAM-hf",
                                               "sam3": "facebook/sam3"}
    assert manifest["models"]["sources"]["sam3"]["revision"] == "rev-sam3-a"
    row = manifest["runs"][2]
    for path in (Path(row["timing_run_dir"]) / "realtime.json",
                 Path(row["quality_run_dir"]) / "run.json"):
        sources = json.loads(path.read_text())["mask_policy"]["models"]["sources"]
        assert sources == _sources()
    before = _dirs(h.root)
    monkeypatch.setattr(h.exp8, "_model_sources", lambda: _sources(edgetam_rev="rev-b"))
    assert h.exp8.run(_args(h.root)) == 0
    assert _rerun_modes(h.root, before) == sorted(m.name for m in h.exp8.MODES)


def test_model_sources_read_the_local_cache_without_network(monkeypatch):
    exp8 = _script()
    calls = []

    def fake(repo, filename):
        calls.append((repo, filename))
        return (f"/hub/models--x/snapshots/abc123/{filename}" if repo == "facebook/sam3"
                else None)
    monkeypatch.setattr(exp8, "try_to_load_from_cache", fake)
    assert exp8._model_sources() == {
        "edgetam": {"id": "yonigozlan/EdgeTAM-hf", "revision": None, "cached": False},
        "sam3": {"id": "facebook/sam3", "revision": "abc123", "cached": True}}


def test_manifest_git_provenance_separates_tracked_changes(harness):
    h = harness
    assert h.exp8.run(_args(h.root, mode="timing")) == 0
    manifest = _manifest(h.root)
    assert isinstance(manifest["git_commit"], str)
    assert isinstance(manifest["git_dirty"], bool)
    assert isinstance(manifest["git_tracked_dirty"], bool)
    assert manifest["git_dirty"] or not manifest["git_tracked_dirty"]


def test_quality_run_json_records_its_nominal_kind(harness):
    h = harness
    assert h.exp8.run(_args(h.root)) == 0
    for row in _manifest(h.root)["runs"]:
        run = json.loads((Path(row["quality_run_dir"]) / "run.json").read_text())
        assert run["exp8_nominal"]["nominal_kind"] == row["nominal_kind"]
        assert run["exp8_nominal"]["nominal_source_run_ids"] == row["nominal_source_run_id"]


def test_a_realtime_run_failing_verification_is_not_reused(harness):
    h = harness
    assert h.exp8.run(_args(h.root, mode="timing")) == 0
    row = next(r for r in _manifest(h.root)["runs"] if r["mode"] == "silhouette_plus_triggered")
    path = Path(row["timing_run_dir"]) / "realtime.json"
    doc = json.loads(path.read_text())
    doc["mask_policy"]["trigger"]["tau_edge"] = None
    path.write_text(json.dumps(doc))
    before = _dirs(h.root)
    assert h.exp8.run(_args(h.root, mode="timing")) == 0
    assert _rerun_modes(h.root, before) == ["silhouette_plus_triggered"]


def test_timing_alone_returns_2_when_the_gate_refuses(harness, monkeypatch):
    h = harness

    def busy():
        raise RuntimeError("R19 timing gate: another benchmark/test process is active")
    monkeypatch.setattr(h.exp8, "_assert_timing_host_idle", busy)
    assert h.exp8.run(_args(h.root, mode="timing")) == 2


def test_fully_reused_manifest_records_prompts_and_a_models_note(harness):
    h = harness
    assert h.exp8.run(_args(h.root)) == 0
    assert h.exp8.run(_args(h.root)) == 0
    manifest = _manifest(h.root)
    assert manifest["prompts"] == {h.clip.id: {"prompt": "a toy", "source": "explicit"}}
    assert manifest["models"]["loaded"] is False
    assert "reused" in manifest["models"]["note"]
    assert manifest["models"]["model_ids"]["sam3"] == "facebook/sam3"


def test_timing_mode_order_rotates_per_clip_and_is_recorded(harness):
    exp8 = harness.exp8
    names = [m.name for m in exp8.MODES]
    assert [m.name for m in exp8._mode_order(0)] == names
    assert [m.name for m in exp8._mode_order(2)] == names[2:] + names[:2]
    assert [m.name for m in exp8._mode_order(6)] == names
    assert exp8.run(_args(harness.root, mode="timing")) == 0
    assert _manifest(harness.root)["timing_mode_order"] == {harness.clip.id: names}


def test_timing_mode_order_ignores_the_clips_filter(harness, monkeypatch):
    """The rotation index is the clip's place in the whole split, so a --clips run (or a
    resume) times the modes in the same order as the full sweep."""
    exp8 = harness.exp8
    specs = exp8._matrix_specs([], False)
    other = ClipSpec("synthetic", {"name": "another_clip_seed1"}, ["gt"], "synthetic", False)
    monkeypatch.setattr(exp8, "_matrix_specs",
                        lambda clips, dev: specs if clips else [other, *specs])
    assert exp8.run(_args(harness.root, mode="timing", clips=["tiny"])) == 0
    names = [m.name for m in exp8.MODES]
    assert _manifest(harness.root)["timing_mode_order"] == {harness.clip.id: names[1:] + names[:1]}


COLOURS = {"pink", "red", "green", "blue", "yellow", "orange", "purple", "violet", "white",
           "black", "grey", "gray", "brown", "magenta", "cyan", "golden", "silver"}


def test_synthetic_prompts_are_shape_only_and_probed_on_every_synthetic_clip():
    """Ruling Q43a: the seed sets the materials, so no colour; every synthetic clip of the
    exp8 matrix (both splits) has a frame-0 probe of its prompt with pick IoU >= 0.5."""
    from wrap3d.data.masks import WEAK_PICK_IOU
    exp8 = _script()
    for prompt in exp8.SYNTHETIC_PROMPTS.values():
        assert not set(prompt.lower().replace("-", " ").split()) & COLOURS, prompt
    synthetic = [s for s in exp8.EVAL_MATRIX["exp8"] if s.clip_id.startswith("synthetic/")]
    assert {bool(s.dev) for s in synthetic} == {True, False}
    assert sorted(exp8.SYNTHETIC_PROMPT_PROBE) == sorted(s.clip_id for s in synthetic)
    for spec in synthetic:
        shape = next(k for k in exp8.SYNTHETIC_PROMPTS if k in spec.clip_id.split("/")[1])
        prompt, n, iou = exp8.SYNTHETIC_PROMPT_PROBE[spec.clip_id]
        assert prompt == exp8.SYNTHETIC_PROMPTS[shape]
        assert n >= 1 and iou >= WEAK_PICK_IOU


def test_manifest_records_the_prompt_probe(harness, monkeypatch):
    exp8 = harness.exp8
    monkeypatch.setattr(exp8, "SYNTHETIC_PROMPT_PROBE",
                        {harness.clip.id: ("a toy", 1, 0.97)})
    assert exp8.run(_args(harness.root, mode="timing")) == 0
    manifest = _manifest(harness.root)
    assert "Q43a" in manifest["synthetic_prompt_probe_note"]
    assert manifest["prompts"][harness.clip.id] == {
        "prompt": "a toy", "source": "explicit",
        "probe": {"prompt": "a toy", "n_instances": 1, "best_iou": 0.97,
                  "matches_prompt": True}}


def test_runs_without_the_device_lock_are_not_reused(harness):
    """Timing from before the process-wide model lock (fix round 2) is re-run."""
    h = harness
    assert h.exp8.run(_args(h.root)) == 0
    for path in (h.root / "exp8").glob("*/*/*/*.json"):
        if path.name in ("realtime.json", "run.json"):
            doc = json.loads(path.read_text())
            if "mask_policy" in doc:
                doc["mask_policy"].pop("model_lock", None)
                path.write_text(json.dumps(doc))
    before = _dirs(h.root)
    assert h.exp8.run(_args(h.root)) == 0
    assert _rerun_modes(h.root, before, "timing") == sorted(m.name for m in h.exp8.MODES)
