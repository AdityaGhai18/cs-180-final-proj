"""Experiment 8 threshold tuning (``wrap3d.runner.exp8_tuning``; rulings Q31, Q33, Q35)."""
import dataclasses
import math

import numpy as np
import pytest

from wrap3d.data.synthetic import load_synthetic
from wrap3d.runner.exp8_tuning import freeze_thresholds, tune_thresholds
from wrap3d.synthetic.config import tiny_config
from wrap3d.synthetic.generate import generate_scene


def _gt_depth(clip):
    return {"gt_depth": clip.dense_gt.frame(0).depth}


@pytest.fixture(scope="module")
def occlude_clip(tmp_path_factory):
    cfg = dataclasses.replace(tiny_config("asymmetric", "occlude_return"), n_frames=40,
                              supersample=1)
    return load_synthetic(generate_scene(cfg, tmp_path_factory.mktemp("exp8_tune_occlude")))


@pytest.fixture(scope="module")
def small_record(occlude_clip, tiny_scene):
    moving = tiny_scene("asymmetric", "turntable")
    rec = tune_thresholds(occlude_clip, moving, grid=(4.0, 20.0, math.inf),
                          depth_source="gt_depth", controls=_gt_depth)
    return rec, moving


def test_tune_thresholds_small(occlude_clip, small_record):
    rec, moving = small_record
    assert rec["clips"] == {"occlude": occlude_clip.id, "moving": moving.id}
    assert len(rec["candidates"]) == 3
    for c in rec["candidates"]:
        assert {"tau_occ", "max_run", "occlude_false_frac_free", "moving_false_frac",
                "feasible"} <= set(c)
        assert c["feasible"] == (c["moving_false_frac"] <= 0.05
                                 and c["occlude_false_frac_free"] <= 0.01)
    by_tau = {c["tau_occ"]: c for c in rec["candidates"]}
    # The check off marks nothing; a sub-noise threshold marks much of the turning object.
    assert by_tau[math.inf]["moving_false_frac"] == 0.0 and by_tau[math.inf]["feasible"]
    assert by_tau[4.0]["moving_false_frac"] > 0.05 and not by_tau[4.0]["feasible"]
    feasible = [c for c in rec["candidates"] if c["feasible"]]
    best = min(feasible, key=lambda c: (c["max_run"], c["moving_false_frac"], c["tau_occ"]))
    assert rec["tau_occ"] == best["tau_occ"] and rec["constraint_unmet"] is False
    assert np.isfinite(rec["tau_edge"]) and rec["tau_edge"] > 0
    assert rec["tau_edge_n_frames"]["occlude"] > 0 and rec["tau_edge_n_frames"]["moving"] > 0
    assert "git_commit" in rec and "date" in rec


def test_tune_thresholds_records_unmet_constraint(occlude_clip, tiny_scene):
    moving = tiny_scene("asymmetric", "turntable")
    rec = tune_thresholds(occlude_clip, moving, grid=(3.0, 4.0), depth_source="gt_depth",
                          controls=_gt_depth)
    assert not any(c["feasible"] for c in rec["candidates"])
    assert rec["constraint_unmet"] is True
    assert rec["tau_occ"] == min(rec["candidates"], key=lambda c: c["moving_false_frac"])["tau_occ"]


def test_freeze_accepts_only_the_dev_clips_with_depthpro(small_record, tmp_path):
    rec, _ = small_record
    path = tmp_path / "exp8_thresholds.json"
    with pytest.raises(ValueError, match="dev clips"):
        freeze_thresholds(rec, path)                    # tiny test clips
    dev = {**rec, "clips": {"occlude": "synthetic/asymmetric_occlude_return_long_seed0",
                            "moving": "synthetic/asymmetric_turntable_seed0"}}
    with pytest.raises(ValueError, match="depthpro"):
        freeze_thresholds(dev, path)                    # GT depth
    assert not path.exists()
    assert freeze_thresholds({**dev, "depth_source": "depthpro"}, path) == path
    assert path.exists()
