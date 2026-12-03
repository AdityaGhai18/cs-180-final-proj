import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from wrap3d.data.synthetic import load_synthetic
from wrap3d.methods.base import InitData, validate_output
from wrap3d.methods.flow import FlowMethod
from wrap3d.runner import RunConfig, run_offline
from wrap3d.texture import Placement

SYNTH = Path(__file__).resolve().parents[1] / "data" / "synthetic"


def _cfg(**kw):
    base = dict(experiment="test", mask_source="gt", landmark_source="synthetic",
                write_videos=False)
    base.update(kw)
    return RunConfig(**base)


def _slip_median(clip, tmp_path, method):
    run_dir = run_offline(clip, method, _cfg(), out_root=tmp_path)
    return json.loads((run_dir / "metrics.json").read_text())["slip"]["median"]


def _init(clip, method):
    mask0 = clip.masks["gt"][0]
    ys, xs = np.nonzero(mask0)
    pl = Placement.from_mask(mask0)
    method.initialize(InitData(frame=clip.frame(0), mask=mask0,
                               timestamp=float(clip.timestamps[0]), K=None, placement=pl))
    return pl


def test_flow_translate_slip(tiny_scene, tmp_path):
    clip = tiny_scene("plane", "translate")
    assert _slip_median(clip, tmp_path, FlowMethod()) < 0.05


@pytest.mark.slow
def test_flow_translate_slip_catalog_30_frames(tmp_path):
    clip = load_synthetic(SYNTH / "plane_translate_seed0")
    n = min(30, clip.n_frames)
    clip = dataclasses.replace(
        clip, frames=clip.frames[:n], timestamps=clip.timestamps[:n],
        masks={k: v[:n] for k, v in clip.masks.items()})
    assert _slip_median(clip, tmp_path, FlowMethod()) < 0.05


def test_newly_exposed_pixels_invalid(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    m = FlowMethod()
    _init(clip, m)
    total = bad = 0
    for t in range(clip.n_frames):
        mask = clip.masks["gt"][t]
        out = m.update(clip.frame(t), mask, float(clip.timestamps[t]))
        validate_output(out, mask)
        if t == 0:
            continue
        exposed = np.isnan(clip.dense_gt.frame(t).uv_ref).any(-1) & mask
        total += int(exposed.sum())
        bad += int((out.valid & exposed).sum())
    assert total > 0
    assert bad / total <= 0.05


def test_no_rgb_rewarp(tiny_scene):
    clip = tiny_scene("plane", "translate")
    m = FlowMethod()
    _init(clip, m)
    for t in range(3):
        m.update(clip.frame(t), clip.masks["gt"][t], float(clip.timestamps[t]))
    for name, v in vars(m).items():
        if isinstance(v, np.ndarray):
            assert v.ndim == 2 or name in ("uv_prev", "_uv_prev"), f"{name} {v.shape}"
            assert not (v.ndim == 3 and v.shape[-1] == 3 and v.dtype == np.uint8), name
    assert m._prev_gray.ndim == 2


@pytest.mark.parametrize("algo", ["dis", "farneback"])
def test_empty_mask_frame_is_lost(tiny_scene, algo):
    # Final review item 6: an empty-mask frame is lost, as in every other method.
    clip = tiny_scene("plane", "translate")
    m = FlowMethod(algo)
    _init(clip, m)
    for t in range(3):
        mask = clip.masks["gt"][t]
        out = m.update(clip.frame(t), mask, float(clip.timestamps[t]))
        assert not out.lost
    empty = np.zeros_like(np.asarray(clip.masks["gt"][3], bool))
    out = m.update(clip.frame(3), empty, float(clip.timestamps[3]))
    validate_output(out, empty)
    assert out.lost
    assert not out.valid.any()
