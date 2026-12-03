"""Task B1: per-frame depth sources aligned to frame-0 Depth Pro (spec §8.4, ruling Q20).

Fast tests stand fake models in for ``get_model`` (K30: the fast suite never loads a
model); the real-model checks are ``@slow``.
"""
import dataclasses
import json

import cv2
import numpy as np
import pytest

from wrap3d import depth as depth_mod
from wrap3d import depth_align
from wrap3d.camera import Intrinsics
from wrap3d.depth import (DepthResult, FrameDepthProvider, align_cache_path, frame_depth,
                          rescale_depth_to_focal)
from wrap3d.runner.offline import RunConfig, build_init

F_DP = 165.0          # focal the fake Depth Pro assumes (the clip's K has f = 150)
DP_SCALE = 1.25       # fake Depth Pro = 1.25 x true depth
REL_A, REL_B = 0.7, 0.05
METRIC_SCALE = 0.8    # fake DA-V2 metric = 0.8 x Depth Pro
BACKGROUND_Z = 3.0
ERODE_PX = 5


def _dp_depth(clip, t):
    z = clip.dense_gt.frame(t).depth * DP_SCALE
    return np.where(np.isfinite(z), z, BACKGROUND_Z).astype(np.float32)


class _Fake:
    """Stands in for ``DepthModel``: depth from the clip's GT depth at the frame's index."""

    def __init__(self, name, clip, fn, kind, focal=None):
        self.name, self.fn, self.kind, self.focal = name, fn, kind, focal
        self._sha = depth_mod._frame_sha     # bound now: spies on _frame_sha see only wrap3d's
        self.index = {self._sha(clip.frame(t)): t for t in range(clip.n_frames)}
        self.clip, self.calls = clip, []

    def predict(self, rgb):
        t = self.index[self._sha(rgb)]
        self.calls.append(t)
        return DepthResult(depth=self.fn(self.clip, t).astype(np.float32), kind=self.kind,
                           model_id=f"fake/{self.name}", focal_px=self.focal, device="cpu",
                           ms=7.0, dtype="float32")


def _rel(clip, t, drift=0.0):
    # 1/Z_dp = a*d + b at frame 0; from frame 1 on, d drifts by (1 + drift*t)
    return (1.0 / _dp_depth(clip, t) - REL_B) / REL_A * (1.0 + drift * t)


@pytest.fixture
def fakes(monkeypatch, tmp_path, tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    models = {
        "depthpro": _Fake("depthpro", clip, _dp_depth, "metric_Z", focal=F_DP),
        "dav2_rel_small": _Fake("dav2_rel_small", clip, lambda c, t: _rel(c, t, 0.1),
                                "relative_inverse"),
        "dav2_metric_indoor_small": _Fake("dav2_metric_indoor_small", clip,
                                          lambda c, t: METRIC_SCALE * _dp_depth(c, t),
                                          "metric_Z"),
    }
    monkeypatch.setattr(depth_mod, "get_model", lambda name: models[name])
    monkeypatch.setattr(depth_mod, "DEPTH_CACHE", tmp_path / "depth")
    monkeypatch.setattr(depth_mod, "DEPTH_ALIGN_CACHE", tmp_path / "depth_align")
    return clip, models, tmp_path


def _eroded(mask):
    k = np.ones((2 * ERODE_PX + 1, 2 * ERODE_PX + 1), np.uint8)
    return cv2.erode(mask.astype(np.uint8), k).astype(bool)


def _mask0(clip):
    return np.asarray(clip.masks["gt"][0], bool)


@pytest.mark.parametrize("source", ["dav2_rel_small", "dav2_metric"])
def test_frame_depth_units_match_frame0_fake_models(fakes, source):
    clip, _, _ = fakes
    mask = _mask0(clip)
    r = frame_depth(clip, source, 0, clip.K, mask0=mask)
    ref = rescale_depth_to_focal(_dp_depth(clip, 0), F_DP, clip.K.fx)
    m = _eroded(mask)
    ratio = np.median(r.depth[m] / ref[m])
    assert abs(ratio - 1) < 0.01
    assert r.kind == "metric_Z" and r.depth.dtype == np.float32
    assert r.depth.shape == mask.shape
    assert "depthpro" in r.note


def test_rescaled_to_K(fakes):
    clip, _, _ = fakes
    mask = _mask0(clip)
    K_dp = dataclasses.replace(clip.K, fx=F_DP, fy=F_DP)
    K_2x = dataclasses.replace(clip.K, fx=2 * F_DP, fy=2 * F_DP)
    at_dp = frame_depth(clip, "dav2_metric", 0, K_dp, mask0=mask)
    at_2x = frame_depth(clip, "dav2_metric", 0, K_2x, mask0=mask)
    m = _eroded(mask)
    np.testing.assert_allclose(at_dp.depth[m], _dp_depth(clip, 0)[m], rtol=1e-4)
    np.testing.assert_allclose(at_2x.depth[m], 2 * at_dp.depth[m], rtol=1e-5)
    assert at_dp.focal_px == F_DP and at_2x.focal_px == 2 * F_DP
    assert f"{2 * F_DP:g}/{F_DP:g}" in at_2x.note


def test_relative_fit_once_at_frame0_and_cached(fakes, monkeypatch):
    clip, models, tmp = fakes
    mask = _mask0(clip)
    frame_depth(clip, "dav2_rel_small", 0, clip.K, mask0=mask)
    path = align_cache_path(clip.id, "dav2_rel_small")
    assert path == tmp / "depth_align" / clip.id.replace("/", "__") / "dav2_rel_small.json"
    saved = json.loads(path.read_text())
    assert saved["model"] == "dav2_rel_small" and saved["ref_model"] == "depthpro"
    (entry,) = saved["fits"].values()
    assert entry["method"] == "inverse_affine" and entry["scale_only"] is False
    assert entry["a"] == pytest.approx(REL_A, rel=1e-3)
    assert entry["b"] == pytest.approx(REL_B, rel=1e-2)
    assert entry["erode_px"] == ERODE_PX and entry["ref_focal_px"] == F_DP

    # frame 3 reuses the frame-0 fit: no refit even though DA-V2's scale drifted since
    def refit(*a, **k):
        raise AssertionError("refit after frame 0")

    monkeypatch.setattr(depth_align, "fit_inverse_affine", refit)
    monkeypatch.setattr(depth_mod, "fit_inverse_affine", refit)
    r3 = frame_depth(clip, "dav2_rel_small", 3, clip.K, mask0=mask)
    m = _eroded(np.asarray(clip.masks["gt"][3], bool))
    expected = 1.0 / (REL_A * _rel(clip, 3, 0.1) + REL_B) * clip.K.fx / F_DP
    np.testing.assert_allclose(r3.depth[m], expected[m], rtol=1e-3)
    assert not np.allclose(r3.depth[m], (_dp_depth(clip, 3) * clip.K.fx / F_DP)[m], rtol=0.05)
    assert models["depthpro"].calls == [0]          # Depth Pro only ever on frame 0
    assert models["dav2_rel_small"].calls == [0, 3]


def test_new_mask_adds_fit_entry(fakes):
    clip, _, _ = fakes
    mask = _mask0(clip)
    smaller = _eroded(mask)
    frame_depth(clip, "dav2_rel_small", 0, clip.K, mask0=mask)
    frame_depth(clip, "dav2_rel_small", 0, clip.K, mask0=smaller)
    saved = json.loads(align_cache_path(clip.id, "dav2_rel_small").read_text())
    assert len(saved["fits"]) == 2
    counts = sorted(e["n_pixels"] for e in saved["fits"].values())
    assert counts[0] < counts[1]


def test_dav2_metric_scene_model_and_scale_fit(fakes):
    clip, _, _ = fakes
    r = frame_depth(clip, "dav2_metric", 0, clip.K, mask0=_mask0(clip))
    saved = json.loads(align_cache_path(clip.id, "dav2_metric").read_text())
    assert clip.meta["scene_type"] == "indoor"
    assert saved["model"] == "dav2_metric_indoor_small"
    (entry,) = saved["fits"].values()
    assert entry["method"] == "scale"
    assert entry["a"] == pytest.approx(1 / METRIC_SCALE, rel=1e-3)
    assert r.model_id == "fake/dav2_metric_indoor_small"


def test_frame_depth_marks_invalid_pixels_nan(fakes, monkeypatch):
    clip, models, _ = fakes

    def with_holes(c, t):
        d = METRIC_SCALE * _dp_depth(c, t)
        d[:4] = np.nan
        d[4:8] = -1.0
        return d

    models["dav2_metric_indoor_small"].fn = with_holes
    r = frame_depth(clip, "dav2_metric", 0, clip.K, mask0=_mask0(clip))
    assert np.isnan(r.depth[:8]).all()
    assert (r.depth[8:] > 0).all()


@pytest.mark.parametrize("source", ["vda_stream_rel", "vda_stream_metric"])
def test_vda_sources_deferred(fakes, source):
    clip, models, _ = fakes
    with pytest.raises(NotImplementedError, match="deferred"):
        frame_depth(clip, source, 0, clip.K, mask0=_mask0(clip))
    assert all(not m.calls for m in models.values())


@pytest.mark.parametrize("source", ["depthpro", "dav2_metric_indoor_small", "bogus"])
def test_unknown_or_reference_source_rejected(fakes, source):
    clip, _, _ = fakes
    with pytest.raises(ValueError, match="per-frame depth source"):
        frame_depth(clip, source, 0, clip.K, mask0=_mask0(clip))


def test_frame_depth_rejects_size_mismatch(fakes):
    clip, _, _ = fakes
    mask = _mask0(clip)
    K_small = dataclasses.replace(clip.K, width=80, height=60)
    with pytest.raises(ValueError, match="K"):
        frame_depth(clip, "dav2_rel_small", 0, K_small, mask0=mask)
    with pytest.raises(ValueError, match="mask"):
        frame_depth(clip, "dav2_rel_small", 0, clip.K, mask0=mask[:60])


def test_empty_alignment_mask_raises_clearly(fakes):
    clip, _, _ = fakes
    with pytest.raises(ValueError, match="frame-0 alignment"):
        frame_depth(clip, "dav2_rel_small", 0, clip.K, mask0=np.zeros_like(_mask0(clip)))


def test_relative_scale_only_fallback_on_near_constant_depth(fakes):
    clip, models, _ = fakes
    # a near-constant predictor is inseparable from the constant column: A5 falls back
    # to b = 0 and frame_depth records it
    models["dav2_rel_small"].fn = lambda c, t: np.full(c.frame(t).shape[:2], 2.0, np.float32)
    r = frame_depth(clip, "dav2_rel_small", 0, clip.K, mask0=_mask0(clip))
    (entry,) = json.loads(align_cache_path(clip.id, "dav2_rel_small").read_text())["fits"].values()
    assert entry["method"] == "inverse_affine"
    assert entry["scale_only"] is True and entry["b"] == 0.0
    assert "scale-only fallback" in r.note


class _CountingFrames:
    def __init__(self, frames):
        self.frames, self.reads = frames, []

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, t):
        self.reads.append(t)
        return self.frames[t]


def test_provider_memoises_alignment(fakes, monkeypatch):
    clip, _, _ = fakes
    frames = _CountingFrames(clip.frames)
    counted = dataclasses.replace(clip, frames=frames)
    provider = FrameDepthProvider(counted, _mask0(clip), clip.K)
    alignments, hashes = [], []
    real_alignment, real_sha = depth_mod.frame_alignment, depth_mod._frame_sha
    monkeypatch.setattr(depth_mod, "frame_alignment",
                        lambda *a, **k: alignments.append(a[1]) or real_alignment(*a, **k))
    monkeypatch.setattr(depth_mod, "_frame_sha",
                        lambda f: hashes.append(f.shape) or real_sha(f))

    first = provider("dav2_rel_small", 1)
    assert alignments == ["dav2_rel_small"] and 0 in frames.reads
    frames.reads.clear(), alignments.clear(), hashes.clear()

    second = provider("dav2_rel_small", 2)
    assert alignments == [] and frames.reads == [2]   # no frame-0 load, no JSON re-read
    assert len(hashes) == 1                            # only frame 2's depth-cache key
    want = frame_depth(clip, "dav2_rel_small", 2, clip.K, mask0=_mask0(clip))
    np.testing.assert_array_equal(second.depth, want.depth)
    assert second.note == want.note and first.note == want.note

    alignments.clear()
    provider("dav2_metric", 2)                       # another source fits on first use
    assert alignments == ["dav2_metric"]


class _NeedsK:
    name, needs_K = "needs_k", True

    def initialize(self, init):
        pass


class _NoK(_NeedsK):
    name, needs_K = "no_k", False


def test_build_init_hands_methods_a_nonprivileged_frame_depth(fakes):
    clip, _, _ = fakes
    cfg = RunConfig("B1", "gt", None, controls={"gt_depth_frames": lambda t: None})
    init = build_init(clip, _NeedsK(), cfg)
    provider = init.frame_depth
    assert isinstance(provider, FrameDepthProvider)
    t = init.frame_index(clip.timestamps[2])
    got = provider("dav2_rel_small", t)
    want = frame_depth(clip, "dav2_rel_small", t, clip.K, mask0=_mask0(clip))
    np.testing.assert_array_equal(got.depth, want.depth)
    assert provider.K is init.K
    # the provider holds no Clip: nothing privileged is reachable through it
    reachable = [v for v in vars(provider).values()] + list(vars(provider._clip).values())
    assert not any(v is clip or v is clip.dense_gt or v is clip.landmarks or v is clip.masks
                   or v is clip.meta for v in reachable)
    assert not hasattr(provider._clip, "dense_gt") and not hasattr(provider._clip, "masks")
    assert build_init(clip, _NoK(), cfg).frame_depth is None


# --- real models (cached locally; --runslow) --------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("source", ["dav2_rel_small", "dav2_metric"])
def test_frame_depth_units_match_frame0(source, tiny_scene, tmp_path, monkeypatch, capsys):
    """Real Depth Pro and DA-V2 on a synthetic scene: frame-0 output in Depth Pro units."""
    monkeypatch.setattr(depth_mod, "DEPTH_CACHE", tmp_path / "depth")
    monkeypatch.setattr(depth_mod, "DEPTH_ALIGN_CACHE", tmp_path / "depth_align")
    clip = tiny_scene("asymmetric", "turntable")
    mask = _mask0(clip)
    r0 = frame_depth(clip, source, 0, clip.K, mask0=mask)
    dp = depth_mod.cached_depth(clip, "depthpro", 0)
    ref = rescale_depth_to_focal(dp.depth, dp.focal_px, clip.K.fx)
    m = _eroded(mask) & np.isfinite(r0.depth)
    ratio = float(np.median(r0.depth[m] / ref[m]))
    rows = [frame_depth(clip, source, t, clip.K, mask0=mask) for t in (1, 2, 3)]
    with capsys.disabled():
        fit = json.loads(align_cache_path(clip.id, source).read_text())
        print(f"\n[{source}] frame-0 median ratio {ratio:.4f}; fit {list(fit['fits'].values())[0]}; "
              f"per-frame ms {[round(r.ms) for r in rows]} on {rows[0].device}/{rows[0].dtype}")
    assert abs(ratio - 1) < 0.01
    assert all(r.kind == "metric_Z" and r.focal_px == clip.K.fx for r in rows)
    assert all(np.isfinite(r.depth[_eroded(np.asarray(clip.masks["gt"][t], bool))]).mean() > 0.99
               for t, r in zip((1, 2, 3), rows))
