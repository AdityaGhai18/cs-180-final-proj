import json

import numpy as np

from wrap3d.methods.base import validate_output
from wrap3d.methods.bbox import BBoxMethod
from wrap3d.features import LKTracker
from wrap3d.methods.homography import HomographyMethod
from wrap3d.runner import RunConfig, run_offline
from wrap3d.runner.offline import build_init


def _cfg():
    return RunConfig(experiment="test", mask_source="gt", landmark_source="synthetic",
                     write_videos=False)


def _slip_median(clip, method, tmp_path):
    run_dir = run_offline(clip, method, _cfg(), out_root=tmp_path)
    return json.loads((run_dir / "metrics.json").read_text())["slip"]["median"]


def test_bbox_frame0_equals_placement(tiny_scene):
    clip = tiny_scene("plane", "translate")
    method = BBoxMethod()
    init = build_init(clip, method, _cfg())
    method.initialize(init)
    out = method.update(clip.frame(0), init.mask, 0.0)
    validate_output(out, init.mask)
    assert np.array_equal(out.valid, init.mask)
    ys, xs = np.nonzero(init.mask)
    pts = np.stack([xs, ys], 1)
    expected = init.placement.uv_of_pixels(pts)
    np.testing.assert_allclose(out.uv[ys, xs], expected, atol=1e-4)


def test_homography_plane_translate_slip(tiny_scene, tmp_path):
    clip = tiny_scene("plane", "translate")
    assert _slip_median(clip, HomographyMethod(), tmp_path) < 0.02


def test_homography_plane_tilt_slip(tiny_scene, tmp_path):
    clip = tiny_scene("plane", "tilt")
    assert _slip_median(clip, HomographyMethod(), tmp_path) < 0.02


def test_homography_too_few_tracks_lost(tiny_scene):
    clip = tiny_scene("plane", "translate")
    method = HomographyMethod()
    init = build_init(clip, method, _cfg())
    method.initialize(init)
    h, w = init.mask.shape
    for t in range(3):
        out = method.update(clip.frame(t), np.asarray(clip.masks["gt"][t], bool), float(t))
        assert not out.lost
    empty = np.zeros((h, w), bool)
    out = method.update(clip.frame(3), empty, 3.0)
    assert out.lost
    assert not out.valid.any()
    assert np.isnan(out.uv).all()
    assert out.diagnostics["n_tracks"] < 4
    validate_output(out, empty)


def _masks(clip):
    return [np.asarray(m, bool) for m in clip.masks["gt"]]


def test_homography_lost_then_recovers(tiny_scene):
    clip = tiny_scene("plane", "translate")
    method = HomographyMethod()
    init = build_init(clip, method, _cfg())
    method.initialize(init)
    masks = _masks(clip)
    lost, errs = [], {}
    for t in range(clip.n_frames):
        m = np.zeros_like(masks[t]) if t == 3 else masks[t]
        out = method.update(clip.frame(t), m, float(t))
        validate_output(out, m)
        lost.append(out.lost)
        if t >= 5:
            assert out.valid.any()
            gt = clip.dense_gt.frame(t)
            sel = out.valid & np.isfinite(gt.uv_ref).all(-1)
            err = np.linalg.norm(out.uv[sel] - gt.uv_ref[sel], axis=-1)
            errs[t] = np.median(err)
    assert lost[3] and not any(lost[:3]) and not any(lost[4:])
    # Re-anchoring uses the last good H, so the motion during the lost frames is an
    # unmodelled offset (documented drift caveat); what matters is that it does not grow
    # once tracking has resumed.
    assert max(errs.values()) - min(errs.values()) < 0.02


def test_homography_redetect_path_keeps_slip_low(tiny_scene, tmp_path):
    clip = tiny_scene("plane", "translate")
    method = HomographyMethod(tracker=None, redetect_frac=1.01)   # re-detect every frame
    assert _slip_median(clip, method, tmp_path) < 0.02


def test_homography_valid_within_mask0(tiny_scene):
    clip = tiny_scene("plane", "tilt")
    method = HomographyMethod()
    init = build_init(clip, method, _cfg())
    method.initialize(init)
    masks = _masks(clip)
    for t in range(clip.n_frames):
        out = method.update(clip.frame(t), masks[t], float(t))
        assert out.valid.any()
        validate_output(out, masks[t])
        # every valid pixel's source point (uv -> frame-0 pixel) lies in the frame-0 mask
        src = np.rint(out.uv[out.valid] * init.placement.tile_px
                      + np.asarray(init.placement.anchor)).astype(int)
        assert init.mask[src[:, 1], src[:, 0]].all()


class _BlindAfterInitTracker(LKTracker):
    """Real LK tracking, but every re-detection after initialization finds nothing."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def detect(self, gray, mask, existing=None):
        self.calls += 1
        if self.calls == 1:
            return super().detect(gray, mask, existing)
        return np.zeros((0, 2), np.float32)


def test_homography_redetect_finds_nothing_is_lost(tiny_scene):
    # Final review item 1: a recovery frame whose re-detection returns nothing must not
    # output the stale H as valid; it stays lost until tracks come back.
    clip = tiny_scene("plane", "translate")
    method = HomographyMethod(tracker=_BlindAfterInitTracker())
    init = build_init(clip, method, _cfg())
    method.initialize(init)
    masks = _masks(clip)
    for t in range(clip.n_frames):
        m = np.zeros_like(masks[t]) if t == 3 else masks[t]
        out = method.update(clip.frame(t), m, float(t))
        validate_output(out, m)
        if t < 3:
            assert not out.lost
        else:
            assert out.lost, t
            assert not out.valid.any()
            assert np.isnan(out.uv).all()
            assert out.diagnostics["n_tracks"] < 4
