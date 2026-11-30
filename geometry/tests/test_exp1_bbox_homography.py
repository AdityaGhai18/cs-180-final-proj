import json

import numpy as np

from wrap3d.methods.base import validate_output
from wrap3d.methods.bbox import BBoxMethod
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
