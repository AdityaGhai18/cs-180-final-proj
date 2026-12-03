import cv2
import numpy as np

from wrap3d.camera import project, transform
from wrap3d.features import LKTracker


def _gray(clip, t):
    return cv2.cvtColor(clip.frame(t), cv2.COLOR_RGB2GRAY)


def test_tracks_synthetic_translate(tiny_scene):
    clip = tiny_scene("plane", "translate")
    gt0 = clip.dense_gt.frame(0)
    tracker = LKTracker()
    pts = tracker.detect(_gray(clip, 0), clip.masks["gt"][0])
    assert len(pts) >= 10
    xi = np.clip(np.round(pts).astype(int), 0, [159, 119])
    obj = gt0.obj_xyz[xi[:, 1], xi[:, 0]]

    cur, alive, errs = pts, np.ones(len(pts), bool), []
    for t in range(1, 11):
        cur, ok = tracker.track(_gray(clip, t - 1), _gray(clip, t), cur, clip.masks["gt"][t])
        alive &= ok
        truth = project(clip.K, transform(clip.dense_gt.frame(t).T_cam_obj, obj))
        errs.append(np.linalg.norm(cur - truth, axis=1)[alive])
    assert alive.sum() >= 5
    assert np.median(np.concatenate(errs)) < 0.5


def test_fb_check_drops_points_leaving_mask(tiny_scene):
    clip = tiny_scene("plane", "translate")
    tracker = LKTracker()
    g0, g1 = _gray(clip, 0), _gray(clip, 1)
    pts = tracker.detect(g0, clip.masks["gt"][0])
    new, ok = tracker.track(g0, g1, pts, clip.masks["gt"][1])
    assert ok.sum() > 0
    # a mask that excludes the left half drops exactly the points landing there
    half = clip.masks["gt"][1].copy()
    half[:, :80] = 0
    _, ok_half = tracker.track(g0, g1, pts, half)
    landed_in = np.round(new[:, 0]).astype(int) >= 80
    assert not ok_half[~landed_in].any()
    assert (ok_half <= ok).all() and ok_half.sum() < ok.sum()
    # unrelated frames fail the forward-backward check
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, g0.shape, dtype=np.uint8)
    _, ok_noise = tracker.track(g0, noise, pts, np.ones(g0.shape, np.uint8))
    assert ok_noise.sum() < ok.sum()
    # empty input
    e, eok = tracker.track(g0, g1, np.zeros((0, 2), np.float32), clip.masks["gt"][1])
    assert e.shape == (0, 2) and eok.shape == (0,)


def test_detect_respects_existing_spacing(tiny_scene):
    clip = tiny_scene("plane", "translate")
    tracker = LKTracker(min_distance=8)
    g, m = _gray(clip, 0), clip.masks["gt"][0]
    first = tracker.detect(g, m)
    existing = first[: len(first) // 2]
    new = tracker.detect(g, m, existing)
    assert new.dtype == np.float32 and new.shape[1] == 2
    d = np.linalg.norm(new[:, None] - existing[None], axis=2)
    assert (d >= 8).all()
    assert tracker.detect(g, np.zeros_like(m)).shape == (0, 2)
