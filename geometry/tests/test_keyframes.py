from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from wrap3d.camera import make_pose, rotation_angle_deg
from wrap3d.data.synthetic import load_synthetic
from wrap3d.keyframes import Keyframe, KeyframeStore, match, relocalize, sift_features
from wrap3d.methods.pnp import _bilinear
from wrap3d.synthetic.catalog import CATALOG
from wrap3d.synthetic.generate import generate_scene
from wrap3d.synthetic.trajectories import rot_y


def _pose(yaw):
    return make_pose(rot_y(yaw), [0, 0, 0])


def _empty_keyframe(frame, yaw):
    return Keyframe(frame, _pose(yaw), np.empty((0, 2)), np.empty((0, 128)),
                    np.empty(0, int), np.empty((0, 3)), np.zeros((1, 1), bool))


def test_store_never_evicts_kf0():
    store = KeyframeStore(max_keyframes=3)
    for frame, yaw in enumerate((0, 1, 40, 90)):
        store.add(_empty_keyframe(frame, yaw))
    assert [kf.frame for kf in store.all()] == [0, 2, 3]

    fixed = KeyframeStore(max_keyframes=1)
    fixed.add(_empty_keyframe(0, 0))
    fixed.add(_empty_keyframe(1, 90))
    assert [kf.frame for kf in fixed.all()] == [0]


def test_nearest_by_rotation():
    store = KeyframeStore()
    store.add(_empty_keyframe(0, 0))
    store.add(_empty_keyframe(10, 60))
    store.add(_empty_keyframe(5, 40))
    pred = _pose(55)
    pred[:3, 3] = [10, -20, 30]
    assert store.nearest(pred).frame == 10
    assert store.nearest(_pose(50)).frame == 5


def test_match_ratio_rejects_ambiguous_neighbors():
    query = np.zeros((2, 128), np.float32)
    query[:, 0] = [0, 5]
    train = np.zeros((3, 128), np.float32)
    train[:, 0] = [1, 4, 6]
    np.testing.assert_array_equal(match(query, train), [[0, 0]])
    assert match(query, train[:1]).shape == (0, 2)


def test_sift_features_fall_back_to_orb(monkeypatch, caplog):
    monkeypatch.delattr(cv2, "SIFT_create", raising=False)
    gray = np.random.default_rng(42).integers(0, 256, (160, 160), dtype=np.uint8)
    mask = np.zeros_like(gray, dtype=bool)
    mask[45:115, 45:115] = True
    points, desc = sift_features(gray, mask, max_n=20)
    pixels = np.rint(points).astype(int)
    assert 1 < len(points) <= 20 and mask[pixels[:, 1], pixels[:, 0]].all()
    assert desc.shape == (len(points), 128) and desc.dtype == np.uint8
    pairs = match(desc, desc)
    assert len(pairs) > 0 and np.array_equal(pairs[:, 0], pairs[:, 1])
    assert "ORB" in caplog.text


def test_match_uses_hamming_for_orb():
    query = np.zeros((1, 128), np.uint8)
    train = np.zeros((3, 128), np.uint8)
    train[:, 0] = [128, 3, 7]
    np.testing.assert_array_equal(match(query, train), [[0, 0]])


def _catalog_clip(name):
    root = Path(__file__).resolve().parents[1] / "data" / "synthetic" / name
    if not (root / "scene.json").is_file():
        pytest.skip(f"catalog clip data/synthetic/{name} not generated")
    return load_synthetic(root)


def _inputs(clip, frame):
    result = cv2.cvtColor(clip.frames[frame], cv2.COLOR_RGB2GRAY), clip.masks["gt"][frame]
    assert result[0].shape == result[1].shape == (480, 640)
    return result


def _keyframe_at(clip, frame):
    gray, mask = _inputs(clip, frame)
    # Only the reference frame supplies object geometry. Query poses are scored separately.
    gt = clip.dense_gt.frame(frame)
    keypoints, descriptors = sift_features(gray, mask)
    points = _bilinear(gt.obj_xyz, keypoints)
    valid = np.isfinite(points).all(axis=1)
    return Keyframe(frame, gt.T_cam_obj, keypoints[valid], descriptors[valid],
                    np.flatnonzero(valid), points[valid], mask)


def _store_frame_zero(clip):
    store = KeyframeStore()
    anchor = _keyframe_at(clip, 0)
    store.add(anchor)
    return store, anchor.T_cam_obj


@pytest.mark.parametrize(("name", "return_frame", "gap_frame"), [
    ("asymmetric_turn_return_seed0", 76, None),
    ("asymmetric_turn_away_return_long_seed0", 275, 149),
])
def test_relocalize_after_gap(name, return_frame, gap_frame):
    clip = _catalog_clip(name)
    store, last = _store_frame_zero(clip)
    if gap_frame is not None:
        pose, diag = relocalize(*_inputs(clip, gap_frame), store, clip.K, last)
        assert pose is None and diag["reason"].startswith("guard:"), diag

    truth = clip.dense_gt.frame(return_frame).T_cam_obj
    assert rotation_angle_deg(last[:3, :3].T @ truth[:3, :3]) > 5

    pose, diag = relocalize(*_inputs(clip, return_frame), store, clip.K, last)
    assert pose is not None, diag
    assert rotation_angle_deg(pose[:3, :3].T @ truth[:3, :3]) < 2


def test_relocalize_tries_keyframes_beyond_nearest():
    clip = _catalog_clip("asymmetric_turn_return_seed0")
    store = KeyframeStore()
    last = clip.dense_gt.frame(0).T_cam_obj
    empty = replace(_empty_keyframe(0, 0), T_cam_obj=last)
    store.add(empty)
    store.add(_keyframe_at(clip, 5))
    assert store.nearest(last) is empty

    pose, diag = relocalize(*_inputs(clip, 89), store, clip.K, last)
    assert pose is not None and diag["keyframe"] == 5, diag


@pytest.mark.slow
def test_relocalize_rejects_repeated_texture(tmp_path):
    cfg = replace(CATALOG["plane_turn_return_seed0"], name="plane_turn_return_checkerboard_seed0",
                  material="checkerboard")
    clip = load_synthetic(generate_scene(cfg, tmp_path))
    store, last = _store_frame_zero(clip)
    for t in range(len(clip.frames)):
        pose, diag = relocalize(*_inputs(clip, t), store, clip.K, last)
        if pose is None:
            assert diag["reason"].startswith("guard:"), (t, diag)
        else:
            truth = clip.dense_gt.frame(t).T_cam_obj
            assert rotation_angle_deg(pose[:3, :3].T @ truth[:3, :3]) < 5, (t, diag)


@pytest.mark.parametrize("reason", ["inliers", "reprojection", "rotation"])
def test_relocalize_guards(reason, caplog):
    clip = _catalog_clip("asymmetric_turn_return_seed0")
    store, last = _store_frame_zero(clip)
    gray, mask = _inputs(clip, 76)
    pose, diag = relocalize(gray, mask, store, clip.K, last)
    assert pose is not None, diag
    settings = {}
    if reason == "inliers":
        assert diag["n_matches"] > diag["n_inliers"]
        settings["min_inliers"] = diag["n_inliers"] + 1
    elif reason == "reprojection":
        settings["max_reproj"] = diag["reproj_median_px"]
    else:
        last = last @ _pose(120)

    with caplog.at_level("INFO", logger="wrap3d.keyframes"):
        pose, diag = relocalize(gray, mask, store, clip.K, last, **settings)
    assert pose is None and diag["reason"] == f"guard:{reason}"
    assert diag["reason"] in caplog.text
