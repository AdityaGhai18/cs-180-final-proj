import json

import numpy as np
import pytest

from wrap3d.camera import Intrinsics
from wrap3d.data.clip import Clip, frames_sha256
from wrap3d.groundtruth.schema import (
    DenseGT,
    Landmark,
    LandmarkSet,
    load_landmarks,
    save_landmarks,
)
from wrap3d.texture import Placement


def _landmark_set(**kw):
    args = dict(
        clip_id="davis/car-shadow",
        clip_identity={"frames_sha256": "ab", "frame_count": 3, "resolution": [854, 480]},
        source="tapvid",
        strength="exact",
        annotator="tester",
        target={"instance_id": 1, "mask_source": "gt"},
        frames=[0, 1, 2],
        landmarks=[
            Landmark(0, 0, {0: (1.1, 2.2, "visible"), 2: (0.1 + 0.2, 5.5, "occluded")}),
            Landmark(1, 1, {1: (3.0, 4.0, "out_of_frame")}),
        ],
        notes="n",
        pseudo_label_error_px=None,
    )
    args.update(kw)
    return LandmarkSet(**args)


def test_landmarks_json_roundtrip(tmp_path):
    ls = _landmark_set()
    path = save_landmarks(ls, root=tmp_path)
    assert path == tmp_path / "davis__car-shadow" / "tapvid.json"
    raw = json.loads(path.read_text())
    assert raw["landmarks"][0]["track"][1] is None  # no entry for frame 1
    assert raw["landmarks"][0]["track"][0] == [1.1, 2.2, "visible"]
    assert load_landmarks(path) == ls
    ls2 = _landmark_set(pseudo_label_error_px={"median": 0.5, "p95": None})
    assert load_landmarks(save_landmarks(ls2, root=tmp_path)) == ls2


def test_invalid_strength_raises():
    with pytest.raises(ValueError):
        _landmark_set(strength="bogus")
    with pytest.raises(ValueError):
        _landmark_set(source="bogus")
    with pytest.raises(ValueError):
        Landmark(0, 0, {0: (1.0, 2.0, "hidden")})


def _clip(frame_hw=(480, 640), K=None, mask_hw=None, n_ts=2, meta=None):
    h, w = frame_hw
    frames = [np.zeros((h, w, 3), np.uint8) for _ in range(2)]
    mh, mw = mask_hw or frame_hw
    masks = {"gt": [np.zeros((mh, mw), bool) for _ in range(2)]}
    return Clip(
        id="synthetic/x", frames=frames, timestamps=np.arange(n_ts) / 30.0, K=K,
        masks=masks, landmarks={}, dense_gt=None,
        meta={"scene_type": "indoor"} if meta is None else meta,
    )


def test_clip_validate_resolution_mismatch():
    K = Intrinsics(fx=300, fy=300, cx=160, cy=120, width=320, height=240)
    with pytest.raises(ValueError) as e:
        _clip((480, 640), K=K).validate()
    msg = str(e.value)
    assert "640" in msg and "480" in msg and "320" in msg and "240" in msg
    _clip((240, 320), K=K).validate()
    _clip().validate()  # K None is fine
    with pytest.raises(ValueError, match="mask"):
        _clip(mask_hw=(100, 100)).validate()
    with pytest.raises(ValueError, match="timestamp"):
        _clip(n_ts=3).validate()
    with pytest.raises(ValueError, match="scene_type"):
        _clip(meta={}).validate()
    c = _clip()
    assert c.n_frames == 2 and c.frame(1) is c.frames[1]


def test_dense_gt_lazy_frame(tmp_path):
    (tmp_path / "gt").mkdir()
    H, W = 4, 5
    for t in (0, 1):
        np.savez(
            tmp_path / "gt" / f"{t:06d}.npz",
            uv_ref=np.full((H, W, 2), t, np.float32),
            obj_xyz=np.zeros((H, W, 3), np.float32),
            depth=np.full((H, W), 2.0 + t, np.float32),
            T_cam_obj=np.eye(4) * (1 + t),
            visible=np.ones((H, W), bool),
        )
    gt = DenseGT(tmp_path, Placement((1.0, 2.0), 10.0), diameter=0.2)
    assert gt.n_frames == 2 and gt.diameter == 0.2
    f = gt.frame(1)
    assert f.uv_ref.shape == (H, W, 2) and float(f.uv_ref[0, 0, 0]) == 1.0
    assert f.depth[0, 0] == 3.0 and f.visible.dtype == bool
    assert f.T_cam_obj.shape == (4, 4)


def test_frames_sha256_stable():
    a = [np.arange(12, dtype=np.uint8).reshape(2, 2, 3), np.ones((2, 2, 3), np.uint8)]
    h = frames_sha256(a)
    assert h == frames_sha256([f.copy() for f in a]) and len(h) == 64
    assert h != frames_sha256(a[::-1])
    assert h != frames_sha256([a[0].astype(np.int16), a[1]])
