import pickle

import numpy as np
import pytest
from PIL import Image

from wrap3d.data.clip import Clip
from wrap3d.groundtruth.schema import load_landmarks, save_landmarks

PALETTE = [0, 0, 0, 128, 0, 0, 0, 128, 0] + [0] * (256 * 3 - 9)


def _write_davis(root, name, labels, size=None):
    """A fake DAVIS layout: JPEGImages/480p/<name>/*.jpg and palette Annotations."""
    img_dir = root / "JPEGImages/480p" / name
    ann_dir = root / "Annotations/480p" / name
    img_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    for t, lab in enumerate(labels):
        h, w = lab.shape
        Image.fromarray(np.full((h, w, 3), 40 * t, np.uint8)).save(img_dir / f"{t:05d}.jpg")
        p = Image.fromarray(lab.astype(np.uint8), mode="P")
        p.putpalette(PALETTE)
        if size is not None and t == len(labels) - 1:
            p = p.resize(size, Image.NEAREST)
        p.save(ann_dir / f"{t:05d}.png")


def _labels(n=3, h=24, w=32):
    out = []
    for t in range(n):
        lab = np.zeros((h, w), np.uint8)
        lab[4:12, 2 + t:10 + t] = 1
        lab[14:22, 18:28] = 2
        out.append(lab)
    return out


def test_load_davis_fixture(tmp_path):
    from wrap3d.data.davis import load_davis

    labels = _labels()
    _write_davis(tmp_path / "davis", "fake", labels)
    clip = load_davis("fake", 2, root=tmp_path / "davis", annotations=tmp_path / "ann")
    clip.validate()
    assert clip.id == "davis/fake#2"
    assert clip.n_frames == 3
    assert clip.K is None
    np.testing.assert_allclose(clip.timestamps, np.arange(3) / 30.0)
    assert clip.meta["target_instance"] == 2
    assert clip.meta["scene_type"] == "outdoor"
    assert clip.frame(1).shape == (24, 32, 3) and clip.frame(1).dtype == np.uint8
    for t in range(3):
        np.testing.assert_array_equal(clip.masks["gt"][t], labels[t] == 2)
    assert clip.landmarks == {}

    with pytest.raises(ValueError, match="instance 5"):
        load_davis("fake", 5, root=tmp_path / "davis", annotations=tmp_path / "ann")

    # Review Focus 3: an annotation at another resolution fails validate() clearly.
    _write_davis(tmp_path / "davis", "bad", labels, size=(16, 12))
    bad = load_davis("bad", 1, root=tmp_path / "davis", annotations=tmp_path / "ann")
    with pytest.raises(ValueError, match="mask 'gt' frame 2 is 16x12"):
        bad.validate()


def test_masks_cache_roundtrip(tmp_path):
    from wrap3d.data.masks import load_masks, save_masks

    rng = np.random.default_rng(0)
    masks = [rng.random((7, 11)) > 0.5 for _ in range(5)]   # odd width: packbits pads
    path = save_masks("davis/fake#2", "edgetam_cached", masks, root=tmp_path)
    assert path.parent.name == "davis__fake#2"
    back = load_masks("davis/fake#2", "edgetam_cached", root=tmp_path)
    assert len(back) == 5
    for a, b in zip(masks, back):
        assert b.dtype == bool and b.shape == (7, 11)
        np.testing.assert_array_equal(a, b)
    with pytest.raises(FileNotFoundError):
        load_masks("davis/fake#2", "other", root=tmp_path)


H, W, T = 40, 60, 3


def _tapvid_clip():
    mask = np.zeros((H, W), bool)
    mask[10:30, 15:45] = True
    frames = [np.full((H, W, 3), 10 * t, np.uint8) for t in range(T)]
    return Clip(id="davis/fake#1", frames=frames, timestamps=np.arange(T) / 30.0, K=None,
                masks={"gt": [mask] * T},
                meta={"scene_type": "outdoor", "target_instance": 1})


def _tapvid_pickle(tmp_path, px, occluded):
    """px: (N,T,2) pixel positions in the clip's frame; stored normalized like TAP-Vid."""
    points = (np.asarray(px, np.float32) / np.array([W, H], np.float32)).astype(np.float32)
    data = {"fake": {"video": np.zeros((T, 16, 16, 3), np.uint8), "points": points,
                     "occluded": np.asarray(occluded, bool)}}
    path = tmp_path / "tapvid_davis.pkl"
    path.write_bytes(pickle.dumps(data))
    return path


def test_tapvid_in_mask_filter(tmp_path):
    from wrap3d.groundtruth.tapvid import load_tapvid, tapvid_to_landmarks

    inside, edge, outside = (30, 20), (16, 20), (5, 5)
    px = [
        [inside] * T,                   # 0: starts inside -> kept
        [outside, inside, inside],      # 1: first *visible* point is inside -> kept
        [edge] * T,                     # 2: inside the mask but not the 3 px erosion -> dropped
        [outside] * T,                  # 3: outside -> dropped
        [inside, outside, outside],     # 4: occluded while inside, first visible outside -> dropped
        [(55, 35)] * T,                 # 5: outside -> dropped
    ]
    occ = np.zeros((6, T), bool)
    occ[1, 0] = True
    occ[4, 0] = True
    tv = load_tapvid(_tapvid_pickle(tmp_path, px, occ))
    assert set(tv["fake"]) >= {"points", "occluded", "video_shape"}
    assert tv["fake"]["points"].shape == (6, T, 2)
    assert tuple(tv["fake"]["video_shape"]) == (T, 16, 16, 3)

    ls = tapvid_to_landmarks("fake", tv, _tapvid_clip(), scale_mode="norm_x_size")
    assert ls.source == "tapvid" and ls.strength == "human_flow_assisted"
    assert sorted(lm.id for lm in ls.landmarks) == [0, 1]
    assert {lm.id: lm.first_frame for lm in ls.landmarks} == {0: 0, 1: 1}
    assert "2 of 6" in ls.notes and "weak" in ls.notes
    assert ls.target["instance_id"] == 1 and ls.target["scale_mode"] == "norm_x_size"
    assert ls.clip_identity["frame_count"] == T and ls.clip_identity["resolution"] == [W, H]


def test_tapvid_requires_scale_mode(tmp_path):
    from wrap3d.groundtruth.tapvid import load_tapvid, tapvid_to_landmarks

    tv = load_tapvid(_tapvid_pickle(tmp_path, [[(30, 20)] * T], np.zeros((1, T), bool)))
    with pytest.raises(TypeError):
        tapvid_to_landmarks("fake", tv, _tapvid_clip())
    with pytest.raises(ValueError, match="scale_mode"):
        tapvid_to_landmarks("fake", tv, _tapvid_clip(), scale_mode="pixels")
    short = _tapvid_clip()
    short.frames, short.timestamps, short.masks = short.frames[:2], short.timestamps[:2], {
        "gt": short.masks["gt"][:2]}
    with pytest.raises(ValueError, match="frames"):
        tapvid_to_landmarks("fake", tv, short, scale_mode="norm_x_size")


def test_tapvid_occluded_state(tmp_path):
    from wrap3d.groundtruth.tapvid import load_tapvid, tapvid_to_landmarks

    px = [[(30, 20), (32, 21), (W + 5, 21)]]
    occ = np.array([[False, True, False]])
    tv = load_tapvid(_tapvid_pickle(tmp_path, px, occ))
    ls = tapvid_to_landmarks("fake", tv, _tapvid_clip(), scale_mode="norm_x_size_minus_half")
    (lm,) = ls.landmarks
    assert [lm.track[t][2] for t in range(T)] == ["visible", "occluded", "out_of_frame"]
    x0, y0, _ = lm.track[0]
    assert type(x0) is float
    assert x0 == pytest.approx(29.5, abs=1e-4) and y0 == pytest.approx(19.5, abs=1e-4)

    back = load_landmarks(save_landmarks(ls, root=tmp_path / "ann"))
    assert back.landmarks[0].track == lm.track
    assert back.notes == ls.notes
