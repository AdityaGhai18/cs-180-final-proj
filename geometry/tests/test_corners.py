"""TMT / POT-280 corner parsing, corner landmarks, quad masks and the two clip readers."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from wrap3d.groundtruth.corners import (
    corners_to_landmarks, parse_pot_corners, parse_tmt_corners, quad_mask,
)

FIX = Path(__file__).parent / "fixtures"
UNIT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)   # UL, UR, LR, LL


def _known_h():
    return np.array([[1.2, 0.1, 30.0], [-0.05, 0.9, 12.0], [1e-4, -2e-4, 1.0]])


def _apply(h, pts):
    p = np.c_[pts, np.ones(len(pts))] @ h.T
    return p[:, :2] / p[:, 2:3]


def test_parse_tmt_fixture():
    corners = parse_tmt_corners(FIX / "tmt_gt_head.txt")
    assert corners.shape == (5, 4, 2)
    # frame00001.jpg is row 0; order UL, UR, LR, LL.
    np.testing.assert_allclose(corners[0], [[305, 295], [442, 288], [447, 475], [317, 482]])
    np.testing.assert_allclose(corners[1, 0], [305.06, 294.97])


def test_parse_tmt_rejects_bad_files(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("frame ulx uly urx ury lrx lry llx lly\nframe00002.jpg 1 2 3 4 5 6 7 8\n")
    with pytest.raises(ValueError, match="frame00001"):
        parse_tmt_corners(p)   # frames are 1-indexed and must be consecutive from 1
    p.write_text("a b c\nframe00001.jpg 1 2 3 4 5 6 7 8\n")
    with pytest.raises(ValueError, match="header"):
        parse_tmt_corners(p)


def test_parse_pot_fixture():
    corners, flags = parse_pot_corners(FIX / "pot_gt_head.txt", FIX / "pot_flag_head.txt")
    assert corners.shape == (6, 4, 2) and flags.shape == (6,)
    assert np.isnan(corners[[0, 2, 4]]).all()                 # all-zero rows are unannotated
    assert np.isfinite(corners[[1, 3, 5]]).all()
    np.testing.assert_allclose(corners[1, 0], [495.0015, 318.2022])   # TL first
    np.testing.assert_array_equal(flags, [0, 0, 0, 1, 0, 1])

def test_parse_pot_row_count_mismatch(tmp_path):
    (tmp_path / "f.txt").write_text("0\n0\n")
    with pytest.raises(ValueError, match="rows"):
        parse_pot_corners(FIX / "pot_gt_head.txt", tmp_path / "f.txt")


def test_homography_grid_exact():
    h = _known_h()
    corners = np.stack([_apply(h, UNIT), _apply(h @ np.diag([1.1, 0.9, 1.0]), UNIT)])
    ls = corners_to_landmarks("tmt/x", corners, planar=True)
    assert ls.source == "tmt_corners" and ls.strength == "exact"
    assert len(ls.landmarks) == 4 + 16
    ticks = np.linspace(0, 1, 6)[1:-1]
    grid = np.array([[u, v] for v in ticks for u in ticks])
    for t, hh in enumerate([h, h @ np.diag([1.1, 0.9, 1.0])]):
        want = np.r_[UNIT, grid]
        want = _apply(hh, want)
        got = np.array([ls.landmarks[i].track[t][:2] for i in range(20)])
        assert np.abs(got - want).max() < 1e-6
        assert all(ls.landmarks[i].track[t][2] == "visible" for i in range(20))
    assert isinstance(ls.landmarks[5].track[0][0], float)


def test_nonplanar_corners_only():
    corners = np.stack([_apply(_known_h(), UNIT)] * 3)
    ls = corners_to_landmarks("tmt/mug", corners, planar=False)
    assert len(ls.landmarks) == 4
    assert ls.frames == [0, 1, 2]


def test_flags_and_unannotated_frames():
    corners, flags = parse_pot_corners(FIX / "pot_gt_head.txt", FIX / "pot_flag_head.txt")
    ls = corners_to_landmarks("pot/V06_5", corners, planar=True, flags=flags, source="pot_corners")
    assert ls.source == "pot_corners" and len(ls.landmarks) == 20
    lm = ls.landmarks[0]
    assert set(lm.track) == {1, 3, 5}                          # no entry on unannotated frames
    assert [lm.track[t][2] for t in (1, 3, 5)] == ["visible", "occluded", "occluded"]
    assert "unannotated" in ls.notes and "flag" in ls.notes


def test_quad_mask_area():
    quad = np.array([[10, 10], [60, 12], [58, 40], [8, 38]], float)
    m = quad_mask(quad, (50, 80))
    assert m.shape == (50, 80) and m.dtype == bool
    x, y = quad[:, 0], quad[:, 1]
    shoelace = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    assert m.sum() == pytest.approx(shoelace, rel=0.05)
    assert not quad_mask(np.full((4, 2), np.nan), (50, 80)).any()


def _write_tmt(root, name, n=3, size=(48, 64)):
    d = root / name / name
    d.mkdir(parents=True)
    (root / "gt").mkdir()
    rows = ["frame\tulx\tuly\turx\tury\tlrx\tlry\tllx\tlly"]
    for i in range(n):
        cv2.imwrite(str(d / f"frame{i + 1:05d}.jpg"), np.full((*size, 3), 30 * i, np.uint8))
        rows.append(f"frame{i + 1:05d}.jpg 10 10 40 10 40 30 10 30")
    (root / "gt" / f"{name}.txt").write_text("\n".join(rows) + "\n")


def test_load_tmt_fixture(tmp_path):
    from wrap3d.data.tmt import load_tmt

    _write_tmt(tmp_path, "dl_bookI_s1")
    clip = load_tmt("dl_bookI_s1", root=tmp_path, annotations=tmp_path / "ann")
    clip.validate()
    assert clip.id == "tmt/dl_bookI_s1" and clip.n_frames == 3
    assert clip.meta["scene_type"] == "indoor" and clip.K is None
    assert clip.meta["corners"].shape == (3, 4, 2)
    assert clip.masks["quad_from_corners"][1].sum() > 500
    assert clip.frame(0).shape == (48, 64, 3)
    with pytest.raises(ValueError, match="unknown TMT clip"):
        load_tmt("dl_nope_s1", root=tmp_path)
    (tmp_path / "gt" / "dl_bookI_s1.txt").write_text(
        (tmp_path / "gt" / "dl_bookI_s1.txt").read_text().rsplit("\n", 2)[0] + "\n")
    with pytest.raises(ValueError, match="2 corner rows but 3 frames"):
        load_tmt("dl_bookI_s1", root=tmp_path)


def test_load_pot_fixture(tmp_path):
    from wrap3d.data.pot280 import load_pot

    n, size = 6, (48, 64)
    (tmp_path / "V06").mkdir()
    (tmp_path / "annotation").mkdir()
    vw = cv2.VideoWriter(str(tmp_path / "V06" / "V06_5.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30.0,
                         (size[1], size[0]))
    for t in range(n):
        vw.write(np.full((*size, 3), 40 * t, np.uint8))
    vw.release()
    pts = "".join(" ".join(f"{float(v) / 12:.4f}" for v in ln.split()) + "\r\n"
                  for ln in (FIX / "pot_gt_head.txt").read_text().splitlines())
    (tmp_path / "annotation" / "V06_5_gt_points.txt").write_text(pts)
    (tmp_path / "annotation" / "V06_5_flag.txt").write_text((FIX / "pot_flag_head.txt").read_text())
    clip = load_pot("V06_5", root=tmp_path, annotations=tmp_path / "ann")
    clip.validate()
    assert clip.id == "pot/V06_5" and clip.n_frames == n and clip.meta["scene_type"] == "indoor"
    assert clip.meta["corners"].shape == (n, 4, 2)
    np.testing.assert_array_equal(clip.meta["flags"], [0, 0, 0, 1, 0, 1])
    # random access and repeat access agree with sequential decoding
    a, b = clip.frame(4).copy(), clip.frame(1).copy()
    assert abs(float(a.mean()) - 160) < 6 and abs(float(b.mean()) - 40) < 6
    assert not clip.masks["quad_from_corners"][0].any()      # unannotated frame
    assert clip.masks["quad_from_corners"][1].any()
    (tmp_path / "annotation" / "V06_5_flag.txt").write_text("0\n" * 5)
    with pytest.raises(ValueError, match="rows"):
        load_pot("V06_5", root=tmp_path)


def _write_avi(path, n=20, size=(32, 48)):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (size[1], size[0]))
    for t in range(n):
        vw.write(np.full((*size, 3), 10 * t, np.uint8))
    vw.release()


def test_avi_frames_cache_and_backward_access(tmp_path):
    from wrap3d.data.pot280 import AviFrames

    _write_avi(tmp_path / "a.avi")
    fr = AviFrames(tmp_path / "a.avi", cache_size=3)
    seq = [fr[t].copy() for t in range(20)]                  # reference, sequential
    fresh = AviFrames(tmp_path / "a.avi", cache_size=3)
    real = fresh._cap
    count = {"n": 0}

    class Counting:
        def read(self):
            count["n"] += 1
            return real.read()

        def grab(self):
            count["n"] += 1
            return real.grab()

        def set(self, *a):
            return real.set(*a)

    fresh._cap = Counting()
    for t in range(10):
        fresh[t]
    n_after_forward = count["n"]
    for t in range(9, 6, -1):                                # backward, within the LRU
        np.testing.assert_array_equal(fresh[t], seq[t])
    assert count["n"] == n_after_forward                     # no re-decoding
    for _ in range(5):                                       # frame 0 re-read every step
        np.testing.assert_array_equal(fresh[0], seq[0])
    assert count["n"] == n_after_forward
    np.testing.assert_array_equal(fresh[2], seq[2])          # evicted: rewind, still exact
    np.testing.assert_array_equal(fresh[19], seq[19])
    np.testing.assert_array_equal(fresh[-1], seq[19])
    out = fresh[3]
    out[:] = 0                                               # returned arrays are copies
    np.testing.assert_array_equal(fresh[3], seq[3])
    assert len(fresh._lru) <= 3


def test_avi_frames_recovers_after_failed_read(tmp_path):
    from wrap3d.data.pot280 import AviFrames

    _write_avi(tmp_path / "a.avi", n=5)
    fr = AviFrames(tmp_path / "a.avi")
    ref = [fr[t].copy() for t in range(5)]
    fr2 = AviFrames(tmp_path / "a.avi")
    fr2._n = 9                                               # claims more frames than exist
    with pytest.raises(ValueError, match="cannot decode"):
        fr2[8]
    assert fr2._next is None
    np.testing.assert_array_equal(fr2[3], ref[3])            # clean rewind afterwards
    with pytest.raises(IndexError):
        fr2[9]
