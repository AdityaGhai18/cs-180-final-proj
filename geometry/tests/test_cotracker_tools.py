import json
import warnings

with warnings.catch_warnings():
    # matplotlib 3.9.2 (root pin) calls pyparsing names that pyparsing 3.3 deprecates.
    warnings.filterwarnings("ignore", message=r"'\w+' deprecated - use", category=DeprecationWarning)
    import matplotlib

    matplotlib.use("Agg")   # headless: the ClickTool handlers are tested without a display

import numpy as np
import pytest

from wrap3d.data.clip import Clip


def _clip(n=12, h=60, w=80):
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(n)]
    mask = np.zeros((h, w), bool)
    mask[10:50, 15:65] = True
    return Clip(id="test/clip", frames=frames, timestamps=np.arange(n) / 30.0, K=None,
                masks={"m": [mask] * n}, meta={"scene_type": "indoor"})


def test_round_trip_filter():
    from wrap3d.groundtruth.cotracker import round_trip_filter

    seeds = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    fwd = np.repeat(seeds[:, None], 5, axis=1)
    rev = fwd.copy()
    rev[0, 0] += [1.5, 0.0]     # returns within 1.5 px: kept
    rev[1, 0] += [0.0, 3.0]     # returns 3 px away: dropped
    rev[2, 0] += [1.2, 0.9]     # 1.5 px diagonally: kept
    keep = round_trip_filter(fwd, rev, seeds, tol_px=2.0)
    assert keep.tolist() == [True, False, True]


class _StillModel:
    """Stands in for CoTracker3: every point stays at its query position, always visible."""

    def __call__(self, video, queries):
        import torch

        b, t = video.shape[:2]
        n = queries.shape[1]
        tracks = queries[:, None, :, 1:].expand(b, t, n, 2).clone()
        return tracks, torch.ones(b, t, n, dtype=torch.bool)


def test_pseudo_label_metadata():
    from wrap3d.groundtruth.cotracker import COTRACKER_COMMIT, pseudo_label

    clip = _clip()
    err = {"median_px": 1.1, "p95_px": 4.2}
    ls = pseudo_label(_StillModel(), clip, "m", n=10, error=err, window=5)   # anchored windows
    assert ls.source == "cotracker3_pseudo" and ls.strength == "pseudo"
    assert ls.annotator == f"cotracker3@{COTRACKER_COMMIT}"
    assert len(COTRACKER_COMMIT) == 40
    assert ls.pseudo_label_error_px["median_px"] == 1.1
    assert ls.pseudo_label_error_px["p95_px"] == 4.2
    assert ls.target["mask_source"] == "m" and ls.target["round_trip_tol_px"] == 2.0
    assert ls.frames == list(range(clip.n_frames))
    assert 0 < len(ls.landmarks) <= 10
    mask = clip.masks["m"][0]
    for lm in ls.landmarks:
        assert lm.first_frame == 0 and len(lm.track) == clip.n_frames
        x, y, state = lm.track[0]
        assert state == "visible" and mask[int(round(y)), int(round(x))]


def test_click_tool_state_machine(tmp_path):
    from wrap3d.groundtruth.click_tool import ClickTool

    clip = _clip()
    tool = ClickTool(clip, annotator="tester", root=tmp_path)
    tool.on_key("v")
    tool.on_click(10, 20)
    tool.on_key("right")
    assert tool.t == 5
    tool.on_key("o")
    path = tool.on_key("s")
    doc = json.loads(path.read_text())
    assert doc["source"] == "human" and doc["strength"] == "human"
    assert doc["annotator"] == "tester"
    track = doc["landmarks"][0]["track"]
    assert track[0] == [10.0, 20.0, "visible"]
    assert track[5][2] == "occluded"
    assert all(e is None for i, e in enumerate(track) if i not in (0, 5))


def test_contact_sheet_writes_png(tmp_path):
    import cv2

    from wrap3d.groundtruth.contact_sheet import contact_sheet
    from wrap3d.groundtruth.schema import Landmark, LandmarkSet

    clip = _clip()
    lms = [Landmark(i, 0, {t: (20.0 + i, 30.0, "visible" if t < 8 else "occluded")
                           for t in range(clip.n_frames)}) for i in range(3)]
    ls = LandmarkSet("test/clip", {}, "human", "human", "t", {}, list(range(clip.n_frames)), lms)
    out = contact_sheet(clip, ls, tmp_path / "sheet.png", crop=16, every=5)
    img = cv2.imread(str(out))
    assert img is not None
    assert img.shape[0] >= 3 * 16 and img.shape[1] >= 3 * 16   # 3 rows, frames 0, 5, 10


@pytest.mark.slow
def test_cotracker_runs_on_car_shadow():
    from wrap3d.groundtruth.cotracker import load_cotracker, validate_on_tapvid

    model = load_cotracker()
    res = validate_on_tapvid(model, ["davis/car-shadow"])
    assert res["n_points"] > 0
    assert np.isfinite(res["median_px"]) and res["median_px"] < 4.0
    assert res["p95_px"] >= res["median_px"]
