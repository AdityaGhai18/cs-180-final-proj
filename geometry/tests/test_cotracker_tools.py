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
    ls = pseudo_label(_StillModel(), clip, "m", n=10, error=err, window=6, overlap=2)   # anchored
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


class _BadStretchModel:
    """Window-dependent fake tracker. Frame t carries t in pixel (0, 0, 0). Every point stays at its
    query, except in calls whose non-anchor frames include frames 16-18: there every estimate is
    off by 5 px in x (a wrong match that is consistent inside its own window)."""

    def __init__(self, occluded=()):
        self.occluded = set(occluded)

    def __call__(self, video, queries):
        import torch

        b, t = video.shape[:2]
        n = queries.shape[1]
        ids = video[0, 1:, 0, 0, 0].round().long().tolist()
        tracks = queries[:, None, :, 1:].expand(b, t, n, 2).clone()
        if any(16 <= i <= 18 for i in ids):
            tracks[:, 1:, :, 0] += 5.0
        vis = torch.ones(b, t, n, dtype=torch.bool)
        for j, i in enumerate(ids, start=1):
            if i in self.occluded:
                vis[:, j] = False
        return tracks, vis


def test_anchored_seam_check_drops_bad_window():
    from wrap3d.groundtruth.cotracker import pseudo_label, track_anchored

    clip = _clip(n=40)
    for t, f in enumerate(clip.frames):
        f[0, 0, 0] = t
    q = np.array([[0.0, 30.0, 30.0], [0.0, 40.0, 25.0]])
    out = track_anchored(_BadStretchModel(), clip.frames, q, window=10, overlap=3)
    # windows [1,10) [7,16) [13,22) [19,28) [25,34) [31,40); only [13,22) sees frames 16-18
    assert out.seams == [7, 13, 19, 25, 31]
    assert np.allclose(out.seam_px[:, 1:3], 5.0) and np.allclose(out.seam_px[:, [0, 3, 4]], 0.0)
    dropped = np.flatnonzero(~out.keep[0])
    assert dropped.tolist() == list(range(7, 25))   # owned frames of the three windows at the failed seams
    assert (out.keep[:, :7].all() and out.keep[:, 25:].all())

    ls = pseudo_label(_BadStretchModel(), clip, "m", n=5, error={"median_px": 1, "p95_px": 2},
                      window=10, overlap=3)
    assert ls.landmarks, "the end-to-end round trip itself passes"
    for lm in ls.landmarks:
        assert sorted(lm.track) == list(range(7)) + list(range(25, 40))
    sc = ls.pseudo_label_error_px["seams"]["seam_checks"]
    assert sc["failed"] == 2 * len(ls.landmarks) and sc["unchecked"] == 0
    assert "over 2 px" in ls.notes


def test_anchored_drops_windows_with_no_checked_seam():
    from wrap3d.groundtruth.cotracker import track_anchored

    clip = _clip(n=40)
    for t, f in enumerate(clip.frames):
        f[0, 0, 0] = t
    q = np.array([[0.0, 30.0, 30.0]])
    # Occluded on frames 19-33, so the seams at overlaps 19-21, 25-27 and 31-33 are unchecked;
    # the seam at 13-15 fails (the biased window), the one at 7-9 passes.
    out = track_anchored(_BadStretchModel(occluded=range(19, 34)), clip.frames, q, window=10, overlap=3)
    assert out.seam_px[0, 0] == 0 and out.seam_px[0, 1] == 5 and np.isnan(out.seam_px[0, 2:]).all()
    # Windows owning 7-12 and 13-18 straddle the failed seam; those owning 19-24, 25-30 and
    # 31-39 have no checked seam, so nothing confirms them (even the visible frames 34-39).
    assert out.keep[0].tolist() == [True] * 7 + [False] * 33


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


def test_click_tool_prefill_is_guidance_only(tmp_path):
    from wrap3d.groundtruth.click_tool import ClickTool
    from wrap3d.groundtruth.schema import Landmark, LandmarkSet

    clip = _clip()
    pre = LandmarkSet("test/clip", {}, "cotracker3_pseudo", "pseudo", "cotracker3@x", {},
                      list(range(clip.n_frames)),
                      [Landmark(7, 0, {t: (30.0, 30.0, "visible") for t in range(clip.n_frames)})])
    tool = ClickTool(clip, annotator="tester", prefill=pre, root=tmp_path)
    tool.on_key("right")
    tool.on_key("v")
    tool.on_click(31, 29)
    doc = json.loads(tool.on_key("s").read_text())
    assert doc["strength"] == "human" and doc["target"]["prefill_source"] == "cotracker3_pseudo"
    (lm,) = doc["landmarks"]
    assert lm["id"] == 7
    assert [i for i, e in enumerate(lm["track"]) if e is not None] == [5]   # only this session's entry


def test_click_tool_disconnects_default_keymap(tmp_path):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"'\w+' deprecated - use", category=DeprecationWarning)
        import matplotlib.pyplot as plt
    from wrap3d.groundtruth.click_tool import ClickTool

    tool = ClickTool(_clip(), annotator="tester", root=tmp_path)
    fig = tool.make_figure(plt)
    try:
        from matplotlib.backend_bases import key_press_handler

        funcs = [ref() for ref in fig.canvas.callbacks.callbacks["key_press_event"].values()]
        assert key_press_handler not in funcs   # matplotlib's s/o/p/v/arrow keymap is gone
        assert any(getattr(f, "__name__", "") == "<lambda>" for f in funcs)   # ours is wired
    finally:
        plt.close(fig)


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


def _still_labels(n=12):
    from wrap3d.groundtruth.cotracker import pseudo_label

    return pseudo_label(_StillModel(), _clip(n), "m", n=6, error={"median_px": 1.0, "p95_px": 3.0},
                        window=None)


def test_exclude_spans_unlabels_disowned_frames(tmp_path):
    # Final review item 3: frames the review disowns are not scored (no entry = unlabelled),
    # and the exclusion is recorded in the JSON with the hash of the tracks it was applied to.
    from wrap3d.groundtruth.cotracker import exclude_spans, tracks_sha256
    from wrap3d.groundtruth.schema import load_landmarks, save_landmarks

    ls = _still_labels()
    raw = tracks_sha256(ls)
    ids = [lm.id for lm in ls.landmarks]
    spans = [{"frames": [3, 5], "ids": None, "reason": "mid-clip unlabelled"},
             {"frames": [8, 9], "ids": [ids[0]], "reason": "weak track"}]
    out = exclude_spans(ls, spans)
    for lm in out.landmarks:
        assert not any(t in lm.track for t in (3, 4, 5))
        assert all(t in lm.track for t in (0, 1, 2, 6, 7, 10, 11))
        assert (8 in lm.track) == (lm.id != ids[0]) and (9 in lm.track) == (lm.id != ids[0])
    assert all(len(lm.track) == 12 for lm in ls.landmarks)      # input untouched
    ex = out.exclusions
    assert ex["source_tracks_sha256"] == raw and ex["tracks_sha256"] == tracks_sha256(out)
    assert ex["spans"][0]["frames"] == [3, 5] and ex["spans"][0]["n_removed"] == 3 * len(ids)
    assert ex["spans"][1]["n_removed"] == 2
    assert "EXCLUDED" in out.notes
    back = load_landmarks(save_landmarks(out, root=tmp_path))
    assert back.exclusions == ex
    assert tracks_sha256(back) == ex["tracks_sha256"]
    # Re-applying the same spans is a no-op; different spans are refused.
    assert exclude_spans(out, spans) is out
    with pytest.raises(ValueError, match="already"):
        exclude_spans(out, spans[:1])


def _build_landmarks_script():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "build_landmarks.py"
    spec = importlib.util.spec_from_file_location("build_landmarks_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_cotracker_review_is_idempotent_and_applies_exclusions(tmp_path, monkeypatch):
    # Final review items 3 and 4: --review appends the notes once and applies the exclusions
    # once; a second run neither duplicates the notes nor refuses the (now excluded) tracks.
    from wrap3d.groundtruth.cotracker import tracks_sha256
    from wrap3d.groundtruth.schema import load_landmarks, save_landmarks

    bl = _build_landmarks_script()
    ls = _still_labels()
    path = save_landmarks(ls, root=tmp_path)
    raw = tracks_sha256(ls)
    monkeypatch.setattr(bl, "ANNOTATIONS_DIR", tmp_path)
    monkeypatch.setattr(bl, "COTRACKER_REVIEW", {ls.clip_id: (raw, "looked fine")})
    monkeypatch.setattr(bl, "COTRACKER_EXCLUDE", {ls.clip_id: [
        {"frames": [3, 5], "ids": None, "reason": "unlabelled"}]})
    bl.cotracker_review(ls.clip_id)
    bl.cotracker_review(ls.clip_id)
    out = load_landmarks(path)
    assert out.notes.count("REVIEW (tracks sha256") == 1
    assert out.notes.count("EXCLUDED") == 1
    assert out.exclusions["source_tracks_sha256"] == raw
    assert all(4 not in lm.track for lm in out.landmarks)


def test_cotracker_review_notes_appended_once(tmp_path, monkeypatch):
    # Final review item 4: the idempotency guard matched a string the review never wrote.
    from wrap3d.groundtruth.cotracker import tracks_sha256
    from wrap3d.groundtruth.schema import load_landmarks, save_landmarks

    bl = _build_landmarks_script()
    ls = _still_labels()
    path = save_landmarks(ls, root=tmp_path)
    monkeypatch.setattr(bl, "ANNOTATIONS_DIR", tmp_path)
    monkeypatch.setattr(bl, "COTRACKER_REVIEW", {ls.clip_id: (tracks_sha256(ls), "looked fine")})
    bl.cotracker_review(ls.clip_id)
    bl.cotracker_review(ls.clip_id)
    assert load_landmarks(path).notes.count("looked fine") == 1
