"""EVAL_MATRIX exp4-exp9 transcribes the clip guide's Experiments 4-9 table (Task A12)."""
import re
from pathlib import Path

import pytest

from wrap3d.data.clip import SCORING_ONLY_MASKS
from wrap3d.data.davis import davis_clip_id
from wrap3d.data.davis_targets import DAVIS_TARGETS
from wrap3d.data.kubric import KUBRIC_SCENES
from wrap3d.data.ycbv import YCBV_SELECTION
from wrap3d.runner import matrix
from wrap3d.runner.matrix import EVAL_MATRIX, ClipSpec, iter_clips
from wrap3d.segmentation import GARMENT_PROMPTS
from wrap3d.synthetic.catalog import CATALOG

CLIP_GUIDE = Path(__file__).resolve().parents[1] / "evaluation_clips.md"
EXPS = {f"Exp {n}": f"exp{n}" for n in range(4, 10)}
SKIP = "no recordings (decision-log row 10)"


def _table() -> list[dict]:
    section = CLIP_GUIDE.read_text().split("**Experiments 4–9**", 1)[1]
    lines = section.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("| Clip | Exp 4"))
    rows = []
    for ln in lines[start:]:
        if not ln.startswith("|"):
            break
        rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
    return [dict(zip(rows[0], r)) for r in rows[2:]]


def _sy(shapes, trajs, tag=""):
    return {f"synthetic/{s}_{t}{tag}_seed{k}" for s in shapes for t in trajs for k in (0, 1)}


def _expected(row: dict) -> tuple[set[str], set[str]]:
    clip, masks = row["Clip"], row["Masks"].lower()
    names = re.findall(r"`([^`]+)`", clip)
    if clip.startswith("Synthetic cylinder, asymmetric"):
        ids = _sy(("cylinder", "asymmetric"), ("turntable", "turn_return"))
    elif clip.startswith("Synthetic 300-frame turn-away"):
        ids = _sy(("asymmetric",), ("turn_away_return",), "_long")
    elif clip.startswith("Synthetic 300-frame occluder"):
        ids = _sy(("asymmetric",), ("occlude_return",), "_long")
    elif clip.startswith("Synthetic plane translate"):
        ids = _sy(("plane",), ("translate",))
    elif clip.startswith("Synthetic asymmetric × camera rotation"):
        ids = _sy(("asymmetric",), ("cam_rot_center",))
    elif clip.startswith("Synthetic bending sheet"):
        ids = {f"synthetic/sheet_{t}_seed{k}" for t in ("bend", "fold") for k in (0, 1)}
    elif clip.startswith("Kubric"):
        ids = {f"kubric/{s}" for s in KUBRIC_SCENES}
    elif clip.startswith("YCB-Video"):
        ids = {f"ycbv/{p['scene']:06d}_{p['obj']:06d}@{p['frame_range'][0]}-{p['frame_range'][1]}"
               for p in YCBV_SELECTION}
    elif clip.startswith("TMT"):
        ids = {f"tmt/{n}" for n in names if n.startswith("dl_")}
    elif clip.startswith("DAVIS"):
        ids = {davis_clip_id(n, i) for n in names for i, _ in DAVIS_TARGETS[n]}
    elif clip.startswith("Rec."):
        ids = {f"recording/{n}" for n in names}
    else:
        raise AssertionError(f"clip guide row not known to this test: {clip!r}")
    src = set()
    if "garment" in masks:
        src.add("garment_cached")
    else:
        if "true" in masks or "dataset visible" in masks or "davis ground truth" in masks:
            src.add("gt")
        if "edgetam" in masks:
            src.add("edgetam_cached")
    assert src, row["Masks"]
    return ids, src


def _expected_landmarks(row: dict) -> set[str] | None:
    """Landmark sources the Ground truth column asks for (None for Rec. rows)."""
    clip, gt = row["Clip"], row["Ground truth"].lower()
    if clip.startswith("Rec."):
        return None
    out = set()
    if "tap-vid" in gt:
        out.add("tapvid")
    if "corners" in gt:
        out.add("tmt_corners")
    if "cotracker3" in gt:
        out.add("cotracker3_pseudo")
    if "exact" in gt:
        out.add("ycbv_render" if "mesh" in gt else "kubric" if clip.startswith("Kubric") else "synthetic")
    assert out, row["Ground truth"]
    return out


def test_matrix_ext_matches_clip_guide():
    rows = _table()
    assert len(rows) == 17
    for col, exp in EXPS.items():
        by_id: dict[str, list[ClipSpec]] = {}
        for s in EVAL_MATRIX[exp]:
            by_id.setdefault(s.clip_id, []).append(s)
        want: set[str] = set()
        for row in rows:
            if row[col] != "✓":
                continue
            ids, src = _expected(row)
            want |= ids
            for cid in ids:
                assert cid in by_id, f"{cid} (row {row['Clip']!r}) missing from {exp}"
                for s in by_id[cid]:
                    assert set(s.mask_sources) == src, (exp, cid, s.mask_sources, src)
                    assert not set(s.mask_sources) & SCORING_ONLY_MASKS
                    if cid.startswith("recording/"):
                        assert s.loader == "recording" and s.skip_reason == SKIP
                    else:
                        assert s.skip_reason is None
        assert set(by_id) == want, (exp, set(by_id) ^ want)
        for row in rows:
            lm = _expected_landmarks(row)
            if row[col] != "✓" or lm is None:
                continue
            for cid in _expected(row)[0]:
                assert {s.landmark_source for s in by_id[cid]} == lm, (exp, cid)


def test_synthetic_and_ycbv_entries_exist_and_roles():
    for exp in EXPS.values():
        for s in EVAL_MATRIX[exp]:
            if s.loader == "synthetic":
                assert s.args["name"] in CATALOG, s.args
                assert s.dev == s.args["name"].endswith("_seed0")
            if s.loader == "ycbv":
                assert s.dev is False
            if s.clip_id == "davis/car-shadow":
                assert s.dev
            if s.loader == "davis":
                assert s.dev == (s.args["name"] == "car-shadow")


def test_scoring_masks_never_input_sources():
    occ = [s for s in EVAL_MATRIX["exp5"] + EVAL_MATRIX["exp8"] if s.loader == "synthetic" and "occlude_return" in s.clip_id]
    assert occ and all(s.mask_sources == ["gt"] for s in occ)
    assert all("silhouette_gt" in s.scoring_masks and "occluder_gt" in s.scoring_masks for s in occ)
    for exp in EXPS.values():
        for s in EVAL_MATRIX[exp]:
            assert not set(s.mask_sources) & SCORING_ONLY_MASKS


def test_available_mask_sources_hides_scoring_only():
    import numpy as np
    from types import SimpleNamespace
    clip = SimpleNamespace(masks={"gt": [np.zeros(1)], "silhouette_gt": [np.zeros(1)]})
    spec = ClipSpec("synthetic", {}, ["gt", "silhouette_gt"], "synthetic", False)
    assert matrix.available_mask_sources(clip, spec) == ["gt"]


def test_garment_rows_use_garment_prompts_and_cached_source():
    rows = EVAL_MATRIX["exp7"]
    garment = [s for s in rows if s.loader == "davis"]
    assert {s.args["name"] for s in garment} == {"dance-twirl", "lab-coat"}
    assert all(s.mask_sources == ["garment_cached"] and s.landmark_source == "tapvid" for s in garment)
    assert "davis/lab-coat" in GARMENT_PROMPTS


def test_recording_rows_skip_without_loading(monkeypatch, capsys):
    def boom(**kw):
        raise AssertionError("recording rows must not load anything")
    monkeypatch.setitem(matrix.LOADERS, "recording", boom)
    for exp in ("exp4", "exp7"):
        recs = [s for s in EVAL_MATRIX[exp] if s.loader == "recording"]
        assert recs
        skipped: list = []
        assert list(iter_clips(exp, specs=recs, skipped=skipped)) == []
        assert [(s, r) for s, r in skipped] == [(s, SKIP) for s in recs]
    assert "skip recording/stationary_lighting" in capsys.readouterr().out
    assert {s.args["name"] for s in EVAL_MATRIX["exp5"] if s.loader == "recording"} == {
        "rigid_turn_return", "rigid_occlude_return"}


def test_missing_scoring_mask_reported(tiny_scene, monkeypatch):
    import dataclasses
    shared = tiny_scene("plane", "translate")
    clip = dataclasses.replace(shared, masks={"gt": shared.masks["gt"]}, landmarks=dict(shared.landmarks))
    monkeypatch.setitem(matrix.LOADERS, "fake", lambda **kw: clip)
    spec = ClipSpec("fake", {}, ["gt"], "synthetic", False, scoring_masks=("silhouette_gt",))
    monkeypatch.setitem(EVAL_MATRIX, "test_exp", [spec])
    skipped: list = []
    assert len(list(iter_clips("test_exp", skipped=skipped))) == 1
    assert "silhouette_gt" in skipped[0][1]
