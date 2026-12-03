"""EVAL_MATRIX transcribes the clip guide's First evaluation batch table (Task 24)."""
import re
from pathlib import Path

from wrap3d.data.davis import davis_clip_id
from wrap3d.data.davis_targets import DAVIS_TARGETS
from wrap3d.data.kubric import KUBRIC_SCENES
from wrap3d.data.pot280 import POT_VARIANTS
from wrap3d.data.ycbv import YCBV_SELECTION
from wrap3d.runner import matrix
from wrap3d.runner.matrix import EVAL_MATRIX, ClipSpec, iter_clips

CLIP_GUIDE = Path(__file__).resolve().parents[1] / "evaluation_clips.md"


def _batch_table() -> list[dict]:
    """Rows of the first table under '## First evaluation batch', as {header: cell}."""
    text = CLIP_GUIDE.read_text()
    section = text.split("## First evaluation batch", 1)[1]
    lines = section.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("| Clip | Exp 1"))
    table = []
    for ln in lines[start:]:
        if not ln.startswith("|"):
            break
        table.append([c.strip() for c in ln.strip().strip("|").split("|")])
    header, rows = table[0], table[2:]
    return [dict(zip(header, r)) for r in rows]


def _synthetic(shapes, trajs, tag=""):
    return {f"synthetic/{s}_{t}{tag}_seed{seed}" for s in shapes for t in trajs for seed in (0, 1)}


def _expected_for_row(row: dict) -> tuple[set[str], set[str]]:
    """(clip ids, mask sources) the row asks for. Fails on a row this test does not know."""
    clip, masks_cell = row["Clip"], row["Masks"].lower()
    names = re.findall(r"`([^`]+)`", clip)
    if clip.startswith("Synthetic plane, cylinder, asymmetric"):
        ids = _synthetic(("plane", "cylinder", "asymmetric"), ("translate", "turntable", "turn_return"))
        ids |= _synthetic(("plane",), ("tilt",))
    elif clip.startswith("Synthetic moving light"):
        ids = _synthetic(("cylinder", "asymmetric"), ("lighting",))
        ids |= {"synthetic/cylinder_turntable_lowtex_seed0", "synthetic/cylinder_turntable_lowtex_seed1",
                "synthetic/plane_translate_lowtex_seed0", "synthetic/plane_translate_lowtex_seed1"}
    elif clip.startswith("Kubric"):
        ids = {f"kubric/{s}" for s in KUBRIC_SCENES}
    elif clip.startswith("YCB-Video"):
        ids = {f"ycbv/{p['scene']:06d}_{p['obj']:06d}@{p['frame_range'][0]}-{p['frame_range'][1]}"
               for p in YCBV_SELECTION}
    elif clip.startswith("POT-280"):
        ids = {f"pot/{v}" for v in POT_VARIANTS}
    elif clip.startswith("TMT"):
        ids = {f"tmt/{n}" for n in names}
    elif clip.startswith("DAVIS"):
        ids = {davis_clip_id(n, i) for n in names for i, _ in DAVIS_TARGETS[n]}
    else:
        raise AssertionError(f"clip guide row not known to this test: {clip!r}")

    sources = set()
    if "true" in masks_cell or "dataset visible" in masks_cell or "davis ground truth" in masks_cell:
        sources.add("gt")
    if "edgetam" in masks_cell:
        sources.add("edgetam_cached")
    if "quadrilateral" in masks_cell:
        sources.add("quad_from_corners")
    assert sources, f"no mask source parsed from {row['Masks']!r}"
    return ids, sources


def test_matrix_matches_clip_guide():
    rows = [r for r in _batch_table() if r["Exp 1"] == "✓"]
    assert len(rows) >= 9
    specs = EVAL_MATRIX["exp1"]
    by_id: dict[str, list[ClipSpec]] = {}
    for s in specs:
        by_id.setdefault(s.clip_id, []).append(s)
    expected_ids = set()
    for row in rows:
        ids, sources = _expected_for_row(row)
        expected_ids |= ids
        for cid in ids:
            assert cid in by_id, f"{cid} (row {row['Clip']!r}) missing from EVAL_MATRIX['exp1']"
            for s in by_id[cid]:
                assert set(s.mask_sources) == sources, (cid, s.mask_sources, sources)
    # nothing in the matrix that the table does not ask for
    assert set(by_id) == expected_ids


def test_matrix_dev_split_and_landmarks():
    """Development set (clip guide): seed-0 synthetic, DAVIS car-shadow, TMT dl_bookI_s1."""
    for s in EVAL_MATRIX["exp1"]:
        dev = s.clip_id.endswith("_seed0") or s.clip_id in ("davis/car-shadow", "tmt/dl_bookI_s1")
        assert s.dev == dev, s.clip_id
    lm = {(s.clip_id, s.landmark_source) for s in EVAL_MATRIX["exp1"]}
    # the mug is scored on its 4 corners and on CoTracker3 pseudo-labels (two specs)
    assert ("tmt/dl_mugIII_s1", "tmt_corners") in lm
    assert ("tmt/dl_mugIII_s1", "cotracker3_pseudo") in lm
    assert ("synthetic/plane_tilt_seed1", "synthetic") in lm
    assert ("davis/car-roundabout", "tapvid") in lm
    assert ("pot/V06_2", "pot_corners") in lm


def test_iter_clips_skips_missing_data_with_reason(tmp_path, monkeypatch, capsys):
    gone = ClipSpec("kubric", {"scene": "movi_e_does_not_exist"}, ["gt"], "kubric", False)
    monkeypatch.setattr(matrix, "KUBRIC_ROOT", tmp_path)
    monkeypatch.setitem(EVAL_MATRIX, "test_exp", [gone])
    skipped: list = []
    assert list(iter_clips("test_exp", skipped=skipped)) == []
    assert len(skipped) == 1 and skipped[0][0] is gone and "scene.json" in skipped[0][1]
    assert "skip kubric/movi_e_does_not_exist" in capsys.readouterr().out


def test_iter_clips_attaches_cached_masks_and_extra_landmarks(tiny_scene, monkeypatch, tmp_path):
    import dataclasses

    import numpy as np

    from wrap3d.data.masks import save_masks
    from wrap3d.groundtruth.schema import save_landmarks

    shared = tiny_scene("plane", "translate")    # session-scoped: attach to a copy
    clip = dataclasses.replace(shared, masks=dict(shared.masks), landmarks=dict(shared.landmarks))
    monkeypatch.setitem(matrix.LOADERS, "fake", lambda **kw: clip)
    save_masks(clip.id, "edgetam_cached", [np.asarray(m, bool) for m in clip.masks["gt"]],
               root=tmp_path / "masks")
    save_landmarks(dataclasses.replace(clip.landmarks["synthetic"], source="cotracker3_pseudo"),
                   root=tmp_path / "ann")
    monkeypatch.setattr(matrix, "MASK_CACHE", tmp_path / "masks")
    monkeypatch.setattr(matrix, "ANNOTATIONS_DIR", tmp_path / "ann")
    spec = ClipSpec("fake", {}, ["gt", "edgetam_cached", "missing_src"], "cotracker3_pseudo", False)
    monkeypatch.setitem(EVAL_MATRIX, "test_exp", [spec])
    skipped: list = []
    [(got, s)] = list(iter_clips("test_exp", skipped=skipped))
    assert s is spec and "edgetam_cached" in got.masks and "cotracker3_pseudo" in got.landmarks
    # an absent mask source is reported, the rest of the clip still runs
    assert [r for _, r in skipped] and "missing_src" in skipped[0][1]
    assert matrix.available_mask_sources(got, spec) == ["gt", "edgetam_cached"]
