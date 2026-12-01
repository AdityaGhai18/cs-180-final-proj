import json

from wrap3d.runner.report import collect_runs, markdown_table


def _write(root, exp, clip, method, run_id, run, metrics=None, replay=None):
    d = root / exp / clip.replace("/", "__") / method / run_id
    d.mkdir(parents=True)
    if run is not None:
        (d / "run.json").write_text(json.dumps(run))
    if metrics is not None:
        (d / "metrics.json").write_text(json.dumps(metrics))
    if replay is not None:
        (d / "replay.json").write_text(json.dumps(replay))
    return d


def _run(clip, method, label="", strength=0.5, controls=(), status="complete"):
    return {"clip_id": clip, "method": method, "status": status, "landmark_strength": strength,
            "controls_used": list(controls), "config": {"label": label}}


def test_markdown_table_marks_controls_and_strength(tmp_path):
    _write(tmp_path, "exp1", "davis/bear", "homography", "20260101-000000-aaaaaa",
           _run("davis/bear", "homography", strength=0.25),
           {"slip": {"median": 0.123456, "p95": 0.4, "missing_frac": 0.0, "n_obs": 10},
            "coverage": {"mean": 0.9, "frac_below_0_5": None}})
    _write(tmp_path, "exp1", "davis/bear", "pnp", "20260101-000000-bbbbbb",
           _run("davis/bear", "pnp", strength=1.0, controls=["depth"]),
           {"slip": {"median": 0.05, "p95": 0.1, "missing_frac": 0.1, "n_obs": 9},
            "coverage": {"mean": 0.8, "frac_below_0_5": 0.1}})
    rows = collect_runs("exp1", tmp_path)
    by = {r["method"]: r for r in rows}
    assert by["pnp"]["controls"] == "control" and by["homography"]["controls"] == ""
    assert by["homography"]["slip.median"] == 0.123456

    # strength and controls shown even when not requested
    md = markdown_table(rows, ["clip", "method", "slip.median", "coverage.frac_below_0_5"])
    lines = md.splitlines()
    assert "landmark_strength" in lines[0] and "controls" in lines[0]
    hom = next(l for l in lines if "homography" in l)
    pnp = next(l for l in lines if "pnp" in l)
    assert "0.25" in hom and "control" not in hom and "0.1235" in hom
    assert "1" in pnp and "control" in pnp
    assert "None" not in md and "nan" not in md  # null cell is empty


def test_collect_latest_complete_and_replay_merge(tmp_path):
    c, m = "synthetic/a", "pnp"
    _write(tmp_path, "exp1", c, m, "20260101-000000-aaaaaa", _run(c, m), {"slip": {"median": 1.0}})
    _write(tmp_path, "exp1", c, m, "20260102-000000-bbbbbb", _run(c, m), {"slip": {"median": 2.0}})
    _write(tmp_path, "exp1", c, m, "20260103-000000-cccccc", _run(c, m, status="running"),
           {"slip": {"median": 3.0}})
    _write(tmp_path, "exp1", c, m, "20260104-000000-dddddd", _run(c, m, label="ablation"),
           {"slip": {"median": 4.0}})
    _write(tmp_path, "exp1", c, m, "20260105-000000-eeeeee", None, None,
           {"label": "wrapping only", "config": {"label": ""}, "fps": 30.0, "device": "cpu"})
    rows = collect_runs("exp1", tmp_path)
    assert len(rows) == 2
    base = next(r for r in rows if r["label"] == "")
    assert base["slip.median"] == 2.0 and base["replay.fps"] == 30.0
    assert next(r for r in rows if r["label"] == "ablation").get("replay.fps") is None
    assert collect_runs("exp9", tmp_path) == []


def test_expected_but_unrun_shows_empty_row(tmp_path):
    _write(tmp_path, "exp1", "a", "pnp", "20260101-000000-aaaaaa", _run("a", "pnp"),
           {"slip": {"median": 1.0}})
    exp = [("a", "pnp", ""), ("a", "homography", ""), ("b", "pnp", "")]
    rows = collect_runs("exp1", tmp_path, expected=exp)
    assert len(rows) == 3
    stub = next(r for r in rows if r["clip"] == "b")
    assert stub["run_dir"] == "" and stub["controls"] == "" and "slip.median" not in stub
    md = markdown_table(rows, ["clip", "method", "slip.median"])
    line = next(l for l in md.splitlines() if l.startswith("| b | pnp"))
    assert line == "| b | pnp |  |  |  |"
    assert collect_runs("exp9", tmp_path, expected=[("a", "pnp", "")])[0]["run_dir"] == ""


def test_quad_from_corners_runs_are_controls(tmp_path):
    # Final review item 2: the corner quadrilateral mask is a labelled control (plan §100),
    # including runs logged before run_exp1 set mask_control.
    c = "pot/V06_2"
    quad = dict(_run(c, "homography", label="quad_from_corners / pot_corners"),
                mask_source="quad_from_corners", control=False)
    _write(tmp_path, "exp1", c, "homography", "20260101-000000-aaaaaa", quad, {"slip": {"median": 1.0}})
    gt = dict(_run(c, "homography", label="gt / pot_corners"), mask_source="gt", control=False)
    _write(tmp_path, "exp1", c, "homography", "20260101-000000-bbbbbb", gt, {"slip": {"median": 1.0}})
    _write(tmp_path, "exp1", c, "bbox", "20260101-000000-cccccc", None, None,
           {"config": {"label": "quad_from_corners / pot_corners"}, "mask_source": "quad_from_corners",
            "control": False, "fps": 30.0})
    by = {(r["method"], r["label"]): r for r in collect_runs("exp1", tmp_path)}
    assert by[("homography", "quad_from_corners / pot_corners")]["controls"] == "control"
    assert by[("homography", "gt / pot_corners")]["controls"] == ""
    assert by[("bbox", "quad_from_corners / pot_corners")]["controls"] == "control"
