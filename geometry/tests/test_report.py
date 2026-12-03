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


# --- scripts/report.py --exp exp8 (task F3) ----------------------------------------------

def _report_script():
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("report_under_test", scripts / "report.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _exp8_runner():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_exp8.py"
    spec = importlib.util.spec_from_file_location("run_exp8_for_report_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _exp8_spec(runner, clip_id):
    return next(s for s in runner.EVAL_MATRIX["exp8"] if s.clip_id == clip_id)


def _summary(sam3=1, edgetam_sync=0, edgetam_job=0, reinits=None, discarded=0):
    return {"calls": {"sam3": {"sync": sam3, "job": 0},
                      "edgetam": {"sync": edgetam_sync, "job": edgetam_job}},
            "jobs": {"submitted": edgetam_job, "completed": edgetam_job - discarded,
                     "discarded": discarded, "skipped_pending": 1, "skipped_worker_busy": 0,
                     "pending_at_end": 0},
            "late_masks": {"integrated": edgetam_job - discarded, "stale_generation": 1,
                           "superseded": 0, "too_old": 0, "errors": 0},
            "reinits": reinits or {}, "reinit_failures": 0, "reinit_skipped_min_gap": 0}


def _exp8_write(root, runner, clip_id, mode, *, fps, jf, run_id, smoke=False,
                summary=None, metrics_extra=None, nominal=None):
    spec = _exp8_spec(runner, clip_id)
    label = runner._label(spec, mode, runner._intrinsics(spec), smoke=smoke)
    base = root / "exp8" / clip_id.replace("/", "__") / mode.method_name
    summary = summary or _summary()
    rt = base / f"{run_id}-rt"
    rt.mkdir(parents=True)
    (rt / "realtime.json").write_text(json.dumps({
        "clip_id": clip_id, "method": mode.method_name, "repeats": 1 if smoke else 3,
        "worker_kind": "thread", "fps_clock": 30.0, "fps": fps, "latency_p50_ms": 100.0,
        "latency_p95_ms": 300.0, "startup_ms": 2500.0, "budget_ms_per_100": 900.0,
        "n_frames_processed": 9, "config": {"label": label},
        "memory": {"peak_rss_mb": 5000.0, "peak_mps_driver_mb": 7000.0},
        "nominal_ms": nominal or {},
        "mask_policy": {"name": mode.name, "models": {"edgetam": {"device": "mps"}},
                        "per_repeat": [summary] * (1 if smoke else 3)}}))
    q = base / f"{run_id}-q"
    q.mkdir(parents=True)
    (q / "run.json").write_text(json.dumps({
        "clip_id": clip_id, "method": mode.method_name, "status": "complete",
        "config": {"label": label, "nominal_ms": nominal or {}},
        "mask_policy": {"name": mode.name, "summary": summary}}))
    (q / "metrics.json").write_text(json.dumps({
        "jandf": {"J": jf, "F": jf, "JF": jf, "n_frames": 40}, "lost_frac": 0.0,
        "coverage": {"mean": 0.9}, **(metrics_extra or {})}))
    return {"clip": clip_id, "split": "dev" if spec.dev else "eval", "mode": mode.name,
            "method": mode.method_name, "label": label, "timing_status": "complete",
            "quality_status": "complete", "timing_run_dir": str(rt), "timing_run_id": rt.name,
            "quality_run_dir": str(q), "quality_run_id": q.name,
            "nominal_kind": "measured" if nominal else runner.NO_JOBS_NOMINAL,
            "nominal_ms": nominal or {}}


def _exp8_manifest(root, runner, rows, *, started, split="dev", smoke=False, mode="all",
                   clips_filter=()):
    doc = {"mode": mode, "experiment": "exp8", "protocol": runner.PROTOCOL, "split": split,
           "smoke": smoke, "started": started, "clips_filter": list(clips_filter),
           "runs": rows, "errors": [], "n_errors": 0, "skipped": [],
           "recording_skips": [], "n_complete_timing": len(rows),
           "n_complete_quality": len(rows),
           "models": {"device": "mps", "precision": {"sam3": "float16", "edgetam": "float32"},
                      "sam3_in_live_loop": True}}
    (root / "exp8").mkdir(parents=True, exist_ok=True)
    (root / "exp8" / f"manifest_{started}.json").write_text(json.dumps(doc))


def _layer1(tmp_path, video="car-shadow", obj=1):
    d = tmp_path / "layer1" / f"{video}_obj{obj}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({
        "video": video, "object": obj, "prompt": "a white car", "device": "mps",
        "results": {"B": {"J&F": 0.9846, "fps": 4.99, "latency_p50_ms": 169.0,
                          "latency_p95_ms": 408.3, "startup_ms": 2453.0,
                          "frames_shown": 8}}}))
    return tmp_path / "layer1"


def _car_shadow_dev(root, runner, *, started="20261203-120000", fps=5.5, jf=0.97):
    seg = runner.MODES[0]
    plus5 = runner.MODES[2]
    rows = [
        _exp8_write(root, runner, "davis/car-shadow", seg, fps=fps, jf=jf,
                    run_id=f"{started}-a", summary=_summary(edgetam_sync=40)),
        _exp8_write(root, runner, "davis/car-shadow", plus5, fps=20.0, jf=0.8,
                    run_id=f"{started}-b", nominal={"segmentation": 150.0},
                    summary=_summary(edgetam_job=7, discarded=1,
                                     reinits={"edgetam_last_good": 2})),
    ]
    _exp8_manifest(root, runner, rows, started=started)
    return rows


def test_exp8_report_tables_from_the_latest_complete_manifest(tmp_path):
    report, runner = _report_script(), _exp8_runner()
    root = tmp_path / "runs"
    _car_shadow_dev(root, runner)
    doc, n_rows = report.exp8_report(root, layer1_dir=_layer1(tmp_path))
    assert n_rows > 0
    assert "# Experiment 8 tables" in doc and runner.PROTOCOL in doc
    assert "manifest_20261203-120000.json" in doc
    dev = doc.split("## Development split")[1]
    seg_line = next(l for l in dev.splitlines() if "| davis/car-shadow | seg_every_frame" in l)
    assert "| 5.5 |" in seg_line and "| 0.97 |" in seg_line
    plus_line = next(l for l in dev.splitlines()
                     if "| davis/car-shadow | silhouette_plus_5" in l)
    assert "measured" in plus_line and "| 150 |" in plus_line
    calls = doc.split("## Segmentation calls")[1]
    plus_calls = next(l for l in calls.splitlines() if "| silhouette_plus_5 |" in l)
    assert "edgetam_last_good:2" in plus_calls
    layer1 = doc.split("## Layer-1 mode B sanity check")[1]
    line = next(l for l in layer1.splitlines() if l.startswith("| davis/car-shadow"))
    assert "0.9846" in line and "4.99" in line and "0.97" in line and "5.5" in line


def test_exp8_report_excludes_smoke_runs_and_manifests(tmp_path):
    report, runner = _report_script(), _exp8_runner()
    root = tmp_path / "runs"
    _car_shadow_dev(root, runner)
    smoke_row = _exp8_write(root, runner, "davis/car-shadow", runner.MODES[0], fps=99.0,
                            jf=0.11, run_id="20261203-130000-s", smoke=True)
    _exp8_manifest(root, runner, [smoke_row], started="20261203-130000", smoke=True)
    doc, _ = report.exp8_report(root, layer1_dir=_layer1(tmp_path))
    dev = doc.split("## Development split")[1].split("## Segmentation calls")[0]
    seg_line = next(l for l in dev.splitlines() if "| davis/car-shadow | seg_every_frame" in l)
    assert "| 5.5 |" in seg_line and "| 0.97 |" in seg_line
    assert "| 99 |" not in doc and "| 0.11 |" not in doc


def test_exp8_report_falls_back_to_latest_runs_without_a_complete_manifest(tmp_path):
    report, runner = _report_script(), _exp8_runner()
    root = tmp_path / "runs"
    rows = _car_shadow_dev(root, runner)
    for path in (root / "exp8").glob("manifest_*.json"):
        path.unlink()
    _exp8_manifest(root, runner, rows[:1], started="20261203-140000",
                   clips_filter=["car-shadow"])           # filtered: not selectable
    doc, _ = report.exp8_report(root, layer1_dir=_layer1(tmp_path))
    assert "No complete" in doc
    dev = doc.split("## Development split")[1]
    seg_line = next(l for l in dev.splitlines() if "| davis/car-shadow | seg_every_frame" in l)
    assert "| 5.5 |" in seg_line


def test_exp8_report_notes_when_layer1_clips_do_not_overlap(tmp_path):
    report, runner = _report_script(), _exp8_runner()
    root = tmp_path / "runs"
    _car_shadow_dev(root, runner)
    doc, _ = report.exp8_report(root, layer1_dir=_layer1(tmp_path, video="dog", obj=1))
    assert "none of layer 1's published clips overlap" in doc


def _edit_json(path, **updates):
    from pathlib import Path

    doc = json.loads(Path(path).read_text())
    doc.update(updates)
    Path(path).write_text(json.dumps(doc))


def test_exp8_fallback_nominal_kind_reads_the_stamp_or_says_inferred(tmp_path):
    from pathlib import Path

    report, runner = _report_script(), _exp8_runner()
    root = tmp_path / "runs"
    rows = _car_shadow_dev(root, runner)
    layer1 = _layer1(tmp_path)
    for path in (root / "exp8").glob("manifest_*.json"):
        path.unlink()                                     # force the fallback path
    doc, _ = report.exp8_report(root, layer1_dir=layer1)
    dev = doc.split("## Development split")[1].split("## Segmentation calls")[0]
    plus_line = next(l for l in dev.splitlines() if "| davis/car-shadow | silhouette_plus_5" in l)
    assert "inferred" in plus_line and "measured" not in plus_line
    _edit_json(Path(rows[1]["quality_run_dir"]) / "run.json",
               exp8_nominal={"nominal_kind": "derived: median of siblings",
                             "source_run_ids": ["x"]})
    doc, _ = report.exp8_report(root, layer1_dir=layer1)
    dev = doc.split("## Development split")[1].split("## Segmentation calls")[0]
    plus_line = next(l for l in dev.splitlines() if "| davis/car-shadow | silhouette_plus_5" in l)
    assert "derived: median of siblings" in plus_line


def test_exp8_frames_processed_is_the_median_over_repeats(tmp_path):
    from pathlib import Path

    report, runner = _report_script(), _exp8_runner()
    root = tmp_path / "runs"
    rows = _car_shadow_dev(root, runner)
    layer1 = _layer1(tmp_path)
    _edit_json(Path(rows[0]["timing_run_dir"]) / "realtime.json", n_frames_processed=3,
               per_repeat=[{"n_frames_processed": 3}, {"n_frames_processed": 17},
                           {"n_frames_processed": 21}])
    doc, _ = report.exp8_report(root, layer1_dir=layer1)
    section = doc.split("## Layer-1 mode B sanity check")[1]
    line = next(l for l in section.splitlines() if l.startswith("| davis/car-shadow"))
    assert "| 2500 | 8 | 17 |" in line        # layer-1 frames shown 8, ours median 17


def test_exp8_call_and_occlusion_tables_carry_the_split(tmp_path):
    report, runner = _report_script(), _exp8_runner()
    root = tmp_path / "runs"
    _car_shadow_dev(root, runner)
    layer1 = _layer1(tmp_path)
    clip = "synthetic/asymmetric_occlude_return_long_seed1"      # an evaluation clip
    occ = _exp8_write(root, runner, clip, runner.MODES[1], fps=30.0, jf=0.7,
                      run_id="20261203-120001-o",
                      metrics_extra={"occlusion_error": {"max_run": 4, "total_frames": 6,
                                                         "n_occluded_frames": 10}})
    _exp8_manifest(root, runner, [occ], started="20261203-120001", split="eval")
    doc, _ = report.exp8_report(root, layer1_dir=layer1)
    calls = doc.split("## Segmentation calls")[1].split("## Occlusion")[0]
    assert any("| davis/car-shadow | dev | silhouette_plus_5 |" in l for l in calls.splitlines())
    assert any(f"| {clip} | eval | silhouette_only |" in l for l in calls.splitlines())
    occlusion = doc.split("## Occlusion")[1].split("## Layer-1")[0]
    assert any(f"| {clip} | eval | silhouette_only | 4 |" in l for l in occlusion.splitlines())


def test_exp8_missing_pinned_run_dirs_are_a_visible_warning(tmp_path):
    import shutil
    from pathlib import Path

    report, runner = _report_script(), _exp8_runner()
    root = tmp_path / "runs"
    rows = _car_shadow_dev(root, runner)
    layer1 = _layer1(tmp_path)
    doc, _ = report.exp8_report(root, layer1_dir=layer1)
    assert "None: every pinned run directory was readable." in doc
    shutil.rmtree(Path(rows[0]["quality_run_dir"]))
    (Path(rows[1]["timing_run_dir"]) / "realtime.json").unlink()
    doc, _ = report.exp8_report(root, layer1_dir=layer1)
    warnings = doc.split("## Warnings")[1].split("## Evaluation split")[0]
    assert "2 pinned run(s) missing or unreadable" in warnings
    assert "seg_every_frame" in warnings and rows[0]["quality_run_dir"] in warnings
    assert "silhouette_plus_5" in warnings and rows[1]["timing_run_dir"] in warnings


def test_exp8_reused_manifest_note_names_models_without_nulls(tmp_path):
    report, runner = _report_script(), _exp8_runner()
    root = tmp_path / "runs"
    _car_shadow_dev(root, runner)
    layer1 = _layer1(tmp_path)
    path = next((root / "exp8").glob("manifest_*.json"))
    _edit_json(path, git_commit="abc123", git_tracked_dirty=False, models={
        "loaded": False, "sam3_in_live_loop": True,
        "sources": {"sam3": {"id": "facebook/sam3", "revision": "r1", "cached": True},
                    "edgetam": {"id": "yonigozlan/EdgeTAM-hf", "revision": "r2",
                                "cached": True}},
        "note": "no model loaded in this invocation: every needed run was reused"})
    doc, _ = report.exp8_report(root, layer1_dir=layer1)
    note = doc.split("## Development split")[1].split("\n\n")[1]
    assert "no model was loaded" in note and "null" not in note and "None" not in note
    assert "`facebook/sam3@r1`" in note and "`yonigozlan/EdgeTAM-hf@r2`" in note
    assert "`abc123`" in note and "tracked files dirty: False" in note
