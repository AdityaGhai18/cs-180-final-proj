"""Experiment 10 run script, matrix row and report section (Task X6), on fake run directories."""
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from wrap3d.camera import transform
from wrap3d.data.davis import davis_clip_id
from wrap3d.data.davis_targets import DAVIS_TARGETS
from wrap3d.data.ycbv import YCBV_SELECTION
from wrap3d.exp2.harness import true_object_mesh, true_pose
from wrap3d.metrics import common_pixel_summary
from wrap3d.metrics.hidden_side import NPZ_NAME
from wrap3d.runner.matrix import EVAL_MATRIX, ClipSpec

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CLIP_A = "synthetic/asymmetric_turn_return_seed0"     # the tuning clip
CLIP_B = "synthetic/asymmetric_turn_return_seed1"
CLIP_C = "synthetic/asymmetric_turn_away_return_long_seed0"
CAR = next(s.clip_id for s in EVAL_MATRIX["exp10"] if s.loader == "davis")
_IDS = itertools.count()
FIXED, NUDGE, ORACLE = "img3d_sam3d_fixed", "img3d_sam3d_nudge", "oracle_pnp_tri_gt_mesh"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def exp10():
    return _load("run_exp10")


@pytest.fixture(scope="module")
def report(exp10):
    return _load("report")


# --- fake run directories ----------------------------------------------------------------------

CLS = np.zeros((4, 6, 8), np.uint8)
CLS[:, 1:5, 1:7] = 1
CLS[:, 3:5, 4:7] = 2          # hidden0 pixels, inside the mask region


def _err(seed: int, nan_frac: float, all_nan: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    err = rng.uniform(0.01, 1.0, CLS.shape).astype(np.float16)
    err[CLS == 0] = np.nan
    err[rng.random(CLS.shape) < nan_frac] = np.nan
    if all_nan:
        err[:] = np.nan
    return err


def _fake_run(root: Path, clip: str, cond: str, *, status: str = "ok",
              coverage: float = 0.8, slip: float = 0.1, err: np.ndarray | None = None,
              params: dict | None = None) -> Path:
    method = "pnp_tri" if cond == ORACLE else cond
    run_dir = (root / "exp10" / clip.replace("/", "__") / method
               / f"20261204-1200{next(_IDS):02d}-abc")
    run_dir.mkdir(parents=True)
    params = ({"status": status, **(params or {})} if cond.startswith("img3d") else None)
    (run_dir / "run.json").write_text(json.dumps({
        "status": "complete", "clip_id": clip, "method": method, "method_params": params,
        "config": {"label": f"label {cond}", "hidden_side": True}}))
    hidden = None
    if err is not None:
        np.savez_compressed(run_dir / NPZ_NAME, err=err, cls=CLS, stride=np.int64(4),
                            tile_true=np.float64(0.05))
        e = err.astype(float)
        hidden = {"similarity": None,
                  **{c: {"err_median": float(np.nanmedian(e[CLS == k])) if np.isfinite(
                      e[CLS == k]).any() else None, "err_p95": None, "coverage": coverage,
                      "n_px": int((CLS == k).sum()), "n_scored": 0}
                     for c, k in (("visible0", 1), ("hidden0", 2))}}
    (run_dir / "metrics.json").write_text(json.dumps({
        "coverage": {"mean": coverage}, "slip": {"median": slip, "p95": 2 * slip},
        "lost_frac": 1.0 if status != "ok" else 0.0, "jumps": {"count": 0},
        "hidden_side": hidden}))
    return run_dir


def _manifest(root: Path, rows: list[tuple], started="20261204-120000", mode="quality"):
    """Rows ``(clip, cond, status, run_dir[, mask[, label]])``: quality runs, or timing runs
    when ``mode == "timing"``."""
    runs = []
    for clip, cond, status, run_dir, *rest in rows:
        mask = rest[0] if rest else "gt"
        label = rest[1] if len(rest) > 1 else f"label {cond}"
        row = {"clip": clip, "mask": mask, "condition": cond, "method": None, "label": label,
               "is_oracle": cond == ORACLE, "status": status, "reason": None,
               "timing_status": "not run", "quality_status": "not run"}
        if mode == "timing":
            row.update(timing_status="complete", timing_run_dir=str(run_dir))
        else:
            row.update(quality_status="complete", quality_run_dir=str(run_dir),
                       nominal_kind="measured")
        runs.append(row)
    folder = root / "exp10"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"manifest_{mode}_{started}.json").write_text(json.dumps(
        {"experiment": "exp10", "mode": mode, "started": started, "runs": runs,
         "errors": [], "clips_filter": []}))


def _table(doc: str, heading: str, nth: int = 0) -> list[dict]:
    """The ``nth`` markdown table after ``heading`` (until the next ``## `` heading)."""
    body = doc.split(heading, 1)[1]
    body = body.split("\n## ", 1)[0]
    tables, current = [], []
    for line in body.splitlines():
        if line.startswith("|"):
            current.append(line)
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    lines = tables[nth]
    cols = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(cols, (c.strip() for c in line.strip("|").split("|"))))
            for line in lines[2:]]


def _row(rows: list[dict], **match) -> dict:
    found = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    assert len(found) == 1, (match, rows)
    return found[0]


# --- tests --------------------------------------------------------------------------------------

def test_exp10_matrix_rows(exp10):
    specs = EVAL_MATRIX["exp10"]
    synthetic = [f"synthetic/{name}_seed{seed}"
                 for name in ("asymmetric_turn_away_return_long", "asymmetric_turn_return")
                 for seed in (0, 1)]
    # Ruling R11: the YCB-Video set is YCBV_SELECTION (3 clips), not the plan's "5".
    assert len(YCBV_SELECTION) == 3
    ycbv = [ClipSpec("ycbv", {"scene": p["scene"], "obj": p["obj"],
                              "frame_range": p["frame_range"]}, ["gt"], "ycbv_render",
                     False).clip_id for p in YCBV_SELECTION]
    davis = [davis_clip_id("car-roundabout", i) for i, _ in DAVIS_TARGETS["car-roundabout"]]
    assert [s.clip_id for s in specs] == synthetic + ycbv + davis
    for spec in specs:
        assert spec.skip_reason is None
        if spec.loader == "davis":
            assert spec.mask_sources == ["gt", "edgetam_cached"]
            assert spec.landmark_source == "tapvid"
        else:
            assert spec.mask_sources == ["gt"]
            assert spec.landmark_source == {"synthetic": "synthetic",
                                            "ycbv": "ycbv_render"}[spec.loader]
    tuning = [s for s in specs if s.clip_id == exp10.TUNING_CLIP]
    assert exp10.TUNING_CLIP == CLIP_A and len(tuning) == 1 and tuning[0].dev
    assert exp10.TUNING_MASK in tuning[0].mask_sources


def test_conditions_and_labels(exp10):
    spec = next(s for s in EVAL_MATRIX["exp10"] if s.clip_id == CLIP_A)
    names = [c.name for c in exp10.CONDITIONS]
    assert names == [FIXED, NUDGE, "pnp_tri", "memory_keyframes_triggered", ORACLE]
    nudge = {"nudge_sigma_frac": 0.1, "nudge_cap_frac": 0.01}
    oracle = exp10.CONDITION_BY_NAME[ORACLE]
    assert "oracle" in oracle.label("gt", spec, "dataset")
    assert not any("oracle" in c.label("gt", spec, "dataset", nudge)
                   for c in exp10.CONDITIONS if not c.is_oracle)
    method = exp10.CONDITION_BY_NAME[NUDGE].method("gt", Path("/nowhere"), nudge)
    # Tuned values reach the method through its constructor, never module globals.
    assert (method.nudge_sigma_frac, method.nudge_cap_frac) == (0.1, 0.01)
    from wrap3d.methods import img3d
    assert (img3d.NUDGE_SIGMA_FRAC, img3d.NUDGE_CAP_FRAC) == (0.05, 0.02)
    cfg = exp10._config(spec, "gt", "x", "dataset", controls={"gt_mesh": object()})
    assert cfg.hidden_side and cfg.depth_source is None
    assert exp10._config(spec, "gt", "x", "dataset").hidden_side


def test_failed_rows_reported_and_excluded_from_medians(tmp_path, exp10, report):
    root = tmp_path / "runs"
    ok = _fake_run(root, CLIP_B, FIXED, coverage=0.8, slip=0.1)
    # A failed row's own numbers (here a deliberately absurd slip) must never reach a median.
    failed = _fake_run(root, CLIP_C, FIXED, status="failed (fit)", coverage=0.0, slip=99.0)
    # The tuning clip and car-roundabout's second mask source stay out of the headline medians.
    tuning = _fake_run(root, CLIP_A, FIXED, coverage=0.1, slip=5.0)
    car_gt = _fake_run(root, CAR, FIXED, coverage=0.6, slip=0.3)
    car_edge = _fake_run(root, CAR, FIXED, coverage=0.2, slip=7.0)
    _manifest(root, [(CLIP_B, FIXED, "ok", ok), (CLIP_C, FIXED, "failed (fit)", failed),
                     (CLIP_A, FIXED, "ok", tuning), (CAR, FIXED, "ok", car_gt, "gt"),
                     (CAR, FIXED, "ok", car_edge, "edgetam_cached")])
    doc, _ = report.exp10_report(root, tuning_path=tmp_path / "none.json",
                                 cache_root=tmp_path / "cache")

    status = _table(doc, "## Row status")
    assert _row(status, clip=CLIP_C, method=FIXED)["status"] == "failed (fit)"
    assert _row(status, clip=f"{CLIP_A} (tuning clip)", method=FIXED)["status"] == "ok"
    core = _table(doc, "## Coverage, slip")
    bad = _row(core, clip=CLIP_C, method=FIXED)
    assert bad["slip.median"] == "failed (fit)" and bad["coverage.mean"] == "0"
    assert _row(core, clip=CLIP_B, method=FIXED)["slip.median"] == "0.1"
    medians = _table(doc, "## Medians across clips")
    head = _row(medians, scope="gt mask, all clips but the tuning clip", method=FIXED)
    assert head["n_ok"] == "2" and head["n_failed"] == "1"
    assert head["slip.median"] == "0.2"              # median(0.1, 0.3): failed and tuning out
    assert head["coverage.mean"] == "0.6"            # median(0.8, 0.6, 0): failed counts 0
    edge = _row(medians, scope="edgetam_cached mask (clips run with it)", method=FIXED)
    assert edge["n_ok"] == "1" and edge["slip.median"] == "7"


def test_common_set_uses_non_failed_rows(tmp_path, exp10, report):
    root = tmp_path / "runs"
    fixed = _fake_run(root, CLIP_A, FIXED, err=_err(1, 0.2))
    pnp = _fake_run(root, CLIP_A, "pnp_tri", err=_err(2, 0.2))
    failed = _fake_run(root, CLIP_A, NUDGE, status="failed (build)", coverage=0.0,
                       err=_err(3, 0.0, all_nan=True))
    oracle = _fake_run(root, CLIP_A, ORACLE, err=_err(4, 0.3))
    _manifest(root, [(CLIP_A, FIXED, "ok", fixed), (CLIP_A, "pnp_tri", "ok", pnp),
                     (CLIP_A, NUDGE, "failed (build)", failed),
                     (CLIP_A, ORACLE, "ok", oracle)])
    # Review Focus 5: with the failed run in, the intersection is empty for everyone.
    with_failed = common_pixel_summary([fixed, pnp, failed])
    assert with_failed[str(fixed)]["hidden0"]["n_px"] == 0
    expected = common_pixel_summary([fixed, pnp])
    joint = common_pixel_summary([fixed, pnp, oracle])
    assert expected[str(fixed)]["hidden0"]["n_px"] > 0

    doc, _ = report.exp10_report(root, tuning_path=tmp_path / "none.json",
                                 cache_root=tmp_path / "cache")
    common = _table(doc, "## Common-pixel set")
    clip = f"{CLIP_A} (tuning clip)"
    assert _row(common, clip=clip, method=NUDGE)["set"] == "excluded: failed (build)"
    for run_dir, method in ((fixed, FIXED), (pnp, "pnp_tri")):
        row = _row(common, clip=clip, method=method)
        assert row["set"] == "defines the set"
        for cls in ("visible0", "hidden0"):
            assert row[f"{cls}.n_px"] == str(expected[str(run_dir)][cls]["n_px"])
            assert row[f"{cls}.err_median"] == f"{expected[str(run_dir)][cls]['err_median']:.4g}"
    assert not any(r["method"] == ORACLE for r in common)     # the oracle has its own heading
    oracle_rows = _table(doc, "## Oracle", nth=3)
    row = _row(oracle_rows, clip=clip, method=ORACLE)
    assert row["set"] == "oracle, scored on the set"
    assert row["hidden0.n_px"] == str(joint[str(oracle)]["hidden0"]["n_px"])
    assert int(row["hidden0.n_px"]) <= expected[str(fixed)]["hidden0"]["n_px"]


def test_oracle_never_headline(tmp_path, exp10, report):
    root = tmp_path / "runs"
    fixed = _fake_run(root, CLIP_A, FIXED, err=_err(1, 0.1))
    oracle = _fake_run(root, CLIP_A, ORACLE, coverage=0.99, slip=0.001, err=_err(4, 0.1))
    _manifest(root, [(CLIP_A, FIXED, "ok", fixed), (CLIP_A, ORACLE, "ok", oracle)])
    doc, _ = report.exp10_report(root, tuning_path=tmp_path / "none.json",
                                 cache_root=tmp_path / "cache")
    head, _, tail = doc.partition("## Oracle (control, not a headline row)")
    assert tail, "no oracle heading"
    assert ORACLE not in head and "label oracle" not in head
    tail = tail.split("\n## ", 1)[0]
    assert ORACLE in tail
    row = _row(_table(doc, "## Oracle", nth=1), clip=f"{CLIP_A} (tuning clip)", method=ORACLE)
    assert row["slip.median"] == "0.001"


@pytest.mark.parametrize("mode", ["--quality", "--timing", "--all"])
def test_tuning_required_before_quality(tmp_path, exp10, mode, capsys):
    root = tmp_path / "runs"
    code = exp10.main([mode, "--root", str(root), "--tuning", str(tmp_path / "missing.json"),
                       "--cache-root", str(tmp_path / "cache")])
    assert code != 0
    err = capsys.readouterr().err
    assert "--tune" in err and "missing.json" in err
    assert not (root / "exp10").exists()             # nothing ran, no manifest


def test_stale_tuning_file_refused(tmp_path, exp10):
    path = tmp_path / "tuning.json"
    good = {"selected": {"nudge_sigma_frac": 0.05, "nudge_cap_frac": 0.02},
            "fit_check": {"passed": True}, "fit_thresholds": exp10._fit_thresholds()}
    path.write_text(json.dumps(good))
    assert exp10.require_tuning(path) == {"nudge_sigma_frac": 0.05, "nudge_cap_frac": 0.02}
    for change in ({"fit_thresholds": {"min_fitness": 0.1, "min_iou": 0.1}},
                   {"selected": {"nudge_sigma_frac": 0.07, "nudge_cap_frac": 0.02}},
                   {"fit_check": {"passed": False}}):
        path.write_text(json.dumps({**good, **change}))
        with pytest.raises(exp10.TuningMissing):
            exp10.require_tuning(path)


def test_select_nudge_rule(exp10):
    def cand(sigma, cap, err, stretch, status="ok"):
        return {"nudge_sigma_frac": sigma, "nudge_cap_frac": cap, "status": status,
                "hidden0_err_median": err, "logarea_abs_p95": stretch}

    rows = [cand(0.02, 0.01, 0.200, 0.05), cand(0.05, 0.02, 0.2005, 0.01),
            cand(0.10, 0.05, 0.150, 0.30, status="failed (fit)"), cand(0.10, 0.01, None, 0.0),
            cand(0.05, 0.05, 0.30, 0.0)]
    best = exp10.select_nudge(rows)
    # 0.2005 is within the 0.5% tie band of 0.200: the lower stretch wins; failed rows and
    # rows without a hidden0 median are not candidates.
    assert (best["nudge_sigma_frac"], best["nudge_cap_frac"]) == (0.05, 0.02)
    rows[1]["hidden0_err_median"] = 0.21
    best = exp10.select_nudge(rows)
    assert (best["nudge_sigma_frac"], best["nudge_cap_frac"]) == (0.02, 0.01)
    assert exp10.select_nudge([cand(0.02, 0.01, 0.1, 0.0, status="failed (build)")]) is None


def test_shape_files_score_startup_vertices_only(tmp_path, tiny_scene, exp10):
    """The nudge's final shape error excludes Exp 5's extension (appended after the predicted
    mesh); stretch compares the startup vertices only."""
    clip = tiny_scene("asymmetric", "turn_return")
    mesh = true_object_mesh(clip)
    truth = transform(true_pose(clip, 0), mesh.vertices)
    n0 = len(truth)
    far = truth.mean(axis=0) + np.array([[5.0, 0, 0], [5.0, 5.0, 0], [5.0, 0, 5.0]])
    final_v = np.vstack([truth, far])
    final_f = np.vstack([mesh.faces, [[n0, n0 + 1, n0 + 2]]])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name, (v, f) in {"mesh_startup.npz": (truth, mesh.faces),
                         "mesh_final.npz": (final_v, final_f)}.items():
        np.savez(run_dir / name, vertices=v, faces=f, obj_ref=v)
    (run_dir / "mesh_status.json").write_text(json.dumps(
        {"method": NUDGE, "status": "ok", "files": [], "n_startup_vertices": n0,
         "n_final_vertices": n0 + 3}))
    (run_dir / "run.json").write_text(json.dumps({"method_params": {"correction": "nudge"}}))
    sim = {"s": 1.0, "R": np.eye(3).tolist(), "t": [0, 0, 0], "matrix": np.eye(4).tolist()}
    (run_dir / "metrics.json").write_text(json.dumps({"hidden_side": {"similarity": sim}}))

    shape, stretch = exp10.write_shape_files(run_dir, clip)
    assert shape["final"]["pred_to_true_median"] < 1e-3      # the far extension is not scored
    assert shape["startup"]["hidden0"]["median"] < 1e-3
    assert "first n_startup_vertices" in shape["final_scope"]
    assert stretch["final"]["logarea_abs_p95"] < 1e-9 and stretch["final"]["n_collapsed"] == 0
    assert json.loads((run_dir / "shape.json").read_text())["final"]["n_samples"] > 0
    # A failed run: no meshes, undefined with its label.
    (run_dir / "mesh_status.json").write_text(json.dumps(
        {"method": NUDGE, "status": "failed (fit)", "files": []}))
    shape, stretch = exp10.write_shape_files(run_dir, clip)
    assert shape["undefined"] == stretch["undefined"] == "failed (fit)"


def _realtime(run_dir: Path, registration_ms: float) -> Path:
    run_dir.mkdir(parents=True)
    repeats = [{"per_frame": [{"foreground_ms": v} for v in (10.0, 20.0, 30.0)],
                "per_job": [{"ms": 100.0}, {"ms": 50.0}, {"ms": None}]},
               {"per_frame": [{"foreground_ms": v} for v in (20.0, 40.0)],
                "per_job": [{"ms": 30.0}]}]
    (run_dir / "realtime.json").write_text(json.dumps({
        "per_repeat": repeats, "fps": 29.0, "latency_p95_ms": 12.0, "startup_ms": 900.0,
        "memory": {"peak_rss_mb": 2048.0, "peak_mps_driver_mb": None},
        "method_params": {"status": "ok", "registration_ms": registration_ms}}))
    return run_dir


def test_runtime_table_sources(tmp_path, exp10, report):
    """Build time from the cache stamp (meta.json), registration from the gated timing run
    (never the ungated quality run), and the per-frame / background arithmetic."""
    root = tmp_path / "runs"
    quality = _fake_run(root, CLIP_B, FIXED, params={"registration_ms": 999.0,
                                                     "fitness": 0.9, "silhouette_iou": 0.95})
    (quality / exp10.STAMP_NAME).write_text(json.dumps({"meta": {
        "build_ms": 1234.0, "decode_device": "cpu",
        "peak_mem_mb": {"mps_driver_allocated": 6000.0, "process_rss": 12000.0}}}))
    timing = _realtime(root / "exp10" / "t" / "20261204-130000-tim", registration_ms=11.0)
    _manifest(root, [(CLIP_B, FIXED, "ok", quality)], started="20261204-120000")
    _manifest(root, [(CLIP_B, FIXED, "ok", timing)], started="20261204-110000", mode="timing")
    doc, _ = report.exp10_report(root, tuning_path=tmp_path / "none.json",
                                 cache_root=tmp_path / "cache")
    row = _row(_table(doc, "## Runtime"), clip=CLIP_B, method=FIXED)
    assert row["registration_ms"] == "11"                     # the timing run, not 999
    assert (row["build_ms"], row["build_peak_mps_mb"], row["build_peak_rss_mb"],
            row["decode_device"]) == ("1234", "6000", "1.2e+04", "cpu")
    assert row["foreground_ms_per_frame"] == "20"             # median of 10,20,30,20,40
    # Per repeat: (100 + 50) * 100 / 3 = 5000 and 30 * 100 / 2 = 1500; median 3250.
    assert row["background_ms_per_100"] == "3250"
    assert (row["realtime.startup_ms"], row["realtime.peak_rss_mb"]) == ("900", "2048")
    assert row["timing_run_id"] == timing.name
    assert _row(_table(doc, "## Shape error"), clip=CLIP_B,
                method=FIXED)["fit"] == "fitness 0.9, IoU 0.95"


def test_records_use_newest_label(tmp_path, exp10, report):
    """A newer manifest's label wins; records made with an older label are not mixed in."""
    root = tmp_path / "runs"
    old_quality = _fake_run(root, CLIP_B, NUDGE, slip=0.5)
    new_timing = _realtime(root / "exp10" / "t" / "20261204-140000-new", registration_ms=7.0)
    _manifest(root, [(CLIP_B, NUDGE, "ok", old_quality, "gt", "sigma 0.05")],
              started="20261204-100000")
    _manifest(root, [(CLIP_B, NUDGE, "ok", new_timing, "gt", "sigma 0.1")],
              started="20261204-120000", mode="timing")
    records, _ = report._exp10_records(root)
    rec = records[(CLIP_B, "gt", NUDGE)]
    assert rec["label"] == "sigma 0.1"
    assert rec["quality"] is None and rec["timing"]["timing_run_dir"] == str(new_timing)
    doc, _ = report.exp10_report(root, tuning_path=tmp_path / "none.json",
                                 cache_root=tmp_path / "cache")
    row = _row(_table(doc, "## Coverage, slip"), clip=CLIP_B, method=NUDGE)
    assert row["slip.median"] == ""                          # the old-label quality run is not used
    assert _row(_table(doc, "## Row status"), clip=CLIP_B, method=NUDGE)["label"] == "sigma 0.1"


def test_common_set_error_is_a_note(tmp_path, exp10, report):
    root = tmp_path / "runs"
    a = _fake_run(root, CLIP_B, FIXED, err=_err(1, 0.1))
    b = _fake_run(root, CLIP_B, "pnp_tri", err=_err(2, 0.1))
    with np.load(b / NPZ_NAME) as z:                         # a grid from another clip
        np.savez_compressed(b / NPZ_NAME, err=z["err"][:2], cls=z["cls"][:2])
    _manifest(root, [(CLIP_B, FIXED, "ok", a), (CLIP_B, "pnp_tri", "ok", b)])
    doc, _ = report.exp10_report(root, tuning_path=tmp_path / "none.json",
                                 cache_root=tmp_path / "cache")
    assert f"{CLIP_B} / gt: no common set (" in doc
    assert "## Shape error" in doc                           # the rest of the report is there


def _tuning_file(path: Path, exp10) -> Path:
    path.write_text(json.dumps({
        "selected": {"nudge_sigma_frac": 0.05, "nudge_cap_frac": 0.02},
        "fit_check": {"passed": True}, "fit_thresholds": exp10._fit_thresholds()}))
    return path


def test_timing_gate_refusal_exits_nonzero(tmp_path, exp10, monkeypatch):
    def busy():
        raise RuntimeError("R19 timing gate: 1-minute host load is 9.00 (must be < 4)")

    monkeypatch.setattr(exp10, "_assert_timing_host_idle", busy)
    monkeypatch.setenv("WRAP3D_ALLOW_DOWNLOAD", "0")
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    root = tmp_path / "runs"
    tuning = _tuning_file(tmp_path / "tuning.json", exp10)
    code = exp10.main(["--timing", "--clips", CLIP_B, "--root", str(root),
                       "--tuning", str(tuning), "--cache-root", str(tmp_path / "cache")])
    assert code == 2
    (manifest,) = (root / "exp10").glob("manifest_timing_*.json")
    doc = json.loads(manifest.read_text())
    assert doc["timing_gate_passed"] is False
    assert all(r["timing_status"] == "not run" for r in doc["runs"] if r["condition"] != ORACLE)


def test_tune_refuses_to_overwrite(tmp_path, exp10, capsys):
    tuning = _tuning_file(tmp_path / "tuning.json", exp10)
    before = tuning.read_text()
    code = exp10.main(["--tune", "--root", str(tmp_path / "runs"), "--tuning", str(tuning),
                       "--cache-root", str(tmp_path / "cache")])
    assert code != 0 and tuning.read_text() == before
    err = capsys.readouterr().err
    assert "--force" in err and "0.05" in err
    assert not (tmp_path / "runs" / "exp10").exists()


# --- timing gate: caffeinate wrapper is self ---------------------------------------------------

class _FakeProc:
    def __init__(self, pid, cmdline, cwd="/proj/geometry"):
        self.info = {"pid": pid, "cmdline": cmdline}
        self._cwd = cwd

    def cwd(self):
        return self._cwd


def _gate(monkeypatch, own, others):
    gate = _load("run_exp5")

    class Me:
        def cmdline(self):
            return own

        def parents(self):
            return []

    monkeypatch.setattr(gate.psutil, "Process", Me)
    monkeypatch.setattr(gate.psutil, "process_iter", lambda attrs=None: iter(others))
    monkeypatch.setattr(gate.os, "getloadavg", lambda: (0.5, 0.5, 0.5))
    return gate


OWN = ["/proj/.venv/bin/python", "-u", "scripts/run_exp10.py", "--all"]


def test_gate_ignores_caffeinate_wrapper_of_own_command(monkeypatch):
    wrapper = _FakeProc(1, ["caffeinate", "-i", "../.venv/bin/python", "-u",
                            "scripts/run_exp10.py", "--all"])
    _gate(monkeypatch, OWN, [wrapper])._assert_timing_host_idle()


def test_gate_blocks_caffeinate_wrapping_other_run(monkeypatch):
    other = _FakeProc(2, ["caffeinate", "-i", "../.venv/bin/python", "-u",
                          "scripts/run_exp10.py", "--timing"])
    with pytest.raises(RuntimeError, match="another benchmark/test process"):
        _gate(monkeypatch, OWN, [other])._assert_timing_host_idle()


def test_gate_blocks_plain_pytest(monkeypatch):
    other = _FakeProc(3, ["/proj/.venv/bin/python", "-m", "pytest", "-q"])
    with pytest.raises(RuntimeError, match="another benchmark/test process"):
        _gate(monkeypatch, OWN, [other])._assert_timing_host_idle()


def test_gate_max_load_parameter(monkeypatch):
    gate = _gate(monkeypatch, OWN, [])
    monkeypatch.setattr(gate.os, "getloadavg", lambda: (6.0, 6.0, 6.0))
    with pytest.raises(RuntimeError, match="must be < 4"):
        gate._assert_timing_host_idle()
    gate._assert_timing_host_idle(max_load=8.0)
    with pytest.raises(RuntimeError, match="must be < 8"):
        monkeypatch.setattr(gate.os, "getloadavg", lambda: (8.0, 8.0, 8.0))
        gate._assert_timing_host_idle(max_load=8.0)


def test_exp10_gate_uses_load_cap(monkeypatch, exp10):
    seen = []
    fake = type("E", (), {"_assert_timing_host_idle": staticmethod(
        lambda max_load=4.0: seen.append(max_load))})
    monkeypatch.setattr(exp10, "_exp5", lambda: fake)
    exp10._assert_timing_host_idle()
    assert seen == [8.0] == [exp10.TIMING_MAX_LOAD]


# --- exploratory: registration gates off (ruling R20) ------------------------------------------

FIXED_U, NUDGE_U = f"{FIXED}_ungated", f"{NUDGE}_ungated"


def test_explore_conditions_and_labels(exp10):
    spec = next(s for s in EVAL_MATRIX["exp10"] if s.clip_id == CAR)
    nudge = {"nudge_sigma_frac": 0.02, "nudge_cap_frac": 0.01}
    assert [c.name for c in exp10.EXPLORE_CONDITIONS] == [FIXED_U, NUDGE_U]
    assert not set(exp10.EXPLORE_CONDITION_BY_NAME) & set(exp10.CONDITION_BY_NAME)
    for cond in exp10.EXPLORE_CONDITIONS:
        assert cond.headline_name in (FIXED, NUDGE)
        label = cond.label("gt", spec, "estimated", nudge)
        headline = exp10.CONDITION_BY_NAME[cond.headline_name].label("gt", spec, "estimated",
                                                                    nudge)
        assert label.endswith("_ungated") and label.startswith(headline) and label != headline
        method = cond.method("gt", Path("/nowhere"), nudge)
        assert method.name == cond.name and method.name.endswith("_ungated")
        assert (method.fit_min_fitness, method.fit_min_iou) == (0.0, 0.0)
        assert method.run_params["fit_gates_overridden"] is True
    gated = exp10.CONDITION_BY_NAME[FIXED].method("gt", Path("/nowhere"))
    assert gated.name == FIXED and not gated.fit_gates_overridden
    nudge_u = exp10.EXPLORE_CONDITION_BY_NAME[NUDGE_U].method("gt", Path("/nowhere"), nudge)
    assert (nudge_u.nudge_sigma_frac, nudge_u.nudge_cap_frac) == (0.02, 0.01)


def test_explore_targets(tmp_path, exp10):
    root = tmp_path / "runs"
    pairs, source = exp10.explore_targets(root)
    assert "no --all manifest" in source
    assert (CAR, "edgetam_cached") in pairs and not any(c.startswith("synthetic") for c, _ in pairs)
    folder = root / "exp10"
    folder.mkdir(parents=True)

    def manifest(started, rows):
        (folder / f"manifest_all_{started}.json").write_text(json.dumps({
            "mode": "all", "started": started,
            "runs": [{"clip": c, "mask": m, "condition": k, "status": st}
                     for c, m, k, st in rows]}))

    manifest("20261204-100000", [(CLIP_B, "gt", FIXED, "failed (fit)")])
    manifest("20261204-120000", [(CLIP_B, "gt", FIXED, "ok"), (CAR, "gt", FIXED, "failed (fit)"),
                                 (CAR, "gt", NUDGE, "failed (fit)"),
                                 (CAR, "edgetam_cached", "pnp_tri", "failed (fit)")])
    pairs, source = exp10.explore_targets(root)
    assert pairs == [(CAR, "gt")] and "manifest_all_20261204-120000.json" in source
    assert exp10.explore_targets(root, ["ycbv"])[0] == []


def _timing_run(root: Path, exp10, clip: str, method: str, label: str, nominal: dict,
                stamp: dict | None = None) -> Path:
    run_dir = root / "exp10" / clip.replace("/", "__") / method / f"20261204-1300{next(_IDS):02d}"
    run_dir.mkdir(parents=True)
    (run_dir / "realtime.json").write_text(json.dumps({
        "method": method, "clip_id": clip, "repeats": exp10.REPEATS, "worker_kind": "thread",
        "config": {"label": label}, "nominal_ms": nominal}))
    if stamp is not None:
        (run_dir / exp10.STAMP_NAME).write_text(json.dumps(stamp))
    return run_dir


def test_explore_nominal_falls_back_to_memory(tmp_path, exp10):
    root, cache = tmp_path / "runs", tmp_path / "cache"
    spec = next(s for s in EVAL_MATRIX["exp10"] if s.clip_id == CAR)
    nudge = {"nudge_sigma_frac": 0.02, "nudge_cap_frac": 0.01}
    stamp = exp10.cache_stamp(CAR, "gt", cache)
    cond = exp10.EXPLORE_CONDITION_BY_NAME[NUDGE_U]
    label = exp10.CONDITION_BY_NAME[NUDGE].label("gt", spec, "estimated", nudge)
    mem = exp10.CONDITION_BY_NAME["memory_keyframes_triggered"]
    # The headline img3d timing run failed its fit: no job, no nominal.
    _timing_run(root, exp10, CAR, NUDGE, label, {}, stamp)
    nominal, kind, _ = exp10.explore_nominal(root, CAR, "gt", spec, cond, nudge, cache, stamp)
    assert nominal == {} and kind.startswith("unavailable")
    mem_dir = _timing_run(root, exp10, CAR, mem.method("gt", cache).name,
                          mem.label("gt", spec, "estimated", nudge), {"depth_keyframe": 94.3})
    nominal, kind, source = exp10.explore_nominal(root, CAR, "gt", spec, cond, nudge, cache,
                                                  stamp)
    assert nominal == {"depth_keyframe": 94.3} and kind.startswith("fallback: memory")
    assert source == str(mem_dir)
    # A measured headline nominal wins.
    _timing_run(root, exp10, CAR, NUDGE, label, {"depth_keyframe": 80.0}, stamp)
    nominal, kind, _ = exp10.explore_nominal(root, CAR, "gt", spec, cond, nudge, cache, stamp)
    assert nominal == {"depth_keyframe": 80.0} and kind.startswith("measured")


def test_report_keeps_ungated_rows_out_of_headline(tmp_path, exp10, report):
    root = tmp_path / "runs"
    fixed = _fake_run(root, CLIP_B, FIXED, status="failed (fit)", coverage=0.0, slip=1.0)
    pnp = _fake_run(root, CLIP_B, "pnp_tri", coverage=0.7, slip=0.2, err=_err(2, 0.1))
    mem = _fake_run(root, CLIP_B, "memory_keyframes_triggered", coverage=0.75, slip=0.3,
                    err=_err(5, 0.1))
    _manifest(root, [(CLIP_B, FIXED, "failed (fit)", fixed), (CLIP_B, "pnp_tri", "ok", pnp),
                     (CLIP_B, "memory_keyframes_triggered", "ok", mem)])
    # Ungated rows: absurd numbers that would move any headline median they reached.
    ungated = {}
    for cond in (FIXED_U, NUDGE_U):
        run_dir = _fake_run(root, CLIP_B, cond, coverage=0.99, slip=42.0, err=_err(7, 0.0),
                            params={"fitness": 0.56, "silhouette_iou": 0.85,
                                    "init_used": "model_pose", "fit_min_fitness": 0.0,
                                    "fit_min_iou": 0.0})
        (run_dir / "per_frame.jsonl").write_text("\n".join(json.dumps({"events": e}) for e in (
            [], ["mesh_nudged:12"], ["nudge_skipped:slid"], ["mesh_nudged:3"])))
        ungated[cond] = run_dir
    _manifest(root, [(CLIP_B, c, "ok", d, "gt", f"label {c} / explore_ungated")
                     for c, d in ungated.items()], started="20261204-130000",
              mode="explore_ungated")
    doc, _ = report.exp10_report(root, tuning_path=tmp_path / "none.json",
                                 cache_root=tmp_path / "cache")
    heading = "## Exploratory: registration gates off (not headline)"
    head, _, tail = doc.partition(heading)
    assert tail, "no exploratory heading"
    assert "_ungated" not in head and "explore_ungated" not in head
    assert _row(_table(doc, "## Row status"), clip=CLIP_B, method=FIXED)["status"] == \
        "failed (fit)"
    medians = _table(doc, "## Medians across clips")
    head_fixed = _row(medians, scope="gt mask, all clips but the tuning clip", method=FIXED)
    assert head_fixed["n_ok"] == "0" and head_fixed["n_failed"] == "1"
    assert head_fixed["coverage.mean"] == "0" and head_fixed["slip.median"] == ""
    common = _table(doc, "## Common-pixel set")
    assert {r["method"] for r in common} == {FIXED, "pnp_tri", "memory_keyframes_triggered"}
    expected = common_pixel_summary([pnp, mem])
    assert _row(common, method="pnp_tri")["hidden0.n_px"] == \
        str(expected[str(pnp)]["hidden0"]["n_px"])
    # The exploratory section: ungated rows beside the headline baselines, with the fit.
    rows = _table(doc, heading, nth=1)
    assert [r["method"] for r in rows] == [FIXED_U, NUDGE_U, "pnp_tri",
                                           "memory_keyframes_triggered", ORACLE]
    u = _row(rows, method=NUDGE_U)
    assert (u["fit.fitness"], u["fit.silhouette_iou"], u["fit.init_used"]) == (
        "0.56", "0.85", "model_pose")
    assert (u["slip.median"], u["n_nudges"], u["n_nudges_skipped"]) == ("42", "2", "1")
    assert _row(rows, method="pnp_tri")["slip.median"] == "0.2"
    assert FIXED not in [r["method"] for r in rows]


def test_frame0_overlay(tmp_path, tiny_scene, exp10):
    import cv2
    clip = tiny_scene("asymmetric", "turn_return")
    mesh = true_object_mesh(clip)
    run_dir, export = tmp_path / "run", tmp_path / "export"
    run_dir.mkdir()
    export.mkdir()
    assert exp10.write_frame0_overlay(run_dir, export) is None        # no startup mesh
    v = transform(true_pose(clip, 0), mesh.vertices)
    v = v + np.array([0.15, 0.0, 0.0]) * np.linalg.norm(np.ptp(v, axis=0))   # off the mask
    np.savez(run_dir / "mesh_startup.npz", vertices=v, faces=mesh.faces, obj_ref=v)
    K = clip.K
    (run_dir / "run.json").write_text(json.dumps({
        "clip_id": clip.id, "mask_source": "gt", "method": FIXED_U,
        "K": {"fx": K.fx, "fy": K.fy, "cx": K.cx, "cy": K.cy, "width": K.width,
              "height": K.height},
        "method_params": {"fitness": 0.5, "silhouette_iou": 0.8, "init_used": "model_pose",
                          "fit_min_fitness": 0.0, "fit_min_iou": 0.0}}))
    frame = np.asarray(clip.frame(0))
    cv2.imwrite(str(export / "frame0.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    mask = np.asarray(clip.input_masks("gt")[0], bool)
    cv2.imwrite(str(export / "mask0.png"), mask.astype(np.uint8) * 255)
    out = exp10.write_frame0_overlay(run_dir, export)
    assert out == run_dir / exp10.OVERLAY_NAME
    image = cv2.imread(str(out))
    assert image is not None and image.shape[0] >= 360
    # Red silhouette outline and green mask outline are both drawn.
    assert ((image[..., 2] == 255) & (image[..., 1] == 0) & (image[..., 0] == 0)).any()
    assert ((image[..., 1] == 255) & (image[..., 2] == 0) & (image[..., 0] == 0)).any()
