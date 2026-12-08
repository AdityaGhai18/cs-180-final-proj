"""Experiment 9 pre-pass glue (Task G1): input export and job naming (main environment), and the
pure parts of the CUT3R pre-pass script (input geometry, depth resampling, RoPE patch, cache
files), which runs in its own environment but imports only the standard library and NumPy at
module level."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from wrap3d import prepass
from wrap3d.prepass import PrepassCache, prepass_run_info
from wrap3d.runner.offline import RunConfig

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "ff3d"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def exp():
    return _load("export_exp9")


@pytest.fixture(scope="module")
def cut3r():
    return _load("prepass_cut3r")


# --- naming and jobs ---------------------------------------------------------------------------

def test_modes_match_wrap3d(exp, cut3r):
    assert exp.MODES is prepass.MODES
    assert cut3r.MODES == prepass.MODES


def test_variant_names_live_in_wrap3d(exp):
    vn = prepass.variant_name
    assert exp.variant_name is vn                     # the export script reuses it (M9)
    assert vn("full", "gt") == "full"
    assert vn("full", None) == "full"
    assert vn("masked", "gt") == "masked@gt"
    assert vn("masked_blur", "edgetam_cached") == "masked_blur@edgetam_cached"
    with pytest.raises(ValueError, match="needs a mask source"):
        vn("masked", None)
    with pytest.raises(ValueError, match="unknown input mode"):
        vn("blurred", "gt")


def test_cut3r_script_takes_variant_names_from_the_jobs_file():
    """The CUT3R environment cannot import wrap3d: it never derives a name, it uses the job's."""
    src = (SCRIPTS / "prepass_cut3r.py").read_text()
    assert "variant_name" not in src and 'job["variant"]' in src


def test_plan_jobs_two_sources_never_collide(exp, tmp_path):
    jobs = exp.plan_jobs("davis/car-roundabout", 75, ["gt", "edgetam_cached"], root=tmp_path)
    assert [j["variant"] for j in jobs] == ["full", "masked@gt", "masked_blur@gt",
                                            "masked@edgetam_cached",
                                            "masked_blur@edgetam_cached"]
    full = jobs[0]
    assert full["mask_source"] is None and full["export_dir"] == "gt/davis__car-roundabout"
    assert {j["export_dir"] for j in jobs[3:]} == {"edgetam_cached/davis__car-roundabout"}
    assert all(j["mask_source"] == "edgetam_cached" for j in jobs[3:])
    assert all(j["n_frames"] == 75 and j["clip_id"] == "davis/car-roundabout" for j in jobs)
    # Distinct cache directories for every job.
    dirs = {prepass.cache_dir("ff3d/cut3r", j["clip_id"], j["variant"]) for j in jobs}
    assert len(dirs) == len(jobs)


def test_plan_jobs_single_source(exp, tmp_path):
    jobs = exp.plan_jobs("ycbv/000049_000003@159-559", 400, ["gt"], root=tmp_path)
    assert [(j["input_mode"], j["variant"]) for j in jobs] == [
        ("full", "full"), ("masked", "masked@gt"), ("masked_blur", "masked_blur@gt")]
    assert jobs[0]["export_dir"] == "gt/ycbv__000049_000003@159-559"
    with pytest.raises(ValueError, match="no mask sources"):
        exp.plan_jobs("x/y", 3, [], root=tmp_path)


def test_export_clip_per_mask_source(exp, tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    gt = clip.masks["gt"]
    shifted = [np.roll(np.asarray(m, bool), 6, axis=1) for m in gt]
    clip = type(clip)(**{**clip.__dict__, "masks": {"gt": gt, "edgetam_cached": shifted}})
    logs = []
    jobs = exp.export_clip(clip, ["gt", "edgetam_cached"], root=tmp_path, log=logs.append)
    a = exp.export_dir(clip.id, "gt", tmp_path)
    b = exp.export_dir(clip.id, "edgetam_cached", tmp_path)
    assert a != b and (a / "manifest.json").is_file() and (b / "manifest.json").is_file()
    assert json.loads((b / "manifest.json").read_text())["mask_source"] == "edgetam_cached"
    ma = (a / "masked" / "000003.png").read_bytes()
    mb = (b / "masked" / "000003.png").read_bytes()
    assert ma != mb                                  # each source's masked inputs kept apart
    assert (a / "full" / "000003.png").read_bytes() == (b / "full" / "000003.png").read_bytes()
    assert len(jobs) == 5 and all(len(logs) == 2 and "exported" in m for m in logs)
    # A second call reuses both; --force re-exports.
    assert exp.export_is_current(a, clip.id, clip.n_frames, "gt")
    logs.clear()
    exp.export_clip(clip, ["gt", "edgetam_cached"], root=tmp_path, log=logs.append)
    assert all(m.startswith("export current") for m in logs)
    logs.clear()
    exp.export_clip(clip, ["gt"], root=tmp_path, force=True, log=logs.append)
    assert logs[0].startswith("exported")
    # Missing frames or another mask source are not current.
    (a / "mask" / "000002.png").unlink()
    assert not exp.export_is_current(a, clip.id, clip.n_frames, "gt")
    assert not exp.export_is_current(b, clip.id, clip.n_frames, "gt")


def test_jobs_file_roundtrip_and_selection(exp, cut3r, tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    jobs = exp.export_clip(clip, ["gt"], root=tmp_path, log=lambda m: None)
    path = exp.write_jobs(jobs, tmp_path)
    assert path == tmp_path / exp.JOBS_NAME
    loaded = cut3r.load_jobs(path)
    assert loaded == jobs
    assert [j["variant"] for j in cut3r.select_jobs(loaded, modes=["masked"])] == ["masked@gt"]
    assert cut3r.select_jobs(loaded, clips=["nope"]) == []
    frames, src = cut3r.job_frames(loaded[1], tmp_path)
    assert len(frames) == clip.n_frames and frames[2].name == "000002.png"
    assert frames[0].parent.name == "masked" and src["export_mask_source"] == "gt"
    assert src["frame0_mask_path"].endswith("mask/000000.png")
    frames, src = cut3r.job_frames(loaded[0], tmp_path, max_frames=4)
    assert len(frames) == 4 and frames[0].parent.name == "full"
    assert src["frame0_mask_path"].endswith("mask/000000.png")    # full: the source's mask
    with pytest.raises(ValueError, match="export mask source"):
        cut3r.job_frames({**loaded[1], "mask_source": "edgetam_cached"}, tmp_path)
    with pytest.raises(FileNotFoundError, match="export_exp9"):
        cut3r.load_jobs(tmp_path / "missing.json")


# --- CUT3R input geometry and depth resampling ------------------------------------------------

@pytest.mark.parametrize("w,h,model", [(640, 480, [512, 384]), (854, 480, [512, 288])])
def test_input_geometry_non_square(cut3r, w, h, model):
    for policy in cut3r.SQUARE_POLICIES:
        g = cut3r.input_geometry(w, h, square_policy=policy)
        assert g["model_size"] == model and g["square_policy"] == "crop"
        assert g == cut3r.input_geometry(w, h)          # the policy only concerns square frames
        assert g["offset_xy"] == [0.0, 0.0]
        assert cut3r.view_box_original(g) == pytest.approx([0, 0, w, h], abs=1.0)


def test_input_geometry_square(cut3r):
    crop = cut3r.input_geometry(256, 256, square_policy="crop")
    assert crop["resized_size"] == [512, 512] and crop["crop_box_resized"] == [0, 64, 512, 448]
    assert crop["model_size"] == [512, 384]
    assert cut3r.view_box_original(crop) == pytest.approx([0, 32, 256, 224])
    squash = cut3r.input_geometry(256, 256, square_policy="squash")
    assert squash["model_size"] == [512, 384] and squash["scale_xy"] == [2.0, 1.5]
    assert cut3r.view_box_original(squash) == pytest.approx([0, 0, 256, 256])
    square = cut3r.input_geometry(256, 256, square_policy="square")
    assert square["model_size"] == [512, 512]
    with pytest.raises(ValueError, match="square_policy"):
        cut3r.input_geometry(256, 256, square_policy="pad")


def test_resample_linear_ramp_exact(cut3r):
    g = cut3r.input_geometry(640, 480)                       # model 512x384, scale 0.8
    xm = np.arange(512, dtype=float)
    ym = np.arange(384, dtype=float)
    ramp = 1.0 + 0.01 * xm[None, :] + 0.02 * ym[:, None]
    out = cut3r.resample_to_original(ramp, g)
    assert out.shape == (480, 640) and out.dtype == np.float32
    assert not np.isnan(out).any()                           # the model saw the whole frame
    u = (np.arange(640) + 0.5) * 0.8 - 0.5
    v = (np.arange(480) + 0.5) * 0.8 - 0.5
    expect = 1.0 + 0.01 * np.clip(u, 0, 511)[None, :] + 0.02 * np.clip(v, 0, 383)[:, None]
    np.testing.assert_allclose(out, expect, rtol=1e-6)


def test_resample_square_crop_nan_outside_view(cut3r):
    g = cut3r.input_geometry(256, 256, square_policy="crop")
    const = np.full((384, 512), 2.5)
    out = cut3r.resample_to_original(const, g)
    assert np.isnan(out[:32]).all() and np.isnan(out[224:]).all()
    np.testing.assert_allclose(out[32:224], 2.5)
    # Frame row v covers model rows 2v-64 and 2v-63: its centre is at y_m = 2v - 63.5.
    ramp = np.repeat(np.arange(384, dtype=float)[:, None], 512, axis=1)
    out = cut3r.resample_to_original(ramp, g)
    assert out[32, 0] == pytest.approx(0.5) and out[223, 0] == pytest.approx(382.5)
    with pytest.raises(ValueError, match="model input"):
        cut3r.resample_to_original(np.zeros((10, 10)), g)


def test_mask_fraction_in_view_square_crop(cut3r):
    g = cut3r.input_geometry(256, 256, square_policy="crop")     # sees rows 32..223
    view = cut3r.view_mask(g)
    assert view[32:224].all() and not view[:32].any() and not view[224:].any()
    mask = np.zeros((256, 256), np.uint8)
    mask[0:64, 10:20] = 255                                       # 32 of 64 rows in view
    mask[100:132, 10:20] = 255                                    # all in view
    info = cut3r.mask_fraction_in_view(mask, g)
    assert info == {"frame0_mask_px": 960, "frame0_mask_px_in_view": 640,
                    "frame0_mask_fraction_in_view": pytest.approx(2 / 3)}
    empty = cut3r.mask_fraction_in_view(np.zeros((256, 256)), g)
    assert empty["frame0_mask_px"] == 0 and empty["frame0_mask_fraction_in_view"] is None
    whole = cut3r.mask_fraction_in_view(np.ones((480, 640)), cut3r.input_geometry(640, 480))
    assert whole["frame0_mask_fraction_in_view"] == 1.0
    with pytest.raises(ValueError, match="mask is"):
        cut3r.mask_fraction_in_view(np.ones((10, 10)), g)


def test_frame0_mask_info_reads_the_export_mask(cut3r, tmp_path):
    import cv2
    mask = np.zeros((256, 256), np.uint8)
    mask[200:240, :] = 255                                        # rows 224..239 out of view
    path = tmp_path / "000000.png"
    cv2.imwrite(str(path), mask)
    g = cut3r.input_geometry(256, 256)
    info = cut3r.frame0_mask_info({"export_mask_source": "gt", "frame0_mask_path": str(path)}, g)
    assert info["frame0_mask_source"] == "gt" and info["frame0_mask_px"] == 40 * 256
    assert info["frame0_mask_fraction_in_view"] == pytest.approx(24 / 40)
    none = cut3r.frame0_mask_info({"export_mask_source": None, "frame0_mask_path": None}, g)
    assert none["frame0_mask_fraction_in_view"] is None


def test_mps_fallback_state_read_at_import_and_never_set(monkeypatch):
    src = (SCRIPTS / "prepass_cut3r.py").read_text()
    assert 'setdefault("PYTORCH_ENABLE_MPS_FALLBACK"' not in src
    assert 'os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]' not in src
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    on = _load("prepass_cut3r")
    assert on.mps_fallback_state()["mps_fallback_enabled"] is True
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK")
    off = _load("prepass_cut3r")
    assert off.mps_fallback_state() == {"mps_fallback_enabled": False,
                                        "pytorch_enable_mps_fallback_env": None,
                                        "torch_imported_before_script": "torch" in sys.modules}


def test_pose_deviation(cut3r):
    T = np.eye(4)
    T[:3, 3] = [0.3, 0.4, 0.0]
    c, s = np.cos(np.radians(10)), np.sin(np.radians(10))
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    d = cut3r.pose_deviation(T)
    assert d["rot_deg"] == pytest.approx(10.0) and d["trans_norm"] == pytest.approx(0.5)


def test_rope_patch_matches_cuda_kernel_formula(cut3r):
    """``_rope2d_forward`` against the curope kernel's loop: angle = pos * F0 / base**(i/Q),
    pairs (u_i, v_i) = (token[i], token[i+Q]) within each of the y and x halves."""
    torch = pytest.importorskip("torch")

    class Rope:
        base, F0 = 100.0, 1.0

        @staticmethod
        def rotate_half(x):
            x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
            return torch.cat((-x2, x1), dim=-1)

    rng = np.random.default_rng(0)
    B, H, N, D = 2, 3, 5, 16
    tokens = rng.standard_normal((B, H, N, D)).astype(np.float32)
    pos = rng.integers(0, 20, (B, N, 2))
    pos[:, 0] = -1                                           # CUT3R's pose token
    out = cut3r._rope2d_forward(Rope(), torch.from_numpy(tokens), torch.from_numpy(pos)).numpy()

    Q = D // 4
    inv = 1.0 / Rope.base ** (np.arange(Q) / Q)
    expect = tokens.astype(np.float64).copy()
    for b in range(B):
        for n in range(N):
            for half in (0, 1):                              # 0: y (pos[..., 0]), 1: x
                ang = pos[b, n, half] * inv
                base = half * D // 2
                u = tokens[b, :, n, base:base + Q].astype(np.float64)
                v = tokens[b, :, n, base + Q:base + 2 * Q].astype(np.float64)
                expect[b, :, n, base:base + Q] = u * np.cos(ang) - v * np.sin(ang)
                expect[b, :, n, base + Q:base + 2 * Q] = v * np.cos(ang) + u * np.sin(ang)
    np.testing.assert_allclose(out, expect, atol=1e-5)


# --- cache files -------------------------------------------------------------------------------

def _write_cache(cut3r, root, variant="masked@gt", mask_source="gt", n=4, present=None):
    d = cut3r.cache_dir("kubric/movi_e_1", variant, root)
    w = cut3r.CacheWriter(d, {"clip_id": "kubric/movi_e_1", "variant": variant,
                              "input_mode": variant.split("@")[0], "mask_source": mask_source,
                              "commit": "c", "weights": "w.pth", "device": "cpu",
                              "runnable": True, "n_frames_expected": n, "finished": False})
    for t in (range(n) if present is None else present):
        w.write_frame(t, 100.0 + t, 50.0 + t, cam2world=np.eye(4, dtype=np.float32))
    return d, w


def test_cache_readable_by_wrap3d(cut3r, tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    d, w = _write_cache(cut3r, tmp_path, n=clip.n_frames)
    w.update_meta(finished="now")
    assert d == tmp_path / "ff3d" / "cut3r" / "kubric__movi_e_1" / "masked@gt"
    c = PrepassCache("ff3d/cut3r", "kubric/movi_e_1", "masked@gt", root=tmp_path)
    assert c.complete and c.meta["model"] == "ff3d/cut3r" and c.meta["input_mode"] == "masked"
    assert c.ms(2) == pytest.approx(102.0)
    assert c.peak_mem_mb == pytest.approx(50.0 + clip.n_frames - 1)   # last running peak
    np.testing.assert_array_equal(c.load(1)["cam2world"], np.eye(4))

    def cfg(src):
        return RunConfig(experiment="exp9", mask_source=src, landmark_source=None,
                         write_videos=False)
    assert not prepass_run_info(c, clip, cfg("gt"))["prepass_mask_source_mismatch"]
    assert prepass_run_info(c, clip, cfg("edgetam_cached"))["prepass_mask_source_mismatch"]


def test_cache_is_current(cut3r, tmp_path):
    expect = {"commit": "c", "weights": "w.pth", "device": "cpu", "mask_source": "gt",
              "n_frames_expected": 4}
    d, w = _write_cache(cut3r, tmp_path)
    assert not cut3r.cache_is_current(d, expect)              # not finished
    w.update_meta(finished="now")
    assert cut3r.cache_is_current(d, expect)
    assert not cut3r.cache_is_current(d, {**expect, "device": "mps"})
    (d / "frames" / "000002.npz").unlink()
    assert not cut3r.cache_is_current(d, expect)
    d2, w2 = _write_cache(cut3r, tmp_path / "p", present=[0, 1])
    w2.update_meta(finished="now")
    assert not cut3r.cache_is_current(d2, expect)             # partial
    w2.update_meta(error="boom")
    assert not cut3r.cache_is_current(d2, expect)


def test_cache_writer_restarts_from_scratch(cut3r, tmp_path):
    d, _ = _write_cache(cut3r, tmp_path)
    (d / "frames" / "000009.npz").write_bytes(b"stale")
    d, w = _write_cache(cut3r, tmp_path, present=[0])
    assert sorted(p.name for p in (d / "frames").iterdir()) == ["000000.npz"]
    assert json.loads((d / "timing.json").read_text())["ms"] == [100.0]
    assert not any(p.name.endswith(".tmp") for p in d.rglob("*"))


def test_cut3r_script_never_imports_wrap3d():
    src = (SCRIPTS / "prepass_cut3r.py").read_text()
    assert "import wrap3d" not in src and "from wrap3d" not in src


# --- main(): the sweep keeps going past job failures (fix round 1: M2, M3) ------------------

class FakeRunner:
    """Stands in for the CUT3R model: writes a cache like ``Runner.run`` does."""
    init_error: Exception | None = None
    fail_variants: set = set()
    runs: list = []

    def __init__(self, device, square_policy):
        if FakeRunner.init_error is not None:
            raise FakeRunner.init_error
        self.device, self.rope, self.load_s = device, "fake", 0.0
        self.provenance = {"device": device, "checkpoint_sha256_16": "fake"}

    def smoke_check(self):
        return {"smoke_check_ms_2_steps": 1.0}

    def run(self, frames, out, meta, geom):
        FakeRunner.runs.append(meta["variant"])
        mod = sys.modules["prepass_cut3r_under_test"]
        w = mod.CacheWriter(out, {**meta, "runnable": True, "input_geometry": geom})
        for t in range(len(frames)):
            if meta["variant"] in FakeRunner.fail_variants and t == 2:
                w.update_meta(error="RuntimeError: boom", error_stage="run")
                raise RuntimeError("boom")
            w.write_frame(t, 10.0, 1.0, cam2world=np.eye(4, dtype=np.float32))
        w.update_meta(finished="now")
        return {"ms_median": 10.0, "ms_p95": 10.0, "peak_mem_mb": 1.0, "peak_mem_kind": "fake"}


@pytest.fixture
def sweep(exp, tiny_scene, tmp_path, monkeypatch):
    """A jobs file for one tiny clip, a fresh CUT3R module with ``Runner`` faked, and a runner."""
    clip = tiny_scene("cylinder", "turntable")
    jobs = exp.export_clip(clip, ["gt"], root=tmp_path / "exports", log=lambda m: None)
    exp.write_jobs(jobs, tmp_path / "exports")
    mod = _load("prepass_cut3r")
    monkeypatch.setattr(mod, "Runner", FakeRunner)
    FakeRunner.init_error, FakeRunner.fail_variants, FakeRunner.runs = None, set(), []
    root = tmp_path / "cache"

    def run(*extra):
        import warnings
        with warnings.catch_warnings():                  # main() adds a FutureWarning filter
            return mod.main(["--exp9", "--jobs", str(tmp_path / "exports" / exp.JOBS_NAME),
                             "--cache-root", str(root), *extra])
    return mod, clip, root, run


def _meta(root, clip, variant):
    return json.loads((root / "ff3d" / "cut3r" / clip.id.replace("/", "__") / variant
                       / "meta.json").read_text())


def test_main_job_failure_is_recorded_and_the_sweep_continues(sweep):
    mod, clip, root, run = sweep
    FakeRunner.fail_variants = {"masked@gt"}
    assert run() == 1
    assert FakeRunner.runs == ["full", "masked@gt", "masked_blur@gt"]
    bad = _meta(root, clip, "masked@gt")
    assert bad["error"] == "RuntimeError: boom" and bad["error_stage"] == "run"
    assert not PrepassCache("ff3d/cut3r", clip.id, "masked@gt", root=root).complete_for(clip.n_frames)
    for v in ("full", "masked_blur@gt"):
        assert PrepassCache("ff3d/cut3r", clip.id, v, root=root).complete_for(clip.n_frames)
        m = _meta(root, clip, v)
        assert m["mps_fallback_enabled"] is mod.MPS_FALLBACK_ENABLED
        assert m["frame0_mask_source"] == "gt" and 0 < m["frame0_mask_fraction_in_view"] <= 1
    status = json.loads((root / "ff3d" / "cut3r" / "_runnable.json").read_text())
    assert status["runnable"] is True
    # A rerun redoes only the failed job.
    FakeRunner.fail_variants, FakeRunner.runs = set(), []
    assert run() == 0 and FakeRunner.runs == ["masked@gt"]
    # The fallback state is part of currency: a change rebuilds everything.
    mod.MPS_FALLBACK_ENABLED = not mod.MPS_FALLBACK_ENABLED
    FakeRunner.runs = []
    assert run() == 0 and len(FakeRunner.runs) == 3


def _error(root, clip, variant):
    path = root / "ff3d" / "cut3r" / clip.id.replace("/", "__") / variant / "error.json"
    return json.loads(path.read_text()) if path.is_file() else None


def test_main_prepare_failure_is_recorded(sweep, tmp_path):
    mod, clip, root, run = sweep
    (tmp_path / "exports" / "gt" / clip.id.replace("/", "__") / "masked_blur" / "000003.png").unlink()
    assert run() == 1
    bad = _error(root, clip, "masked_blur@gt")
    assert bad["error_stage"] == "prepare" and "missing input frames" in bad["error"]
    assert bad["existing_cache"] == "none" and bad["variant"] == "masked_blur@gt"
    assert FakeRunner.runs == ["full", "masked@gt"]
    c = PrepassCache("ff3d/cut3r", clip.id, "masked_blur@gt", root=root)
    assert not c.complete_for(clip.n_frames) and c.last_attempt_error["error_stage"] == "prepare"


def test_complete_cache_survives_a_later_prepare_failure(sweep, tmp_path):
    """Fix round 2: a transient prepare failure never deletes a finished cache, and the job is
    still reported as failed (exit 1, error.json, PrepassCache/run info), never as fine."""
    mod, clip, root, run = sweep
    assert run() == 0
    d = root / "ff3d" / "cut3r" / clip.id.replace("/", "__") / "masked@gt"
    before = {p.name: p.read_bytes() for p in d.rglob("*") if p.is_file()}
    png = tmp_path / "exports" / "gt" / clip.id.replace("/", "__") / "masked" / "000005.png"
    moved = png.with_name("moved.bin")
    png.rename(moved)                                          # the export goes missing
    FakeRunner.runs = []
    assert run() == 1 and FakeRunner.runs == []                # nothing was rebuilt
    after = {p.name: p.read_bytes() for p in d.rglob("*") if p.is_file() and p.name != "error.json"}
    assert after == before                                     # the cache is byte-for-byte intact
    err = _error(root, clip, "masked@gt")
    assert err["error_stage"] == "prepare" and err["existing_cache"] == "finished"
    c = PrepassCache("ff3d/cut3r", clip.id, "masked@gt", root=root)
    assert c.complete_for(clip.n_frames)
    assert c.provenance(clip.n_frames)["last_attempt_error"]["error_stage"] == "prepare"
    cfg = RunConfig(experiment="exp9", mask_source="gt", landmark_source=None, write_videos=False)
    info = prepass_run_info(c, clip, cfg)
    assert info["prepass_last_attempt_failed"] is True and info["prepass_incomplete"] is False
    # The export comes back: the next attempt succeeds, finds the cache current, clears the error.
    moved.rename(png)
    FakeRunner.runs = []
    assert run() == 0 and FakeRunner.runs == []
    assert _error(root, clip, "masked@gt") is None
    c = PrepassCache("ff3d/cut3r", clip.id, "masked@gt", root=root)
    assert c.last_attempt_error is None
    assert prepass_run_info(c, clip, cfg)["prepass_last_attempt_failed"] is False


def test_a_rebuild_supersedes_an_old_error_record(cut3r, tmp_path):
    d = cut3r.cache_dir("kubric/movi_e_1", "full", tmp_path)
    try:
        raise OSError("export moved")
    except OSError as e:
        rec = cut3r.record_job_error(d, {"variant": "full"}, "prepare", e)
    assert rec["existing_cache"] == "none" and (d / "error.json").is_file()
    cut3r.CacheWriter(d, {"variant": "full"})
    assert not (d / "error.json").exists()


def test_main_unrunnable_only_from_the_device_check(sweep):
    mod, clip, root, run = sweep
    assert run() == 0                                         # complete caches exist
    FakeRunner.init_error, FakeRunner.runs = RuntimeError("no MPS"), []
    assert run("--force") == 2
    status = json.loads((root / "ff3d" / "cut3r" / "_runnable.json").read_text())
    assert status["runnable"] is False and "no MPS" in status["error"]
    # The job caches were not touched by the failed start.
    for v in ("full", "masked@gt", "masked_blur@gt"):
        assert PrepassCache("ff3d/cut3r", clip.id, v, root=root).complete_for(clip.n_frames)


def test_main_argument_guards(sweep):
    mod, clip, root, run = sweep
    with pytest.raises(SystemExit):
        run("--max-frames", "3")
    with pytest.raises(SystemExit):
        mod.main(["--smoke"])                                 # default cache root refused
