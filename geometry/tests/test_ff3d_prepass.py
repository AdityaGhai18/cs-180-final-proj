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
    assert exp.MODES == prepass.MODES == cut3r.MODES


def test_variant_names(exp):
    assert exp.variant_name("full", "gt") == "full"
    assert exp.variant_name("full", None) == "full"
    assert exp.variant_name("masked", "gt") == "masked@gt"
    assert exp.variant_name("masked_blur", "edgetam_cached") == "masked_blur@edgetam_cached"
    with pytest.raises(ValueError, match="needs a mask source"):
        exp.variant_name("masked", None)
    with pytest.raises(ValueError, match="unknown input mode"):
        exp.variant_name("blurred", "gt")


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
    frames, _ = cut3r.job_frames(loaded[0], tmp_path, max_frames=4)
    assert len(frames) == 4 and frames[0].parent.name == "full"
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
