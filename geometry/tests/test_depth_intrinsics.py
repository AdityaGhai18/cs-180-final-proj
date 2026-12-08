import dataclasses
import inspect
import logging
import math
import resource
from pathlib import Path

import cv2
import numpy as np
import pytest

from wrap3d import depth as depth_mod
from wrap3d import intrinsics as intr_mod
from wrap3d.camera import Intrinsics, make_pose
from wrap3d.depth import (DepthResult, cached_depth, match_depth_to_K, rescale_depth_to_focal,
                          resolve_depth_model)
from wrap3d.intrinsics import calibrate_checkerboard, estimate_from_first_frame, resolve_intrinsics
from wrap3d.mesh import make_plane
from wrap3d.render import Open3DRaycastRenderer
from wrap3d.texture import checkerboard, lookup

SAMPLE_IMAGE = Path(__file__).parents[2] / "data" / "images" / "02_tabby_cat.png"


class FakeDepthPro:
    """Stands in for ``DepthModel`` so fast tests never load a model."""

    name = "depthpro"

    def __init__(self, focal=200.0, z=2.0):
        self.focal, self.z, self.calls = focal, z, 0

    def predict(self, rgb):
        self.calls += 1
        h, w = rgb.shape[:2]
        return DepthResult(depth=np.full((h, w), self.z, np.float32), kind="metric_Z",
                           model_id="fake/depthpro", focal_px=self.focal, device="cpu", ms=1.0,
                           fov_deg=55.0, dtype="float32")


def _no_K(clip):
    return dataclasses.replace(clip, K=None)


# --- rescaling ---------------------------------------------------------------------

def test_rescale_depth_to_focal():
    d = np.array([[1.0, 2.0], [np.nan, 4.0]], np.float32)
    out = rescale_depth_to_focal(d, f_model=500.0, f_run=600.0)
    np.testing.assert_allclose(out[[0, 0, 1], [0, 1, 1]], [1.2, 2.4, 4.8], rtol=1e-6)
    assert np.isnan(out[1, 0])
    assert out.dtype == np.float32
    np.testing.assert_array_equal(rescale_depth_to_focal(d, 500.0, 500.0), d)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            rescale_depth_to_focal(d, bad, 600.0)
        with pytest.raises(ValueError):
            rescale_depth_to_focal(d, 600.0, bad)


def test_match_depth_to_K_rescales_metric_with_focal():
    r = FakeDepthPro(focal=200.0).predict(np.zeros((4, 6, 3), np.uint8))
    K = Intrinsics(300.0, 300.0, 2.5, 1.5, 6, 4, source="guess:hfov60")
    out = match_depth_to_K(r, K)
    np.testing.assert_allclose(out.depth, 3.0)
    assert out.focal_px == 300.0
    assert "200" in out.note and "300" in out.note
    assert r.focal_px == 200.0  # original untouched


def test_match_depth_to_K_leaves_other_kinds_with_note():
    rel = DepthResult(np.ones((4, 6), np.float32), "relative_inverse", "m", None, "cpu", 1.0)
    out = match_depth_to_K(rel, Intrinsics(300.0, 300.0, 2.5, 1.5, 6, 4))
    np.testing.assert_array_equal(out.depth, rel.depth)
    assert "not rescaled" in out.note
    met = dataclasses.replace(rel, kind="metric_Z")
    out = match_depth_to_K(met, Intrinsics(300.0, 300.0, 2.5, 1.5, 6, 4))
    assert "not rescaled" in out.note and out.focal_px is None


# --- depth model selection and cache ------------------------------------------------

def test_load_missing_model_raises_without_download(monkeypatch):
    from wrap3d.depth import ALLOW_DOWNLOAD_ENV, DepthModel
    missing = "wrap3d-test/no-such-depth-model"
    monkeypatch.setitem(depth_mod.MODEL_IDS, "dav2_rel_small", missing)
    monkeypatch.delenv(ALLOW_DOWNLOAD_ENV, raising=False)
    with pytest.raises(RuntimeError, match="not in the local Hugging Face cache") as e:
        DepthModel.load("dav2_rel_small", device="cpu")
    assert missing in str(e.value) and "approval" in str(e.value)

def test_resolve_depth_model(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    assert clip.meta["scene_type"] == "indoor"
    assert resolve_depth_model(clip, "dav2_metric") == "dav2_metric_indoor_small"
    outdoor = dataclasses.replace(clip, meta={**clip.meta, "scene_type": "outdoor"})
    assert resolve_depth_model(outdoor, "dav2_metric") == "dav2_metric_outdoor_small"
    assert resolve_depth_model(clip, "depthpro") == "depthpro"
    assert resolve_depth_model(clip, "dav2_rel_small") == "dav2_rel_small"
    with pytest.raises(ValueError, match="depth source"):
        resolve_depth_model(clip, "midas")
    bad = dataclasses.replace(clip, meta={})
    with pytest.raises(ValueError, match="scene_type"):
        resolve_depth_model(bad, "dav2_metric")


def test_cached_depth_roundtrip_and_hit(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    fake = FakeDepthPro()
    r1 = cached_depth(clip, "depthpro", t=3, cache_root=tmp_path, model=fake)
    path = tmp_path / clip.id.replace("/", "__") / "depthpro" / "3.npz"
    assert path.exists()
    r2 = cached_depth(clip, "depthpro", t=3, cache_root=tmp_path, model=fake)
    assert fake.calls == 1
    np.testing.assert_array_equal(r1.depth, r2.depth)
    assert r2.depth.dtype == np.float32 and r2.depth.shape == clip.frame(3).shape[:2]
    for f in ("kind", "model_id", "focal_px", "device", "ms", "fov_deg", "dtype"):
        assert getattr(r2, f) == getattr(r1, f), f
    with pytest.raises(ValueError, match="model"):
        cached_depth(clip, "dav2_rel_small", t=0, cache_root=tmp_path, model=fake)


def test_cached_depth_recomputes_when_frame_changed(tiny_scene, tmp_path, caplog):
    clip = tiny_scene("cylinder", "turntable")
    fake = FakeDepthPro()
    cached_depth(clip, "depthpro", t=0, cache_root=tmp_path, model=fake)
    frames = list(clip.frames)
    frames[0] = 255 - np.asarray(frames[0])
    changed = dataclasses.replace(clip, frames=frames)
    with caplog.at_level(logging.WARNING, logger="wrap3d.depth"):
        cached_depth(changed, "depthpro", t=0, cache_root=tmp_path, model=fake)
    assert fake.calls == 2
    assert "frame" in caplog.text and "changed" in caplog.text


# --- intrinsics ----------------------------------------------------------------------

def test_resolve_guess_logs_source(tiny_scene, caplog):
    clip = _no_K(tiny_scene("cylinder", "turntable"))
    with caplog.at_level(logging.INFO, logger="wrap3d.intrinsics"):
        K = resolve_intrinsics(clip, "guess")
    h, w = clip.frame(0).shape[:2]
    assert K.source == "guess:hfov60"
    assert (K.width, K.height) == (w, h)
    assert K.fx == pytest.approx((w / 2) / math.tan(math.radians(30)))
    assert "guess:hfov60" in caplog.text and clip.id in caplog.text


def test_resolve_dataset(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    assert resolve_intrinsics(clip, "dataset") == clip.K
    with pytest.raises(ValueError, match="no dataset K"):
        resolve_intrinsics(_no_K(clip), "dataset")
    with pytest.raises(ValueError, match="mode"):
        resolve_intrinsics(clip, "calibrated")


def test_resolve_perturb(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    K = resolve_intrinsics(clip, "dataset", perturb=1.2)
    assert K.fx == pytest.approx(1.2 * clip.K.fx) and K.cx == clip.K.cx
    assert K.source == "dataset+perturb×1.2"
    with pytest.raises(ValueError):
        resolve_intrinsics(clip, "dataset", perturb=0.0)


def test_estimate_from_first_frame_caches(tiny_scene, tmp_path):
    clip = _no_K(tiny_scene("cylinder", "turntable"))
    fake = FakeDepthPro(focal=210.0)
    K = estimate_from_first_frame(clip, cache_dir=tmp_path / "intr", model=fake,
                                  depth_cache_root=tmp_path / "depth")
    h, w = clip.frame(0).shape[:2]
    assert K.source == "estimated:depthpro@frame0"
    assert K.fx == K.fy == 210.0
    assert (K.cx, K.cy, K.width, K.height) == ((w - 1) / 2, (h - 1) / 2, w, h)
    assert (tmp_path / "intr" / f"{clip.id.replace('/', '__')}.json").exists()
    assert (tmp_path / "depth" / clip.id.replace("/", "__") / "depthpro" / "0.npz").exists()
    again = estimate_from_first_frame(clip, cache_dir=tmp_path / "intr", model=fake,
                                      depth_cache_root=tmp_path / "depth")
    assert again == K and fake.calls == 1


def test_resolve_estimated_on_clip_without_K(tiny_scene, tmp_path, monkeypatch):
    clip = _no_K(tiny_scene("cylinder", "turntable"))
    monkeypatch.setattr(intr_mod, "INTRINSICS_CACHE", tmp_path / "intr")
    monkeypatch.setattr(depth_mod, "DEPTH_CACHE", tmp_path / "depth")
    estimate_from_first_frame(clip, model=FakeDepthPro(focal=190.0))  # populate the cache
    K = resolve_intrinsics(clip, "estimated", perturb=0.8)
    assert K.fx == pytest.approx(152.0)
    assert K.source == "estimated:depthpro@frame0+perturb×0.8"


def test_estimate_rejects_non_finite_focal(tiny_scene, tmp_path):
    clip = _no_K(tiny_scene("cylinder", "turntable"))
    with pytest.raises(ValueError, match="focal"):
        estimate_from_first_frame(clip, cache_dir=tmp_path / "i", model=FakeDepthPro(math.nan),
                                  depth_cache_root=tmp_path / "d")


def _render_board(renderer, mesh, tex, K, T):
    out = renderer.render(mesh, T, K, attributes=["uv_mesh"])
    img = np.full((K.height, K.width, 3), 255, np.uint8)
    col = (lookup(tex, out.attrs["uv_mesh"]) * 255).astype(np.uint8)
    img[out.hit] = col[out.hit]
    return img


def test_calibrate_recovers_K():
    K = Intrinsics(600.0, 600.0, 319.5, 239.5, 640, 480, source="dataset")
    # 8 x 6 squares of 5 cm: uv_mesh = (x, y) / width, one texture tile = 8 squares
    mesh = make_plane(0.40, 0.30, 8)
    tex = checkerboard(512, 8)
    renderer = Open3DRaycastRenderer()
    rng = np.random.default_rng(0)
    images = []
    for _ in range(12):
        rx, ry = rng.uniform(-35, 35, 2)
        rz = rng.uniform(-20, 20)
        R = cv2.Rodrigues(np.radians([rx, ry, rz]))[0] @ np.diag([1.0, -1.0, -1.0])
        t = [rng.uniform(-0.05, 0.05), rng.uniform(-0.04, 0.04), rng.uniform(0.6, 0.8)]
        images.append(_render_board(renderer, mesh, tex, K, make_pose(R, t)))
    est = calibrate_checkerboard(images, pattern=(7, 5), square=0.05, camera="synthetic")
    assert est.source == "calibrated:synthetic"
    assert (est.width, est.height) == (640, 480)
    assert abs(est.fx - 600) / 600 < 0.01
    assert abs(est.fy - 600) / 600 < 0.01
    assert abs(est.cx - 319.5) < 5 and abs(est.cy - 239.5) < 5
    assert "views=12/12" in est.note


def test_calibrate_too_few_views_raises():
    blank = [np.full((480, 640, 3), 255, np.uint8)] * 4
    with pytest.raises(ValueError, match="views"):
        calibrate_checkerboard(blank, pattern=(7, 5), square=0.05, camera="none")


# --- real models (download once into the HF cache; --runslow) ------------------------

def _frame_480p():
    img = cv2.imread(str(SAMPLE_IMAGE), cv2.IMREAD_COLOR)
    assert img is not None, SAMPLE_IMAGE
    return cv2.cvtColor(cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB)


def _peak_bytes(device: str) -> int:
    import torch
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    mps = torch.mps.driver_allocated_memory() if device == "mps" else 0
    return max(rss, mps)


@pytest.mark.slow
def test_depthpro_mps_fp16(capsys):
    from wrap3d.depth import DepthModel
    m = DepthModel.load("depthpro")
    rgb = _frame_480p()
    m.predict(rgb)  # warm-up
    r = m.predict(rgb)
    peak = _peak_bytes(r.device)
    with capsys.disabled():
        print(f"\n[depthpro] device={r.device} dtype={r.dtype} ms={r.ms:.0f} "
              f"focal_px={r.focal_px:.1f} fov={r.fov_deg:.1f} peak_GB={peak / 1e9:.2f}")
    assert r.kind == "metric_Z"
    assert r.model_id == "apple/DepthPro-hf"
    assert r.depth.shape == (480, 640) and r.depth.dtype == np.float32
    assert r.focal_px is not None and math.isfinite(r.focal_px) and r.focal_px > 0
    assert r.fov_deg is not None and 10 < r.fov_deg < 170
    assert np.isfinite(r.depth).mean() > 0.99 and np.nanmedian(r.depth) > 0
    assert peak < 18e9


@pytest.mark.slow
def test_depthpro_depth_proportional_to_focal():
    import torch
    from transformers.models.depth_pro.image_processing_depth_pro import DepthProImageProcessor
    from transformers.models.depth_pro.modeling_depth_pro import DepthProDepthEstimatorOutput

    src = inspect.getsource(DepthProImageProcessor.post_process_depth_estimation)
    # inverse depth is multiplied by width / focal, then inverted: Z = focal / (width * inv)
    assert "focal_length = 0.5 * width / torch.tan(0.5 * torch.deg2rad(fov_value))" in src
    assert "depth = depth * width / focal_length" in src
    assert "depth = 1.0 / torch.clamp(depth" in src

    proc = DepthProImageProcessor()
    inv = torch.rand(1, 24, 24) * 0.5 + 0.1
    res = {}
    for fov in (40.0, 60.0):
        out = DepthProDepthEstimatorOutput(predicted_depth=inv, field_of_view=torch.tensor([fov]))
        r = proc.post_process_depth_estimation(out, target_sizes=[(24, 32)])[0]
        res[fov] = (float(r["focal_length"]), r["predicted_depth"].numpy())
    (f1, z1), (f2, z2) = res[40.0], res[60.0]
    np.testing.assert_allclose(z2 / z1, f2 / f1, rtol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("name,kind", [("dav2_rel_small", "relative_inverse"),
                                       ("dav2_metric_indoor_small", "metric_Z"),
                                       ("dav2_metric_outdoor_small", "metric_Z")])
def test_dav2_metric_ids_load(name, kind, capsys):
    from wrap3d.depth import MODEL_IDS, DepthModel
    m = DepthModel.load(name)
    rgb = _frame_480p()
    m.predict(rgb)  # warm-up
    r = m.predict(rgb)
    with capsys.disabled():
        print(f"\n[{name}] device={r.device} dtype={r.dtype} ms={r.ms:.0f} "
              f"median={np.nanmedian(r.depth):.3f}")
    assert r.model_id == MODEL_IDS[name]
    assert r.kind == kind
    assert r.focal_px is None
    assert r.depth.shape == (480, 640) and np.isfinite(r.depth).mean() > 0.99
    if kind == "metric_Z":
        assert 0 < np.nanmedian(r.depth) < (20 if "indoor" in name else 80)
