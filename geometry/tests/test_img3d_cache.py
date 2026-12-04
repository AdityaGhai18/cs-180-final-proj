"""Reader of the image-to-3D pre-pass cache (Exp 10 Task X1): load, decimate, fail loudly."""
import json
from pathlib import Path

import numpy as np
import pytest

from wrap3d.img3d_cache import (CACHE_ROOT_IMG3D, PREDICTED_MAX_FACES, BuildFailure, Prediction,
                                cache_dir, load_prediction)
from wrap3d.mesh import Mesh

MODEL, CLIP, SRC = "sam3d", "synthetic/asymmetric_turn_return_seed0", "gt"


def _grid(n: int):
    """Flat n x n vertex grid: 2 (n-1)^2 faces, so decimation has something to merge."""
    xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    v = np.stack([xs.ravel(), ys.ravel(), 0.1 * np.sin(5 * xs.ravel())], -1).astype(np.float32)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    f = np.concatenate([np.stack([a, b, c], -1), np.stack([b, d, c], -1)]).astype(np.int32)
    return v, f


def _write(root: Path, n=6, pose=None, meta=None, error=None, vertices=None, faces=None):
    d = cache_dir(MODEL, CLIP, SRC, root)
    d.mkdir(parents=True, exist_ok=True)
    v, f = _grid(n)
    np.savez(d / "mesh.npz", vertices=v if vertices is None else vertices,
             faces=f if faces is None else faces)
    (d / "meta.json").write_text(json.dumps(meta if meta is not None else
                                            {"model": MODEL, "finished_at": "2026-12-04T10:00:00+00:00"}))
    if pose is not None:
        (d / "pose.json").write_text(json.dumps(pose))
    if error is not None:
        (d / "error.json").write_text(json.dumps(error))
    return d


def test_layout_and_defaults():
    assert CACHE_ROOT_IMG3D.name == "img3d" and CACHE_ROOT_IMG3D.parent.name == "cache"
    assert PREDICTED_MAX_FACES == 50_000
    d = cache_dir(MODEL, CLIP, SRC, Path("/r"))
    assert d == Path("/r/sam3d/synthetic__asymmetric_turn_return_seed0/gt")


def test_load_complete_prediction(tmp_path):
    _write(tmp_path, n=6)
    p = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(p, Prediction) and isinstance(p.mesh, Mesh)
    assert p.n_faces_raw == 50 and len(p.mesh.faces) == 50 and not p.decimated
    assert p.pose is None and p.pose_convention is None
    assert p.meta["model"] == MODEL


def test_decimates_above_budget(tmp_path):
    _write(tmp_path, n=30)                      # 2 * 29^2 = 1682 faces
    p = load_prediction(MODEL, CLIP, SRC, root=tmp_path, max_faces=300)
    assert isinstance(p, Prediction)
    assert p.decimated and p.n_faces_raw == 1682
    assert 0 < len(p.mesh.faces) <= 300
    assert np.isfinite(p.mesh.vertices).all()
    assert p.mesh.faces.max() < len(p.mesh.vertices)


def test_missing_cache_is_build_failure(tmp_path):
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(r, BuildFailure) and r.reason == "failed (build)"
    assert r.detail["cause"] == "missing_cache"


def test_partial_cache_is_build_failure(tmp_path):
    d = _write(tmp_path)
    (d / "meta.json").unlink()
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(r, BuildFailure) and r.detail["cause"] == "missing_cache"


def test_error_json_is_build_failure(tmp_path):
    d = cache_dir(MODEL, CLIP, SRC, tmp_path)
    d.mkdir(parents=True)
    (d / "error.json").write_text(json.dumps({"error": "CUDA OOM", "at": "2026-12-04T10:00:00+00:00"}))
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(r, BuildFailure) and r.reason == "failed (build)"
    assert r.detail["cause"] == "error_json" and "CUDA OOM" in json.dumps(r.detail)


def test_error_after_finished_cache_is_failure(tmp_path):
    _write(tmp_path, error={"error": "rerun died", "at": "2026-12-04T11:00:00+00:00"})
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(r, BuildFailure) and r.detail["cause"] == "error_json"
    assert "rerun died" in json.dumps(r.detail)


def test_cache_finished_after_error_wins(tmp_path):
    _write(tmp_path, error={"error": "old failure", "at": "2026-12-04T09:00:00Z"})
    assert isinstance(load_prediction(MODEL, CLIP, SRC, root=tmp_path), Prediction)


def test_error_with_unreadable_timestamp_is_failure(tmp_path):
    _write(tmp_path, error={"error": "x"})
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(r, BuildFailure) and r.detail["cause"] == "error_json"


def test_nonfinite_or_empty_mesh_is_build_failure(tmp_path):
    v, f = _grid(5)
    v[3, 1] = np.nan
    _write(tmp_path / "a", vertices=v)
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path / "a")
    assert isinstance(r, BuildFailure) and r.detail["cause"] == "nonfinite_mesh"
    _write(tmp_path / "b", faces=np.zeros((0, 3), np.int32))
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path / "b")
    assert isinstance(r, BuildFailure) and r.detail["cause"] == "empty_mesh"
    _write(tmp_path / "c", vertices=np.zeros((0, 3), np.float32), faces=np.zeros((0, 3), np.int32))
    assert load_prediction(MODEL, CLIP, SRC, root=tmp_path / "c").detail["cause"] == "empty_mesh"


def test_out_of_range_faces_are_build_failure(tmp_path):
    v, f = _grid(4)
    f[0, 0] = 10_000
    _write(tmp_path, faces=f)
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(r, BuildFailure) and r.detail["cause"] == "bad_mesh"


def _rz(deg):
    a = np.deg2rad(deg)
    return [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]


def test_pose_json_becomes_similarity(tmp_path):
    _write(tmp_path, pose={"R": _rz(30), "t": [1, 2, 3], "s": 2.5, "convention": "pytorch3d"})
    p = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(p, Prediction) and p.pose.shape == (4, 4)
    A = p.pose[:3, :3]
    assert np.linalg.det(A) > 0
    assert np.isclose(np.cbrt(np.linalg.det(A)), 2.5)
    assert np.allclose(A, 2.5 * np.array(_rz(30)))
    assert np.allclose(p.pose[:3, 3], [1, 2, 3]) and np.allclose(p.pose[3], [0, 0, 0, 1])
    assert p.pose_convention == "pytorch3d"


@pytest.mark.parametrize("pose", [
    {"R": [[1, 0, 0], [0, 1, 0], [0, 0, -1]], "t": [0, 0, 0], "s": 1.0},      # reflection
    {"R": [[2, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 0], "s": 1.0},       # not orthonormal
    {"R": _rz(10), "t": [0, 0, 0], "s": 0.0},
    {"R": _rz(10), "t": [0, 0, 0], "s": -1.0},
    {"R": _rz(10), "t": [0, 0, float("nan")], "s": 1.0},
    {"R": _rz(10), "t": [0, 0, 0]},                                           # no scale
    {"R": [[1, 0], [0, 1]], "t": [0, 0, 0], "s": 1.0},
])
def test_bad_pose_is_build_failure(tmp_path, pose):
    _write(tmp_path, pose=pose)
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(r, BuildFailure) and r.reason == "failed (build)"
    assert r.detail["cause"] == "bad_pose" and r.detail["reason"]


def test_unreadable_files_are_build_failure(tmp_path):
    d = _write(tmp_path)
    (d / "mesh.npz").write_bytes(b"not an npz")
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(r, BuildFailure) and r.detail["cause"] == "unreadable_cache"


# --- Exp 10 matrix row and export helper -------------------------------------------------

def test_exp10_matrix_row():
    from wrap3d.data.davis import davis_clip_id
    from wrap3d.data.davis_targets import DAVIS_TARGETS
    from wrap3d.data.ycbv import YCBV_SELECTION
    from wrap3d.runner.matrix import EVAL_MATRIX
    want_syn = {f"synthetic/{n}_seed{k}" for n in ("asymmetric_turn_away_return_long",
                                                    "asymmetric_turn_return") for k in (0, 1)}
    want_ycbv = {f"ycbv/{p['scene']:06d}_{p['obj']:06d}@{p['frame_range'][0]}-{p['frame_range'][1]}"
                 for p in YCBV_SELECTION}
    want_davis = {davis_clip_id("car-roundabout", i) for i, _ in DAVIS_TARGETS["car-roundabout"]}
    specs = EVAL_MATRIX["exp10"]
    assert {s.clip_id for s in specs} == want_syn | want_ycbv | want_davis
    assert len(specs) == len({s.clip_id for s in specs})
    for s in specs:
        want = ["gt", "edgetam_cached"] if s.clip_id in want_davis else ["gt"]
        assert list(s.mask_sources) == want, s.clip_id


def test_export_writes_files_and_manifest(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "export_exp10", Path(__file__).resolve().parents[1] / "scripts" / "img3d" / "export_exp10.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from wrap3d.camera import Intrinsics
    K = Intrinsics(100., 101., 8., 6., 16, 12, source="dataset")
    frame = np.random.default_rng(0).integers(0, 255, (12, 16, 3), dtype=np.uint8)
    mask = np.zeros((12, 16), bool)
    mask[3:9, 4:12] = True
    depth = np.full((12, 16), 2.0)
    depth[0, 0] = np.nan
    out = mod.export_dir("davis/x#1", "gt", tmp_path)
    assert out == tmp_path / "davis__x#1" / "gt"
    mod.write_export(out, "davis/x#1", "gt", frame, mask, depth, K, {"depth_note": "n"})
    import cv2
    assert np.array_equal(cv2.cvtColor(cv2.imread(str(out / "frame0.png")), cv2.COLOR_BGR2RGB), frame)
    assert np.array_equal(cv2.imread(str(out / "mask0.png"), 0) > 0, mask)
    assert set(np.unique(cv2.imread(str(out / "mask0.png"), 0))) == {0, 255}
    d = np.load(out / "depth0.npy")
    assert d.dtype == np.float32 and np.isnan(d[0, 0]) and d[5, 5] == 2.0
    man = json.loads((out / "manifest.json").read_text())
    assert man["size"] == [12, 16] and man["mask_source"] == "gt" and man["K"]["fx"] == 100.
    assert set(man["sha256"]) == {"frame0.png", "mask0.png", "depth0.npy"}
    assert man["depth"]["depth_note"] == "n"
    with pytest.raises(ValueError):
        mod.write_export(out, "c", "gt", frame, np.zeros_like(mask), depth, K, {})
    nan_depth = np.full((12, 16), np.nan)
    nan_depth[0, 0] = 2.0                       # finite, but outside the mask
    with pytest.raises(ValueError, match="no finite positive depth"):
        mod.write_export(tmp_path / "nan", "c", "gt", frame, mask, nan_depth, K, {})
    with pytest.raises(ValueError, match="no finite positive depth"):
        mod.write_export(tmp_path / "neg", "c", "gt", frame, mask, np.full((12, 16), -1.0), K, {})


def test_pose_available_without_pose_json_is_build_failure(tmp_path):
    _write(tmp_path, meta={"model": MODEL, "pose_available": True,
                           "finished_at": "2026-12-04T10:00:00+00:00"})
    r = load_prediction(MODEL, CLIP, SRC, root=tmp_path)
    assert isinstance(r, BuildFailure) and r.reason == "failed (build)"
    assert r.detail["cause"] == "pose_missing"
    _write(tmp_path, meta={"model": MODEL, "pose_available": False,
                           "finished_at": "2026-12-04T10:00:00+00:00"})
    assert isinstance(load_prediction(MODEL, CLIP, SRC, root=tmp_path), Prediction)
