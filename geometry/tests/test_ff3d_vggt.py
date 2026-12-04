"""Experiment 9 VGGT (Task G2): chunk alignment in the main environment (``wrap3d.ff3d_align``,
ruling Q10), the pure parts of the VGGT pre-pass script (chunk plan, input geometry, per-frame
records, chunked attention), and the MASt3R-SLAM status record."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from wrap3d import ff3d_align
from wrap3d.ff3d_align import (alignment_info, apply_similarity, fit_chunk_similarity,
                               load_cam2world, similarity_matrix, split_similarity)
from wrap3d.prepass import PrepassCache, PrepassWriter

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "ff3d"
CLIP = "synthetic/two_chunks"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def vggt():
    return _load("prepass_vggt")


# --- synthetic trajectories ------------------------------------------------------------------

def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _pose(R, c):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, c
    return T


def _trajectory(kind, n):
    """Global cam2world poses with frame 0 the identity."""
    poses = []
    for t in range(n):
        R = _rot([0.2, 1.0, 0.1], 2.0 * t) if t else np.eye(3)
        if kind == "spiral":                      # well-spread, non-collinear centres
            c = np.array([math.cos(1.0 * t) - 1, math.sin(1.0 * t), 0.1 * t])
        elif kind == "line":                      # collinear centres
            c = np.array([0.2 * t, 0.0, 0.0])
        elif kind == "static":                    # a panning camera: no centre motion
            c = np.zeros(3)
        else:
            raise ValueError(kind)
        poses.append(_pose(R, c))
    return poses


def _chunk_windows(n, size, overlap):
    out, s = [], 0
    while True:
        e = min(s + size, n)
        out.append((s, e))
        if e == n:
            return out
        s = e - overlap


def _write_vggt_cache(root, poses, depth, size=24, overlap=4, scales=(1.0, 0.5, 2.0, 1.3),
                      noise=0.0, drop=(), drop_chunk=None, seed=0):
    """A VGGT-format cache: each chunk's poses in its own world (its first frame's camera) and
    scale; chunk c relates to the global world by a known similarity. Returns the true
    chunk -> global similarities."""
    rng = np.random.default_rng(seed)
    n = len(poses)
    windows = _chunk_windows(n, size, overlap)
    truth = []
    for c, (s0, _) in enumerate(windows):
        G = similarity_matrix(1.0 / scales[c % len(scales)] if c else 1.0, poses[s0][:3, :3],
                              poses[s0][:3, 3])           # chunk world -> global world
        truth.append(G)
    per_frame = {t: ([], [], []) for t in range(n)}
    for c, (s0, e0) in enumerate(windows):
        if c == drop_chunk:
            continue
        Ginv = np.linalg.inv(truth[c])
        sc = float(np.cbrt(np.linalg.det(truth[c][:3, :3])))
        for t in range(s0, e0):
            T = apply_similarity(Ginv, poses[t])
            if noise:
                T[:3, 3] += rng.normal(0, noise, 3)
            per_frame[t][0].append(c)
            per_frame[t][1].append(T.astype(np.float32))
            per_frame[t][2].append(depth[t] / sc)
    meta = {"clip_id": CLIP, "variant": "full", "input_mode": "full", "mask_source": None,
            "n_frames_expected": n, "chunking": {"size": size, "overlap": overlap},
            "chunks": [{"index": c, "start": s0, "end": e0} for c, (s0, e0) in enumerate(windows)],
            "finished": "now", "runnable": True}
    w = PrepassWriter("ff3d/vggt", CLIP, "full", meta, root=root)
    for t in range(n):
        ids, Ts, ds = per_frame[t]
        if t in drop or not ids:
            continue
        w.write_frame(t, 10.0, chunk_ids=np.asarray(ids, np.int32),
                      cam2world_in_chunk=np.stack(Ts),
                      depth_median_in_chunk=np.asarray(ds, np.float32))
    w.finish(1.0)
    return PrepassCache("ff3d/vggt", CLIP, "full", root=root), truth


def _assert_poses(got, poses, atol=1e-5, frames=None):
    frames = range(len(poses)) if frames is None else frames
    assert sorted(got) == sorted(frames)
    for t in frames:
        np.testing.assert_allclose(got[t], poses[t], atol=atol, err_msg=f"frame {t}")


# --- fit_chunk_similarity --------------------------------------------------------------------

def test_fit_recovers_a_known_similarity_with_umeyama():
    poses = _trajectory("spiral", 8)
    S = similarity_matrix(2.5, _rot([1, 2, 3], 40), [0.3, -1.0, 2.0])   # next -> prev
    nxt = [apply_similarity(np.linalg.inv(S), T) for T in poses[:4]]
    fit = fit_chunk_similarity(poses[:4], nxt, [4.0] * 4, [1.6] * 4)
    assert fit["fit"] == "umeyama" and fit["planarity"] >= ff3d_align.MIN_PLANARITY
    np.testing.assert_allclose(fit["S"], S, atol=1e-9)
    assert fit["scale"] == pytest.approx(2.5) and fit["residual_rms"] < 1e-9
    assert fit["rot_disagreement_deg_max"] < 1e-5 and fit["scale_depth_ratio"] == pytest.approx(2.5)


def test_fit_collinear_centres_takes_rotation_from_poses():
    poses = _trajectory("line", 8)
    S = similarity_matrix(0.7, _rot([0, 0, 1], 25), [1.0, 0.0, 0.5])
    nxt = [apply_similarity(np.linalg.inv(S), T) for T in poses[3:7]]
    fit = fit_chunk_similarity(poses[3:7], nxt, [2.0] * 4, [2.0 / 0.7] * 4)
    assert fit["fit"] == "pose_rotation" and fit["scale_from"] == "centres"
    assert fit["planarity"] < 1e-6
    np.testing.assert_allclose(fit["S"], S, atol=1e-9)


def test_fit_static_camera_takes_scale_from_depth():
    poses = _trajectory("static", 8)
    S = similarity_matrix(1.8, _rot([0, 1, 0], -10), [0.0, 0.0, 0.0])
    nxt = [apply_similarity(np.linalg.inv(S), T) for T in poses[4:8]]
    fit = fit_chunk_similarity(poses[4:8], nxt, [3.6] * 4, [2.0] * 4)
    assert fit["fit"] == "pose_rotation" and fit["scale_from"] == "depth_ratio"
    np.testing.assert_allclose(fit["S"], S, atol=1e-9)
    assert "scale from the median-depth ratio" in fit["reason"]          # every fallback says why
    # No depth and no centre motion: the scale is undetermined, never guessed.
    no_depth = fit_chunk_similarity(poses[4:8], nxt)
    assert no_depth["scale_from"] == "undetermined" and no_depth["scale"] is None
    assert no_depth["S"] is None and no_depth["residual_rms"] is None
    assert no_depth["reason"].startswith("scale undetermined")
    assert "no depth" in no_depth["reason"]
    with pytest.raises(ValueError):
        fit_chunk_similarity([], [])


def test_fit_rejects_umeyama_that_disagrees_with_the_poses():
    """Centres say one rotation, the overlap frames' own rotations another (as on real VGGT
    output when centres move by little more than their noise): the poses win."""
    poses = _trajectory("spiral", 8)
    S = similarity_matrix(1.5, _rot([0, 1, 0], 20), [0.1, 0.0, 0.0])
    S_rot = similarity_matrix(1.5, _rot([0, 1, 0], 50), [0.1, 0.0, 0.0])
    nxt = []
    for T in poses[:4]:
        a, b = apply_similarity(np.linalg.inv(S), T), apply_similarity(np.linalg.inv(S_rot), T)
        a[:3, :3] = b[:3, :3]                    # centres from S, rotations from S_rot
        nxt.append(a)
    fit = fit_chunk_similarity(poses[:4], nxt, [4.0] * 4, [4.0 / 1.5] * 4)
    assert fit["umeyama_tried"] and fit["umeyama_rejected"] and fit["fit"] == "pose_rotation"
    assert fit["rot_umeyama_vs_poses_deg"] == pytest.approx(30.0, abs=1e-6)
    assert "rejected" in fit["reason"]
    np.testing.assert_allclose(split_similarity(fit["S"])[1], _rot([0, 1, 0], 50), atol=1e-9)
    # The distrusted centres do not set the scale either: the depth ratio does.
    assert fit["scale_from"] == "depth_ratio" and fit["scale"] == pytest.approx(1.5)
    assert "not the rejected centres" in fit["reason"]
    # Rejected, and no depth to replace the centres' scale: undetermined.
    bare = fit_chunk_similarity(poses[:4], nxt)
    assert bare["umeyama_rejected"] and bare["S"] is None and bare["scale_from"] == "undetermined"
    assert bare["reason"].startswith("scale undetermined") and "rejected" in bare["reason"]


def test_fit_small_baseline_takes_scale_from_depth():
    """Planar centres that move by under 5% of the depth: scale from the depth ratio."""
    poses = [_pose(T[:3, :3], T[:3, 3] * 1e-3) for T in _trajectory("spiral", 8)]
    S = similarity_matrix(0.8, _rot([1, 0, 0], 10), [0.0, 0.2, 0.0])
    nxt = [apply_similarity(np.linalg.inv(S), T) for T in poses[:4]]
    fit = fit_chunk_similarity(poses[:4], nxt, [4.0] * 4, [5.0] * 4)
    assert not fit["umeyama_tried"] and fit["fit"] == "pose_rotation"
    assert fit["scale_from"] == "depth_ratio" and fit["scale"] == pytest.approx(0.8)
    assert fit["baseline_rel"] < ff3d_align.MIN_BASELINE_REL
    assert "median-depth ratio" in fit["reason"]


def test_apply_similarity_keeps_poses_rigid():
    S = similarity_matrix(3.0, _rot([1, 0, 0], 30), [1, 2, 3])
    T = _pose(_rot([0, 1, 0], 20), [0.5, 0.0, 1.0])
    out = apply_similarity(S, T)
    np.testing.assert_allclose(out[:3, :3] @ out[:3, :3].T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(out[:3, 3], (S @ np.r_[T[:3, 3], 1])[:3])


# --- load_cam2world on caches ----------------------------------------------------------------

def test_two_chunks_with_a_known_similarity(tmp_path):
    """The synthetic two-chunk case: chunk 1 (frames 20..43) is in its own world (frame 20's
    camera) at half the scale; chaining recovers the global poses."""
    poses = _trajectory("spiral", 44)
    cache, truth = _write_vggt_cache(tmp_path, poses, depth=[4.0] * 44)
    assert len(truth) == 2
    got = load_cam2world(cache)
    _assert_poses(got, poses)
    info = alignment_info(cache)
    json.dumps(info)                                          # plain JSON for run.json
    c0, c1 = info["chunks"]
    assert c0["fit"] == "reference" and c0["scale"] == 1.0
    assert c1["fit"] == "umeyama" and c1["aligned"] and c1["overlap_frames"] == [20, 21, 22, 23]
    assert c1["scale"] == pytest.approx(2.0) and c1["cum_scale"] == pytest.approx(2.0)
    assert c1["residual_rms"] < 1e-5
    assert info["frame_chunk"][23] == 0 and info["frame_chunk"][24] == 1
    assert info["n_frames_aligned"] == 44 and info["unaligned_frames"] == []
    assert info["chunking"] == {"size": 24, "overlap": 4}


@pytest.mark.parametrize("kind", ["spiral", "line", "static"])
def test_many_chunks_chain_for_every_trajectory(tmp_path, kind):
    poses = _trajectory(kind, 90)
    cache, truth = _write_vggt_cache(tmp_path, poses, depth=list(np.linspace(3, 5, 90)))
    assert len(truth) == 5
    _assert_poses(load_cam2world(cache), poses, atol=1e-4)
    info = alignment_info(cache)
    expect = "umeyama" if kind == "spiral" else "pose_rotation"
    assert all(r["fit"] == expect for r in info["chunks"][1:])
    cum = [r["cum_scale"] for r in info["chunks"]]
    np.testing.assert_allclose(cum, [1.0, 2.0, 0.5, 1 / 1.3, 1.0], rtol=1e-4)


def test_noisy_centres_report_a_residual(tmp_path):
    poses = _trajectory("spiral", 44)
    cache, _ = _write_vggt_cache(tmp_path, poses, depth=[4.0] * 44, noise=1e-3)
    got = load_cam2world(cache)
    assert max(np.abs(got[t][:3, 3] - poses[t][:3, 3]).max() for t in got) < 0.02
    c1 = alignment_info(cache)["chunks"][1]
    assert 0 < c1["residual_rms"] < 0.01 and c1["residual_rel_depth"] < 0.01


def test_missing_frames_are_absent_never_interpolated(tmp_path):
    poses = _trajectory("spiral", 44)
    cache, _ = _write_vggt_cache(tmp_path, poses, depth=[4.0] * 44, drop={5, 21, 30})
    got = load_cam2world(cache)
    assert 5 not in got and 21 not in got and 30 not in got
    _assert_poses(got, poses, frames=[t for t in range(44) if t not in {5, 21, 30}])
    assert alignment_info(cache)["chunks"][1]["overlap_frames"] == [20, 22, 23]


def test_a_missing_chunk_breaks_the_chain(tmp_path):
    poses = _trajectory("spiral", 90)
    cache, _ = _write_vggt_cache(tmp_path, poses, depth=[4.0] * 90, drop_chunk=2)
    got = load_cam2world(cache)
    # Chunks 0-1 cover 0..43; chunk 2 (40..63) is gone, so 3 and 4 cannot be chained.
    _assert_poses(got, poses, frames=range(44))
    info = alignment_info(cache)
    rows = {r["chunk"]: r for r in info["chunks"]}
    assert rows[2]["reason"] == "no frames" and not rows[2]["aligned"]
    assert rows[3]["reason"] == "chunk 2 not aligned"
    assert info["unaligned_frames"] == list(range(60, 90))       # 44..59 were only in chunk 2


def test_cut3r_poses_are_returned_unchanged(tmp_path):
    w = PrepassWriter("ff3d/cut3r", CLIP, "masked@gt",
                      {"n_frames_expected": 5, "input_mode": "masked", "mask_source": "gt"},
                      root=tmp_path)
    stored = {}
    for t in (0, 1, 3, 4):                                    # frame 2 missing
        T = _pose(_rot([0, 1, 0], 3.0 * t), [0.01 * t, 0, 0]).astype(np.float32)
        stored[t] = T
        w.write_frame(t, 5.0, cam2world=T)
    cache = PrepassCache("ff3d/cut3r", CLIP, "masked@gt", root=tmp_path)
    got = load_cam2world(cache)
    assert sorted(got) == [0, 1, 3, 4]
    for t in got:
        np.testing.assert_array_equal(got[t], stored[t])
    assert alignment_info(cache)["method"] == "stored"


def test_unknown_model_and_empty_cache(tmp_path):
    with pytest.raises(ValueError, match="no pose alignment"):
        load_cam2world(PrepassCache("densepose", CLIP, "default", root=tmp_path))
    empty = PrepassCache("ff3d/vggt", CLIP, "full", root=tmp_path)
    assert load_cam2world(empty) == {}
    assert alignment_info(empty)["n_frames_aligned"] == 0


# --- the VGGT pre-pass script: pure parts --------------------------------------------------------

def test_vggt_script_never_imports_wrap3d():
    src = (SCRIPTS / "prepass_vggt.py").read_text()
    assert "import wrap3d" not in src and "from wrap3d" not in src
    assert "variant_name" not in src and 'job["variant"]' in src
    assert 'os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]' not in src


def test_chunk_windows(vggt):
    assert vggt.chunk_windows(90) == [(0, 24), (20, 44), (40, 64), (60, 84), (80, 90)]
    assert vggt.chunk_windows(24) == [(0, 24)]
    assert vggt.chunk_windows(10) == [(0, 10)]
    assert vggt.chunk_windows(400)[-1] == (380, 400)
    assert vggt.chunk_windows(30, 12, 4) == [(0, 12), (8, 20), (16, 28), (24, 30)]
    for n in (1, 25, 44, 75, 300):
        w = vggt.chunk_windows(n)
        assert w[0][0] == 0 and w[-1][1] == n
        assert all(b[0] == a[1] - 4 for a, b in zip(w, w[1:]))
    with pytest.raises(ValueError):
        vggt.chunk_windows(0)
    with pytest.raises(ValueError):
        vggt.chunk_windows(10, 4, 4)


@pytest.mark.parametrize("w,h,model", [(640, 480, [518, 392]), (854, 480, [518, 294]),
                                       (256, 256, [518, 518]), (480, 640, [518, 518])])
def test_input_geometry_matches_the_repository_loader(vggt, w, h, model, tmp_path):
    g = vggt.input_geometry(w, h)
    assert g["model_size"] == model
    if h <= w:                                     # landscape or square: the whole frame is seen
        assert g["offset_xy"] == [0.0, 0.0]
        assert vggt.g1.view_mask(g).all()
    else:                                          # portrait: centre crop to 518 rows
        assert g["offset_xy"][1] > 0 and not vggt.g1.view_mask(g).all()
    # The repository's own arithmetic (load_and_preprocess_images, mode="crop").
    new_h = round(h * (518 / w) / 14) * 14
    assert g["resized_size"] == [518, new_h]


def test_frame0_depth_resampled_to_the_original_size(vggt):
    g = vggt.input_geometry(640, 480)
    ramp = np.repeat(np.arange(518, dtype=float)[None, :], 392, axis=0)
    out = vggt.g1.resample_to_original(ramp, g)
    assert out.shape == (480, 640) and np.isfinite(out).all()
    u = (np.arange(640) + 0.5) * 518 / 640 - 0.5
    np.testing.assert_allclose(out[0], np.clip(u, 0, 517), rtol=1e-6)


def test_extrinsic_to_cam2world(vggt):
    T = _pose(_rot([1, 2, 0], 30), [0.3, -0.2, 1.0])
    E = np.linalg.inv(T)[:3, :4][None]
    np.testing.assert_allclose(vggt.extrinsic_to_cam2world(E)[0], T, atol=1e-12)


def test_depth_median_confident(vggt):
    d = np.array([1.0, 2.0, 3.0, 100.0, np.nan])
    c = np.array([5.0, 5.0, 5.0, 1.0, 9.0])
    assert vggt.depth_median_confident(d, c) == 2.0
    assert math.isnan(vggt.depth_median_confident(np.full(3, np.nan), np.ones(3)))


def test_frame_records_keep_every_chunk(vggt):
    r = vggt.FrameRecords()
    r.add(21, 0, np.eye(4), np.eye(3), 2.0)
    r.add(21, 1, 2 * np.eye(4), np.eye(3), 1.0)
    a = r.arrays(21)
    assert a["chunk_ids"].tolist() == [0, 1] and a["cam2world_in_chunk"].shape == (2, 4, 4)
    assert a["depth_median_in_chunk"].tolist() == [2.0, 1.0]
    with pytest.raises(ValueError, match="chunk 0 after 1"):
        r.add(21, 0, np.eye(4), np.eye(3), 2.0)
    r.forget_before(22)
    assert 21 not in r.rows


def test_query_blocked_attention_is_exact(vggt):
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 4, 37, 8, generator=g) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v)
    for block_elems in (4 * 37 * 5, 4 * 37 * 36, 10 ** 9):      # blocks of 5, 36, all
        out = vggt.sdpa_query_blocks(q, k, v, block_elems)
        torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-5)
    proxy = vggt._BlockedF(4 * 37 * 5)
    torch.testing.assert_close(proxy.scaled_dot_product_attention(q, k, v), ref,
                               atol=1e-6, rtol=1e-5)
    assert proxy.softmax is F.softmax                          # everything else is torch's
    with pytest.raises(ValueError, match="inference only"):
        vggt.sdpa_query_blocks(q, k, v, dropout_p=0.1)


def test_is_oom(vggt):
    assert vggt.is_oom(RuntimeError("MPS backend out of memory (MPS allocated: 18 GB)"))
    assert not vggt.is_oom(RuntimeError("shape mismatch"))


# --- Runner.run with the model faked: cache files, OOM retry, and ff3d_align end to end ----------

def _fake_runner(vggt, poses, depth, oom_above=None, chunk_scales=(1.0, 0.5, 2.0, 1.3),
                 chunk0_scale=1.0):
    """The real ``Runner.run`` with ``infer_paths`` replaced: each chunk's poses are in its first
    frame's camera at a known scale, as VGGT's would be."""
    class Fake(vggt.Runner):
        def __init__(self):                        # no model
            self.device, self.dtype_name, self.attention = "cpu", "float16", "chunked"
            self.chunk_size, self.overlap = 24, 4
            self.warm, self.fallback_seen = set(), set()
            self.provenance = {"device": "cpu", "weights": "fake"}
            self.calls = []

        def infer_paths(self, paths):
            ts = [int(Path(p).stem) for p in paths]
            self.calls.append((ts[0], len(ts)))
            if oom_above is not None and len(ts) > oom_above:
                raise RuntimeError("MPS backend out of memory (fake)")
            scale = chunk_scales[(ts[0] // 20) % len(chunk_scales)] if ts[0] else chunk0_scale
            base = poses[ts[0]]
            G = similarity_matrix(1.0 / scale, base[:3, :3], base[:3, 3])
            c2w = np.stack([apply_similarity(np.linalg.inv(G), poses[t]) for t in ts])
            extr = np.stack([np.linalg.inv(T)[:3, :4] for T in c2w])
            K = np.array([[400.0, 0, 259], [0, 400.0, 196], [0, 0, 1]])
            d = np.stack([np.full((392, 518), depth[t] * scale) for t in ts])
            return {"extrinsic": extr, "intrinsic": np.stack([K] * len(ts)), "depth": d,
                    "conf": np.ones_like(d)}, 240.0
    return Fake()


def test_run_writes_chunks_that_align_back(vggt, tmp_path):
    poses = _trajectory("spiral", 50)
    runner = _fake_runner(vggt, poses, depth=[4.0] * 50)
    frames = [Path(f"{t:06d}.png") for t in range(50)]
    out = vggt.cache_dir(CLIP, "full", tmp_path)
    meta = {"model": vggt.MODEL_KEY, "clip_id": CLIP, "variant": "full", "input_mode": "full",
            "mask_source": None, "n_frames_expected": 50}
    summary = vggt.run_job(runner, frames, out, meta, vggt.input_geometry(640, 480),
                           log=lambda m: None)
    assert summary["n_chunks"] == 3 and summary["n_frames_written"] == 50
    assert runner.calls[0] == runner.calls[1] == (0, 24)        # one untimed warm-up per shape
    cache = PrepassCache("ff3d/vggt", CLIP, "full", root=tmp_path)
    assert cache.complete and cache.meta["label"] == "offline reference"
    assert cache.meta["chunking"] == {"size": 24, "overlap": 4}
    assert [c["start"] for c in cache.meta["chunks"]] == [0, 20, 40]
    # ms: each chunk's 240 ms over its new frames; the per-frame times sum to the compute.
    assert cache.ms(0) == pytest.approx(10.0) and cache.ms(30) == pytest.approx(12.0)
    assert sum(cache.recorded_ms()) == pytest.approx(3 * 240.0)
    z = cache.load(21)
    assert z["chunk_ids"].tolist() == [0, 1] and z["cam2world_in_chunk"].shape == (2, 4, 4)
    z0 = cache.load(0)
    assert z0["depth"].shape == (480, 640) and z0["depth_model"].shape == (392, 518)
    np.testing.assert_allclose(z0["depth"], 4.0)
    assert "depth" not in cache.load(1)
    _assert_poses(load_cam2world(cache), poses, atol=1e-4)
    assert [r["fit"] for r in alignment_info(cache)["chunks"]] == ["reference", "umeyama",
                                                                    "umeyama"]


def test_chained_translations_are_in_frame0_depth_units(vggt, tmp_path):
    """Chunk 0's own scale is not 1 (VGGT's units are arbitrary): the chained poses come out in
    chunk 0's units, the same units as frame 0's ``depth``, whatever the later chunks' scales."""
    k = 0.37                                            # chunk 0 units per true unit
    poses = _trajectory("spiral", 50)
    runner = _fake_runner(vggt, poses, depth=[4.0] * 50, chunk0_scale=k)
    frames = [Path(f"{t:06d}.png") for t in range(50)]
    vggt.run_job(runner, frames, vggt.cache_dir(CLIP, "full", tmp_path),
                 {"model": vggt.MODEL_KEY, "variant": "full"}, vggt.input_geometry(640, 480),
                 log=lambda m: None)
    cache = PrepassCache("ff3d/vggt", CLIP, "full", root=tmp_path)
    depth0 = cache.load(0)["depth"]
    np.testing.assert_allclose(depth0, 4.0 * k, rtol=1e-6)
    got = load_cam2world(cache)
    expect = [similarity_matrix(k, np.eye(3), np.zeros(3)) @ T for T in poses]  # scaled copies
    for T in expect:
        T[:3, :3] = T[:3, :3] / k
    _assert_poses(got, expect, atol=1e-4)
    # Translation over depth is unit-free and matches the truth.
    for t in (10, 30, 49):
        np.testing.assert_allclose(got[t][:3, 3] / float(np.nanmedian(depth0)),
                                   poses[t][:3, 3] / 4.0, atol=1e-5)
    rows = alignment_info(cache)["chunks"]
    assert [r["cum_scale"] for r in rows] == pytest.approx([1.0, k / 0.5, k / 2.0], rel=1e-4)


def test_undetermined_scale_breaks_the_chain(tmp_path):
    """A static camera with no usable depth: chunk 1's scale cannot be determined, so chunk 1 is
    unaligned (not given a guessed scale of 1) and every later chunk with it."""
    poses = _trajectory("static", 64)
    cache, _ = _write_vggt_cache(tmp_path, poses, depth=[float("nan")] * 64)
    got = load_cam2world(cache)
    _assert_poses(got, poses, frames=range(24))         # chunk 0 only
    info = alignment_info(cache)
    rows = {r["chunk"]: r for r in info["chunks"]}
    assert not rows[1]["aligned"] and rows[1]["reason"].startswith("scale undetermined")
    assert rows[1]["scale"] is None and rows[1]["scale_from"] == "undetermined"
    assert rows[2]["reason"] == "chunk 1 not aligned" and not rows[2]["aligned"]
    assert info["unaligned_frames"] == list(range(24, 64))


def test_run_retries_at_12_after_out_of_memory(vggt, tmp_path):
    poses = _trajectory("spiral", 30)
    runner = _fake_runner(vggt, poses, depth=[4.0] * 30, oom_above=12)
    frames = [Path(f"{t:06d}.png") for t in range(30)]
    out = vggt.cache_dir(CLIP, "full", tmp_path)
    logs = []
    vggt.run_job(runner, frames, out, {"model": vggt.MODEL_KEY, "variant": "full"},
                 vggt.input_geometry(640, 480), log=logs.append)
    cache = PrepassCache("ff3d/vggt", CLIP, "full", root=tmp_path)
    assert cache.complete and cache.meta["chunking"] == {"size": 12, "overlap": 4}
    assert cache.meta["oom_retry"]["from_chunk_size"] == 24 and "error" not in cache.meta
    assert any("rebuilding at 12" in m for m in logs)
    _assert_poses(load_cam2world(cache), poses, atol=1e-4)
    # Out of memory at 12 too: the job fails, recorded in its cache.
    runner = _fake_runner(vggt, poses, depth=[4.0] * 30, oom_above=4)
    with pytest.raises(vggt.ChunkOOM):
        vggt.run_job(runner, frames, out, {"model": vggt.MODEL_KEY, "variant": "full"},
                     vggt.input_geometry(640, 480), log=lambda m: None)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["out_of_memory"] is True and meta["error_stage"] == "run"


def test_main_sweep_with_the_model_faked(vggt, exp_tiny):
    mod, clip, root, run = exp_tiny
    assert run() == 0
    variants = sorted(p.name for p in (root / "ff3d" / "vggt" / clip.id.replace("/", "__")).iterdir())
    assert variants == ["full", "masked@gt"]                   # masked_blur skipped by default
    status = json.loads((root / "ff3d" / "vggt" / "_runnable.json").read_text())
    assert status["runnable"] is True and status["chunk_size_runnable"] == 24
    m = json.loads((root / "ff3d" / "vggt" / clip.id.replace("/", "__") / "masked@gt"
                    / "meta.json").read_text())
    assert m["model"] == "ff3d/vggt" and m["mask_source"] == "gt"
    assert m["chunking_requested"] == {"size": 24, "overlap": 4}
    assert 0 < m["frame0_mask_fraction_in_view"] <= 1
    # Current caches are skipped; --modes adds masked_blur.
    assert run() == 0 and mod._runs == []
    assert run("--modes", "masked_blur") == 0 and mod._runs == ["masked_blur@gt"]


@pytest.fixture
def exp_tiny(tiny_scene, tmp_path, monkeypatch):
    exp = _load("export_exp9")
    clip = tiny_scene("cylinder", "turntable")
    jobs = exp.export_clip(clip, ["gt"], root=tmp_path / "exports", log=lambda m: None)
    exp.write_jobs(jobs, tmp_path / "exports")
    mod = _load("prepass_vggt")
    mod._runs = []
    n = clip.n_frames
    poses = _trajectory("spiral", n)
    h, w = np.asarray(clip.frame(0)).shape[:2]
    geom = mod.input_geometry(w, h)

    class Fake(mod.Runner):
        def __init__(self, device, dtype, attention, chunk_size, overlap):
            self.device, self.dtype_name, self.attention = "cpu", dtype, attention
            self.chunk_size, self.overlap = chunk_size, overlap
            self.warm, self.fallback_seen = set(), set()
            self.provenance, self.load_s = {"device": device}, 0.0

        def smoke_check(self):
            return {"device_check": [], "chunk_size_runnable": self.chunk_size}

        def run(self, frames, out, meta, geom_, chunk_size, log=print):
            mod._runs.append(meta["variant"])
            return super().run(frames, out, meta, geom_, chunk_size, log)

        def infer_paths(self, paths):
            ts = [int(Path(p).stem) for p in paths]
            c2w = np.stack([np.linalg.inv(poses[ts[0]]) @ poses[t] for t in ts])
            ww, hh = geom["model_size"]
            d = np.full((len(ts), hh, ww), 2.0)
            return {"extrinsic": np.stack([np.linalg.inv(T)[:3, :4] for T in c2w]),
                    "intrinsic": np.stack([np.eye(3)] * len(ts)), "depth": d,
                    "conf": np.ones_like(d)}, 50.0

    monkeypatch.setattr(mod, "Runner", Fake)
    root = tmp_path / "cache"

    def run(*extra):
        import warnings
        mod._runs.clear()
        with warnings.catch_warnings():
            return mod.main(["--exp9", "--jobs", str(tmp_path / "exports" / exp.JOBS_NAME),
                             "--cache-root", str(root), *extra])
    return mod, clip, root, run


# --- MASt3R-SLAM status record -------------------------------------------------------------------

def test_mast3r_slam_status_record(tmp_path):
    mod = _load("mast3r_slam_status")
    assert mod.main(["--cache-root", str(tmp_path)]) == 0
    rec = json.loads((tmp_path / "ff3d" / "mast3r_slam" / "meta.json").read_text())
    assert rec["runnable"] is None and rec["status"] == "not attempted"
    assert "not approved" in rec["reason"] and "CUDA" in rec["reason"]
    assert rec["repository"] == "rmurai0610/MASt3R-SLAM" and rec["repository_commit"] == "e6f4e3d"
    src = (SCRIPTS / "mast3r_slam_status.py").read_text()
    assert "subprocess" not in src and "git clone" not in src


def test_pos_encoding_patch_passes_cpu_inputs_through(vggt):
    """The CPU pos-encoding patch only reroutes MPS inputs (its MPS result is compared with the
    original on the CPU in the VGGT environment; see the Task G2 report)."""
    torch = pytest.importorskip("torch")

    class VT:
        def interpolate_pos_encoding(self, x, w, h):
            return ("orig", x.shape, w, h)

    vggt.patch_pos_encoding(VT)
    vggt.patch_pos_encoding(VT)                                # idempotent
    assert VT.interpolate_pos_encoding._g2_cpu
    x = torch.zeros(2, 1 + 37 * 28, 8)
    assert VT().interpolate_pos_encoding(x, 518, 392) == ("orig", x.shape, 518, 392)
