"""Experiment 4 ``icp`` method (Task B2): fresh per-frame depth registered with ICP."""
import dataclasses
import itertools
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from wrap3d.camera import invert_pose, rotation_angle_deg, transform
from wrap3d.data.synthetic import PngSequence, load_synthetic
from wrap3d.depth import MODEL_IDS, DepthResult
from wrap3d.groundtruth.mesh_projection import REL_TOL, depth_test
from wrap3d.methods import IcpMethod
from wrap3d.methods import icp as icp_mod
from wrap3d.methods.base import validate_output
from wrap3d.methods.icp import (DEGENERATE_EVENT, FALLBACK_EVENT, LOST_EVENT, icp_name,
                                parse_icp_name, predict_constant_velocity)
from wrap3d.methods.pnp import PnPMethod
from wrap3d.registration import register as real_register
from wrap3d.runner import RunConfig, run_offline
from wrap3d.runner.offline import build_init
from wrap3d.texture import triplanar_placement

CATALOG = Path(__file__).parents[1] / "data" / "synthetic"
GATE_FRAMES = 30
DEPTHPRO_ID = MODEL_IDS["depthpro"]
DIAG_KEYS = {"scale", "overlap", "fitness", "rmse", "n_corr", "depth_ms", "cloud_ms",
             "normals_ms", "icp_ms", "depth_cache_hit", "pnp_disagreement_deg",
             "init_source", "degenerate"}


def _diag_keys(estimator):
    return DIAG_KEYS | ({"kalman_ms"} if estimator == "sim_p2p_kalman" else set())


# --- helpers ----------------------------------------------------------------------

def _gt_controls(clip, transform_depth=None):
    """Exp 3-style controls: frame-0 GT depth plus per-frame GT depth (ruling Q1)."""
    def frames(t):
        d = np.asarray(clip.dense_gt.frame(t).depth, float)
        return d if transform_depth is None else transform_depth(t, d)
    return {"gt_depth": clip.dense_gt.frame(0).depth, "gt_depth_kind": "rendered",
            "gt_depth_frames": frames}


def _cfg(controls=None, depth_source=None):
    return RunConfig(experiment="test", mask_source="gt", landmark_source="synthetic",
                     write_videos=False, controls=controls or {}, depth_source=depth_source)


def _masks(clip):
    return [np.asarray(m, bool) for m in clip.masks["gt"]]


def _start(clip, method, controls):
    init = build_init(clip, method, _cfg(controls))
    method.initialize(init)
    return init


def _drive(clip, method, masks=None):
    """Run every frame through ``update``; validate each output; yield (t, out)."""
    masks = masks if masks is not None else _masks(clip)
    for t, mask in enumerate(masks):
        out = method.update(clip.frame(t), mask, float(clip.timestamps[t]))
        validate_output(out, mask)
        yield t, out


def _rot_err(clip, t, pose):
    T0, Tt = clip.dense_gt.frame(0).T_cam_obj, clip.dense_gt.frame(t).T_cam_obj
    dR_gt = (Tt @ invert_pose(T0))[:3, :3]
    return rotation_angle_deg(np.asarray(pose)[:3, :3].T @ dR_gt)


def _catalog(name, n=GATE_FRAMES):
    if not (CATALOG / name / "scene.json").exists():
        pytest.skip(f"catalog clip data/synthetic/{name} not generated")
    clip = load_synthetic(CATALOG / name)
    return dataclasses.replace(
        clip, frames=PngSequence(clip.frames.paths[:n]), timestamps=clip.timestamps[:n],
        masks={k: PngSequence(v.paths[:n], "mask") for k, v in clip.masks.items()})


def _run(clip, method, controls, root):
    run_dir = run_offline(clip, method, _cfg(controls), out_root=root)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "per_frame.jsonl").read_text().splitlines()]
    return metrics, rows


def _forbid_open3d(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("Open3D called on a degenerate cloud")
    monkeypatch.setattr(o3d.geometry, "PointCloud", boom)
    monkeypatch.setattr(o3d.pipelines.registration, "registration_icp", boom)
    monkeypatch.setattr(o3d.pipelines.registration, "registration_colored_icp", boom)


# --- naming (ruling Q14) ----------------------------------------------------------

def test_name_carries_every_switch_and_parses():
    combos = list(itertools.product(icp_mod.ESTIMATORS, icp_mod.TARGETS, icp_mod.INITS,
                                    icp_mod.GEOMETRIES, icp_mod.DEPTH_SOURCES, icp_mod.MAPPINGS))
    names = [icp_name(*c) for c in combos]
    assert len(set(names)) == len(combos)
    keys = ("estimator", "target", "init", "geometry", "depth_source", "mapping")
    for c, name in zip(combos, names):
        assert name.startswith("icp_")
        assert parse_icp_name(name) == dict(zip(keys, c))
    m = IcpMethod("sim_p2p_kalman", "keyframe", "pnp", "refreshed", "dav2_metric", "triplanar")
    assert m.name == "icp_sim_p2p_kalman_keyframe_pnp_refreshed_dav2_metric_triplanar"
    assert m.needs_K is True
    assert IcpMethod("p2p").name == "icp_p2p_reference_prev_fixed_dav2_rel_small_projection"
    with pytest.raises(ValueError):
        parse_icp_name("icp_p2p_reference_prev_fixed")


def test_rejects_unknown_switches_and_deferred_depth():
    with pytest.raises(ValueError):
        IcpMethod("bogus")
    with pytest.raises(ValueError):
        IcpMethod("p2p", depth_source="depthpro")       # never per frame (Q17)
    with pytest.raises(NotImplementedError, match="deferred"):
        IcpMethod("p2p", depth_source="vda_stream_rel")  # Q20


# --- init="prev": constant velocity (spec 8.4, Q14) -----------------------------

def test_constant_velocity_prediction():
    from scipy.spatial.transform import Rotation
    from wrap3d.camera import make_pose
    T1 = make_pose(Rotation.from_rotvec([0, 0.1, 0]).as_matrix(), [0.01, 0, 0.6])
    step = make_pose(Rotation.from_rotvec([0.02, 0.05, 0]).as_matrix(), [0.002, -0.001, 0.003])
    T2 = step @ T1
    assert np.allclose(predict_constant_velocity([], 0.0), np.eye(4))
    assert np.allclose(predict_constant_velocity([(1.0, T1)], 2.0), T1)
    assert np.allclose(predict_constant_velocity([(1.0, T1), (2.0, T2)], 3.0), step @ T2)
    # a skipped frame (replay) doubles the step
    assert np.allclose(predict_constant_velocity([(1.0, T1), (2.0, T2)], 4.0), step @ step @ T2,
                       atol=1e-6)


# --- degenerate clouds (Review Focus 2, Q14/K24) --------------------------------

@pytest.mark.parametrize("estimator", ["p2p", "p2plane", "colored", "sim_p2p", "sim_p2p_kalman"])
def test_icp_degenerate_cloud_lost(tiny_scene, monkeypatch, estimator):
    """Empty mask, < 30 points, or every point beyond icp_max_dist: lost at once, no Open3D."""
    clip = tiny_scene("asymmetric", "turntable")
    far = {3}                                   # frame 3's depth pushed 0.5 m back
    controls = _gt_controls(clip, lambda t, d: d + 0.5 if t in far else d)
    method = IcpMethod(estimator, depth_source="gt_depth")
    _start(clip, method, controls)
    masks = _masks(clip)
    h, w = masks[0].shape
    out = method.update(clip.frame(0), masks[0], float(clip.timestamps[0]))
    assert not out.lost
    out = method.update(clip.frame(1), masks[1], float(clip.timestamps[1]))
    assert not out.lost and out.diagnostics["fitness"] >= 0.3

    small = np.zeros((h, w), bool)
    ys, xs = np.nonzero(masks[2])
    cy, cx = int(np.median(ys)), int(np.median(xs))
    small[cy - 6:cy + 6, cx - 6:cx + 6] = masks[2][cy - 6:cy + 6, cx - 6:cx + 6]
    cases = [(2, np.zeros((h, w), bool), "empty_mask"), (2, small, "few_points"),
             (3, masks[3], "beyond_max_dist")]
    _forbid_open3d(monkeypatch)
    for t, mask, reason in cases:
        out = method.update(clip.frame(t), mask, float(clip.timestamps[t]))
        validate_output(out, mask)
        assert out.lost, reason                    # immediately, not after 3 frames
        assert out.diagnostics["degenerate"] is True
        assert f"{DEGENERATE_EVENT}:{reason}" in out.events
        assert not out.valid.any() and out.pose is None
        assert set(out.diagnostics) == _diag_keys(estimator)


def test_degenerate_reference_every_frame_lost(tiny_scene, monkeypatch):
    """No usable frame-0 reference (all depth invalid): every frame lost, nothing raises."""
    clip = tiny_scene("asymmetric", "turntable")
    controls = _gt_controls(clip)
    controls["gt_depth"] = np.full_like(controls["gt_depth"], np.nan)
    method = IcpMethod("p2plane", target="keyframe", mapping="triplanar",
                       depth_source="gt_depth")
    _start(clip, method, controls)
    assert method.init_info["reference_degenerate"] is True
    _forbid_open3d(monkeypatch)
    for _, out in itertools.islice(_drive(clip, method), 3):
        assert out.lost and out.diagnostics["degenerate"] is True
        assert f"{DEGENERATE_EVENT}:reference" in out.events


def test_low_fitness_lost_after_three_consecutive_frames(tiny_scene, monkeypatch):
    """A valid cloud with fitness < 0.3 is lost on its 3rd consecutive frame, and the loss
    latches for the rest of the clip (ruling Q22) even when fitness returns."""
    clip = tiny_scene("asymmetric", "turntable")
    calls = []

    def low_fitness(src, dst, method, init, max_dist, iters=30):
        r = real_register(src, dst, method, init, max_dist, iters)
        calls.append(method)
        return dataclasses.replace(r, fitness=0.1) if len(calls) <= 4 else r

    monkeypatch.setattr(icp_mod, "register", low_fitness)
    method = IcpMethod("p2plane", depth_source="gt_depth")
    _start(clip, method, _gt_controls(clip))
    outs = [out for _, out in _drive(clip, method)]
    # frame 0 has no ICP; frames 1-4 would have fitness 0.1; ICP stops once latched
    assert [o.lost for o in outs] == [False, False, False] + [True] * (clip.n_frames - 3)
    assert [LOST_EVENT in o.events for o in outs] == [t == 3 for t in range(clip.n_frames)]
    assert len(calls) == 3                       # nothing registered after the latch
    assert all(o.pose is None and not o.valid.any() for o in outs[3:])


def test_degenerate_frames_count_toward_latch(tiny_scene):
    """Three degenerate frames in a row latch the loss; later good masks stay lost."""
    clip = tiny_scene("asymmetric", "turntable")
    method = IcpMethod("p2plane", depth_source="gt_depth")
    _start(clip, method, _gt_controls(clip))
    masks = _masks(clip)
    for t in (2, 3, 4):
        masks[t] = np.zeros_like(masks[t])
    outs = [out for _, out in _drive(clip, method, masks)]
    assert [o.lost for o in outs] == [False, False] + [True] * (clip.n_frames - 2)
    assert LOST_EVENT in outs[4].events


# --- scale (spec 8.4 "scale freedom") ---------------------------------------------

def test_sim_scale_logged(tiny_scene):
    """Static object whose depth drifts 0.5% per frame too far: sim ICP measures the
    scale, the Kalman filter follows it with lag, rigid ICP logs 1."""
    clip = tiny_scene("asymmetric", "lighting")       # object and camera static
    drift = 0.005
    controls = _gt_controls(clip, lambda t, d: d * (1 + drift * t))
    truth = 1 / (1 + drift * np.arange(clip.n_frames))
    scales = {}
    for est in ("p2p", "sim_p2p", "sim_p2p_kalman"):
        method = IcpMethod(est, depth_source="gt_depth")
        _start(clip, method, controls)
        outs = [out for _, out in _drive(clip, method)]
        assert not any(o.lost for o in outs)
        scales[est] = np.array([o.diagnostics["scale"] for o in outs])
        # the depth handed to the stability metric carries the applied scale
        for t, out in enumerate(outs):
            raw = np.asarray(controls["gt_depth_frames"](t))
            ok = np.isfinite(out.aux["depth"])
            assert np.allclose(out.aux["depth"][ok], raw[ok] * scales[est][t])
    assert (scales["p2p"] == 1.0).all()
    assert np.allclose(scales["sim_p2p"], truth, rtol=0.005)
    kal = scales["sim_p2p_kalman"]
    assert kal[0] == 1.0 and (np.diff(kal) <= 0).all()          # follows the drift ...
    assert (kal >= truth - 1e-3).all()                           # ... with lag
    assert abs(kal[-1] - truth[-1]) < 0.5 * abs(1 - truth[-1])


# --- geometry and mapping (Q2, Q6) ------------------------------------------------

def test_refreshed_projection_invalid_unseen(tiny_scene):
    """Refreshed + projection: only points visible at frame 0 are valid."""
    clip = tiny_scene("asymmetric", "turntable")
    controls = _gt_controls(clip)
    outs = {}
    for mapping in ("projection", "triplanar"):
        method = IcpMethod("p2plane", geometry="refreshed", mapping=mapping,
                           depth_source="gt_depth")
        _start(clip, method, controls)
        outs[mapping] = [out for _, out in _drive(clip, method)]
    t = 6                                          # 33 deg into the turn
    proj, tri = outs["projection"][t], outs["triplanar"][t]
    assert not proj.lost and not tri.lost
    assert proj.coord_kind == "uv" and tri.coord_kind == "obj"
    assert _rot_err(clip, t, proj.pose) < 5.0      # loose: the tiny scene tracks
    # every projection-valid point passes the frame-0 depth test ...
    depth0 = np.where(_masks(clip)[0], controls["gt_depth"], np.nan)
    _, _, vis0 = depth_test(method._K, proj.obj_xyz[proj.valid], depth0, REL_TOL)
    assert vis0.all()
    # ... and surface first seen after frame 0 is triplanar-valid but projection-invalid.
    gt = clip.dense_gt.frame(t)
    T0 = clip.dense_gt.frame(0).T_cam_obj
    P0 = transform(T0, gt.obj_xyz[gt.visible])
    _, _, seen0 = depth_test(method._K, P0, depth0, REL_TOL)
    unseen = np.zeros_like(gt.visible)
    unseen[gt.visible] = ~seen0
    n_unseen_tri = int((unseen & tri.valid).sum())
    assert n_unseen_tri > 0
    assert (unseen & proj.valid).sum() < 0.1 * n_unseen_tri
    assert proj.valid.sum() < tri.valid.sum()


def test_fixed_triplanar_placement_from_reference_mesh(tiny_scene):
    clip = tiny_scene("asymmetric", "turntable")
    method = IcpMethod("p2plane", mapping="triplanar", depth_source="gt_depth")
    init = _start(clip, method, _gt_controls(clip))
    origin, tile = triplanar_placement(method._mesh.vertices, init.placement.repeats)
    assert "uv_ref" in method._mesh.attributes            # A2's attach_uv_ref
    for t, out in _drive(clip, method):
        assert out.coord_kind == "obj"
        assert out.tile_world == tile and np.array_equal(out.tile_origin, origin)
        if t == 0:
            assert np.allclose(out.pose, np.eye(4))
            assert out.valid.any()


# --- per-frame depth interface (B1, Q1, R13) --------------------------------------

class _RecordingProvider:
    """Fake ``InitData.frame_depth``: GT depth with a bogus focal, recording each call."""

    def __init__(self, clip):
        self.clip, self.calls = clip, []

    def __call__(self, source, t):
        self.calls.append((source, t))
        d = np.asarray(self.clip.dense_gt.frame(t).depth, np.float32)
        return DepthResult(depth=d, kind="metric_Z", model_id="fake", focal_px=1.0,
                           device="cpu", ms=12.5)


def _depthpro_init(clip, method):
    """InitData with a Depth Pro result at twice the run's focal (R13: rescale needed)."""
    init = build_init(clip, method, _cfg())
    gt0 = np.asarray(clip.dense_gt.frame(0).depth, np.float32)
    init.depth = DepthResult(depth=2 * gt0, kind="metric_Z", model_id=DEPTHPRO_ID,
                             focal_px=2 * init.K.fx, device="cpu", ms=0.0)
    return init


def test_frame_depth_current_frame_only_and_not_rescaled(tiny_scene):
    clip = tiny_scene("asymmetric", "lighting")   # static: depth agrees with frame 0
    method = IcpMethod("p2plane", depth_source="dav2_rel_small")
    init = _depthpro_init(clip, method)
    provider = _RecordingProvider(clip)
    init.frame_depth = provider
    method.initialize(init)
    # R13: the reference is the raw Depth Pro output rescaled to K (2x depth at 2x focal)
    gt0 = clip.dense_gt.frame(0).depth[init.mask]
    ref_z = method._mesh.vertices[:, 2]
    assert np.isclose(np.median(ref_z), np.median(gt0[np.isfinite(gt0)]), rtol=0.01)
    assert provider.calls == []                                # nothing read at initialize
    for t, out in _drive(clip, method):
        assert provider.calls[-1] == ("dav2_rel_small", t)     # only the current frame
        assert not out.lost
        if t:
            assert out.diagnostics["fitness"] >= 0.9
        assert out.diagnostics["depth_ms"] == 12.5
        raw = np.asarray(clip.dense_gt.frame(t).depth)
        ok = np.isfinite(out.aux["depth"])
        assert np.allclose(out.aux["depth"][ok], raw[ok])       # not rescaled again
    assert [c[1] for c in provider.calls] == list(range(clip.n_frames))
    assert method.init_info["depth_ms_meaning"].startswith("DepthResult.ms")


def test_gt_depth_needs_per_frame_control(tiny_scene):
    clip = tiny_scene("asymmetric", "turntable")
    method = IcpMethod("p2p", depth_source="gt_depth")
    with pytest.raises(ValueError, match="gt_depth_frames"):
        _start(clip, method, {"gt_depth": clip.dense_gt.frame(0).depth})


def test_diagnostics_exact_keys(tiny_scene):
    clip = tiny_scene("asymmetric", "turntable")
    method = IcpMethod("p2plane", depth_source="gt_depth")
    _start(clip, method, _gt_controls(clip))
    for t, out in _drive(clip, method):
        d = out.diagnostics
        assert set(d) == DIAG_KEYS | ({"init"} if t == 0 else set())
        assert d["init_source"] == "prev" and d["degenerate"] is False
        assert np.isnan(d["pnp_disagreement_deg"])
        assert d["cloud_ms"] > 0
        if t:
            assert d["n_corr"] > 0 and 0 < d["overlap"] <= 1
            assert d["icp_ms"] > 0 and d["normals_ms"] > 0
        else:
            assert d["icp_ms"] == 0.0 and d["normals_ms"] == 0.0


def test_icp_ms_is_registration_only(tiny_scene, monkeypatch):
    """icp_ms is exactly RegResult.ms; normals and the Kalman stage are timed apart."""
    clip = tiny_scene("asymmetric", "lighting")
    results = []

    def recording(*a, **k):
        r = real_register(*a, **k)
        results.append(r)
        return r

    monkeypatch.setattr(icp_mod, "register", recording)
    method = IcpMethod("sim_p2p_kalman", depth_source="gt_depth")
    _start(clip, method, _gt_controls(clip))
    outs = [out for _, out in _drive(clip, method)]
    assert [o.diagnostics["icp_ms"] for o in outs[1:]] == [r.ms for r in results]
    assert set(outs[1].diagnostics) == _diag_keys("sim_p2p_kalman")
    assert all(o.diagnostics["kalman_ms"] > 0 for o in outs[1:])


def test_kalman_rigid_resolve_at_filtered_scale(tiny_scene, monkeypatch):
    """sim_p2p_kalman's pose is the rigid Umeyama fit of the ICP correspondences with the
    source scaled by the filtered scale step (PROPOSAL A.4 Stage 4), not ICP's own pose."""
    from wrap3d.camera import make_pose
    from wrap3d.registration import umeyama
    clip = tiny_scene("asymmetric", "lighting")
    drift = 0.005
    controls = _gt_controls(clip, lambda t, d: d * (1 + drift * t))
    calls = []

    def recording(src, dst, method, init, max_dist, iters=30):
        r = real_register(src, dst, method, init, max_dist, iters)
        calls.append((src.points.copy(), dst.points.copy(), r))
        return r

    monkeypatch.setattr(icp_mod, "register", recording)
    method = IcpMethod("sim_p2p_kalman", depth_source="gt_depth")
    _start(clip, method, controls)
    outs = [out for _, out in _drive(clip, method)]
    differs = 0
    for t in range(1, clip.n_frames):
        src, dst, r = calls[t - 1]
        rel = outs[t].diagnostics["scale"] / outs[t - 1].diagnostics["scale"]
        i, j = r.correspondences.T
        _, R, tr = umeyama(src[i] * rel, dst[j], with_scale=False)
        T_OC = invert_pose(outs[t].pose)
        assert np.allclose(T_OC, make_pose(R, tr), atol=1e-9)
        differs += not np.allclose(T_OC, r.T, atol=1e-6)
    assert differs > 0              # the re-solve changes the pose ICP returned


# --- keyframes (spec 8.4: 15 deg, fitness >= 0.6, at most 20) -----------------------

def test_keyframe_target_adds_at_15_deg(tiny_scene):
    clip = tiny_scene("asymmetric", "turntable")       # 60 deg over 12 frames
    method = IcpMethod("p2plane", target="keyframe", depth_source="gt_depth")
    _start(clip, method, _gt_controls(clip))
    outs = [out for _, out in _drive(clip, method)]
    assert not any(o.lost for o in outs)
    kfs = method.keyframes.all()
    assert method.keyframes.max_keyframes == 20
    assert kfs[0].frame == 0 and len(kfs) >= 3
    for a, b in zip(kfs, kfs[1:]):
        assert rotation_angle_deg(a.T_cam_obj[:3, :3].T @ b.T_cam_obj[:3, :3]) >= 15.0
        assert outs[b.frame].diagnostics["fitness"] >= 0.6
    assert IcpMethod("p2plane", depth_source="gt_depth").keyframes is None   # reference target


# --- init="pnp" with logged fallback (Q14, R23) -----------------------------------

def test_pnp_init_falls_back_to_prev_logged(tiny_scene):
    clip = tiny_scene("asymmetric", "turntable")
    method = IcpMethod("p2plane", init="pnp", depth_source="gt_depth")
    _start(clip, method, _gt_controls(clip))
    assert isinstance(method._pnp, PnPMethod)
    masks = _masks(clip)
    masks[4] = np.zeros_like(masks[4])        # kills every PnP track for good (R23)
    sources = []
    for t, out in _drive(clip, method, masks):
        d = out.diagnostics
        sources.append(d["init_source"])
        assert d["init_source"] in ("pnp", "fallback")
        assert (FALLBACK_EVENT in out.events) == (d["init_source"] == "fallback")
        if d["init_source"] == "pnp" and t > 0:
            assert np.isfinite(d["pnp_disagreement_deg"])
        else:
            assert np.isnan(d["pnp_disagreement_deg"])
    assert sources[0] == "pnp"
    assert sources[4:] == ["fallback"] * (clip.n_frames - 4)


# --- gates on 640x480 catalog clips (ruling Q3 / R20; each < 30 s, so not @slow) -----

@pytest.fixture(scope="module")
def cylinder_gate(tmp_path_factory):
    clip = _catalog("cylinder_turntable_seed0")
    return _run(clip, IcpMethod("p2plane", depth_source="gt_depth"), _gt_controls(clip),
                tmp_path_factory.mktemp("icp_gate"))


@pytest.mark.xfail(strict=True, reason=(
    "Spec 8.4 / plan Experiment 4 prediction: geometric ICP slides along a rotationally "
    "symmetric surface. The catalog cylinder turns about its own axis, so its geometry "
    "is unchanged and ICP returns ~identity: measured rot p95 18.45 deg for p2plane "
    "(p2p 18.57, sim_p2p 18.57, sim_p2p_kalman 18.51, colored 4.08), all of it twist "
    "(swing <= 0.23 deg), over the first 30 frames with GT depth."))
def test_icp_gt_depth_turntable(cylinder_gate):
    metrics, _ = cylinder_gate
    assert metrics["pose"]["rot_deg_p95"] < 1.0


def test_icp_gt_depth_turntable_swing(cylinder_gate):
    """The same run: never lost, and the off-axis rotation (swing) geometry fixes is < 1 deg."""
    metrics, rows = cylinder_gate
    assert len(rows) == GATE_FRAMES
    assert metrics["lost_frac"] == 0.0
    assert metrics["symmetry_axis"]["swing_deg_p95"] < 1.0
    for r in rows[1:]:
        assert r["diagnostics"]["fitness"] >= 0.3 and r["diagnostics"]["degenerate"] is False


def test_icp_gt_depth_asymmetric_turntable(tmp_path):
    """Rotation gate where geometry determines the pose: rot p95 < 1 deg with GT depth."""
    clip = _catalog("asymmetric_turntable_seed0")
    metrics, rows = _run(clip, IcpMethod("p2plane", depth_source="gt_depth"),
                         _gt_controls(clip), tmp_path)
    assert len(rows) == GATE_FRAMES and metrics["lost_frac"] == 0.0
    assert metrics["pose"]["rot_deg_p95"] < 1.0


def test_cylinder_twist_drift_geometric_vs_pnp(tmp_path):
    """Research outcome (Q3): mechanics only. Both run and report twist; values -> report."""
    clip = _catalog("cylinder_turntable_seed0")
    controls = _gt_controls(clip)
    runs = {
        "pnp": PnPMethod(depth_source="gt_depth"),
        "icp_p2p": IcpMethod("p2p", depth_source="gt_depth"),
        "icp_colored": IcpMethod("colored", depth_source="gt_depth"),
    }
    twist = {}
    for name, method in runs.items():
        metrics, rows = _run(clip, method, controls, tmp_path / name)
        assert len(rows) == GATE_FRAMES
        sym = metrics["symmetry_axis"]
        assert sym is not None
        twist[name] = (sym["twist_deg_median"], sym["twist_deg_p95"])
        assert all(np.isfinite(v) for v in twist[name])
    print("twist (median, p95) deg:", twist)
