"""``Img3DMethod`` fixed variant and the shared ``obj_ref`` display (Exp 10 Task X3).

Fixture caches hold the clip's true mesh in a rotated, scaled "canonical" frame, as an
image-to-3D model would write it; ``pose.json`` (when written) is the true canonical -> C0
similarity. Depth Pro is not run on tiny scenes: a tests-only stub ``DepthResult`` equal to
the true frame-0 depth at the run's focal stands in for it (as in ``test_exp9_ff3d.py``).
It reaches the method only through ``init.depth``, the slot real Depth Pro output uses.
"""
import copy
import json

import numpy as np
import open3d as o3d
import pytest
from scipy.spatial.transform import Rotation

from wrap3d.camera import rotation_angle_deg, transform
from wrap3d.depth import MODEL_IDS, DepthResult
from wrap3d.exp2.harness import true_object_mesh, true_pose
from wrap3d.img3d_cache import cache_dir
from wrap3d.mesh import Mesh
from wrap3d.methods import FROZEN_TRIGGER_PARAMETERS, Img3DMethod, MemoryMethod
from wrap3d.methods import pnp as pnp_module
from wrap3d.methods.base import validate_output
from wrap3d.methods.memory import display_reference_coordinates
from wrap3d.runner.offline import RunConfig, build_init

MODEL, SRC = "sam3d", "gt"
R_CANON = Rotation.from_euler("xyz", [90, 30, -45], degrees=True).as_matrix()
S_CANON = 0.5
T_CANON = np.array([0.1, -0.2, 0.3])
BUILD_MS, PEAK_MEM_MB = 4321.0, 2048.0


def _sim(R, s, t):
    T = np.eye(4)
    T[:3, :3] = s * np.asarray(R, float)
    T[:3, 3] = t
    return T


def _depthpro(clip, K):
    """Tests-only stub: a Depth Pro result equal to the true frame-0 depth at the run's focal."""
    return DepthResult(depth=clip.dense_gt.frame(0).depth.astype(np.float32), kind="metric_Z",
                       model_id=MODEL_IDS["depthpro"], focal_px=float(K.fx), device="cpu", ms=0.0)


def _write_cache(root, clip, mesh_obj: Mesh, *, pose: bool = True):
    """Write ``mesh_obj`` (object frame) to the cache in the canonical frame, with its pose."""
    S = _sim(R_CANON, S_CANON, T_CANON)
    d = cache_dir(MODEL, clip.id, SRC, root)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "mesh.npz", vertices=transform(S, mesh_obj.vertices).astype(np.float32),
             faces=np.asarray(mesh_obj.faces, np.int32))
    (d / "meta.json").write_text(json.dumps({
        "model": MODEL, "finished_at": "2026-12-04T10:00:00+00:00", "build_ms": BUILD_MS,
        "peak_mem_mb": PEAK_MEM_MB, "pose_available": pose}))
    if pose:
        T = true_pose(clip, 0) @ np.linalg.inv(S)          # canonical -> C0
        s = float(np.cbrt(np.linalg.det(T[:3, :3])))
        (d / "pose.json").write_text(json.dumps({
            "R": (T[:3, :3] / s).tolist(), "t": T[:3, 3].tolist(), "s": s,
            "convention": "test: canonical -> C0"}))
    return d


def _sphere_like(mesh_obj: Mesh) -> Mesh:
    """A sphere at the object's centroid with its mean radius (the wrong shape)."""
    c = mesh_obj.vertices.mean(axis=0)
    r = float(np.linalg.norm(mesh_obj.vertices - c, axis=1).mean())
    s = o3d.geometry.TriangleMesh.create_sphere(radius=r, resolution=20)
    return Mesh(np.asarray(s.vertices) + c, np.asarray(s.triangles))


def _init(clip, method, controls=None):
    cfg = RunConfig(experiment="exp10", mask_source=SRC, landmark_source=None,
                    write_videos=False, controls=dict(controls or {}))
    init = build_init(clip, method, cfg)
    init.depth = _depthpro(clip, init.K)
    return init


def _run(clip, method, init, check=None):
    method.initialize(init)
    if check is not None:
        check(method)
    masks = clip.input_masks(SRC)
    outs = []
    for t in range(clip.n_frames):
        mask = np.asarray(masks[t], bool)
        out = method.update(clip.frame(t), mask, float(clip.timestamps[t]))
        validate_output(out, mask, frame_shape=mask.shape)
        if check is not None:
            check(method)
        outs.append(out)
    return outs


def _no_depthpro_surface(mp):
    """Any attempt to mesh the frame-0 Depth Pro surface fails the test."""
    def boom(*args, **kwargs):
        raise AssertionError("Img3DMethod built a Depth Pro surface model")
    mp.setattr(pnp_module, "build_fixed_surface", boom)
    mp.setattr(pnp_module, "mesh_from_depth", boom)


def _coverage(out, mask):
    if out.lost:
        return 0.0
    return float((np.asarray(out.valid, bool) & mask).sum()) / max(int(mask.sum()), 1)


def _peak_turn_frame(clip) -> int:
    T0 = true_pose(clip, 0)
    angles = [rotation_angle_deg(true_pose(clip, t)[:3, :3] @ T0[:3, :3].T)
              for t in range(clip.n_frames)]
    return int(np.argmax(angles))


@pytest.fixture(scope="module")
def turn_clip(tiny_scene):
    return tiny_scene("asymmetric", "turn_away_return")


@pytest.fixture(scope="module")
def fixed_run(long_turn_clip, tmp_path_factory):
    """img3d_sam3d_fixed over the long turn-away clip from a true-mesh cache with a pose."""
    clip = long_turn_clip
    root = tmp_path_factory.mktemp("img3d_cache")
    _write_cache(root, clip, true_object_mesh(clip))
    method = Img3DMethod(MODEL, "fixed", mask_source=SRC, cache_root=root)
    with pytest.MonkeyPatch.context() as mp:
        _no_depthpro_surface(mp)
        outs = _run(clip, method, _init(clip, method))
    return method, outs


# --- construction ---------------------------------------------------------------------------

def test_name_and_arguments(tmp_path):
    m = Img3DMethod("sam3d", "fixed", mask_source="gt", cache_root=tmp_path)
    assert m.name == "img3d_sam3d_fixed" and m.needs_K
    assert m.variant == "keyframes" and m.schedule_name == "triggered"
    assert Img3DMethod("sf3d", "fixed", mask_source="edgetam", cache_root=tmp_path).name == \
        "img3d_sf3d_fixed"
    with pytest.raises(ValueError):
        Img3DMethod("trellis", "fixed", mask_source="gt", cache_root=tmp_path)
    with pytest.raises(ValueError):
        Img3DMethod("sam3d", "reshape", mask_source="gt", cache_root=tmp_path)
    with pytest.raises(ValueError):
        Img3DMethod("sam3d", "fixed", mask_source="gt", cache_root=tmp_path,
                    depth_source="gt_mesh")


def test_img3d_rejects_controls(turn_clip, tmp_path):
    _write_cache(tmp_path, turn_clip, true_object_mesh(turn_clip))
    method = Img3DMethod(MODEL, "fixed", mask_source=SRC, cache_root=tmp_path)
    init = _init(turn_clip, method, controls={"gt_mesh": true_object_mesh(turn_clip)})
    with pytest.raises(ValueError, match="controls"):
        method.initialize(init)


# --- failures: no silent fallback -----------------------------------------------------------

def test_failed_build_is_lost_everywhere(turn_clip, tmp_path, monkeypatch):
    """Review Focus 1: no cache -> every frame lost as 'failed (build)'; no Depth Pro surface."""
    _no_depthpro_surface(monkeypatch)
    method = Img3DMethod(MODEL, "fixed", mask_source=SRC, cache_root=tmp_path)
    params = method.run_params            # the runner logs this dict before initialize

    def no_surface(m):
        assert m._mesh is None

    outs = _run(turn_clip, method, _init(turn_clip, method), check=no_surface)
    assert method.status == "failed (build)"
    for out in outs:
        assert out.lost and not out.valid.any()
        assert out.diagnostics["lost_reason"] == "failed (build)"
    assert method.run_params is params
    assert params["status"] == "failed (build)"
    assert params["build_failure"]["cause"] == "missing_cache"
    assert method.startup_mesh is None

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    method.export_meshes(run_dir)
    assert sorted(p.name for p in run_dir.iterdir()) == ["mesh_status.json"]
    assert json.loads((run_dir / "mesh_status.json").read_text())["status"] == "failed (build)"


def test_failed_fit_is_lost_everywhere(turn_clip, tmp_path, monkeypatch):
    """A sphere is the wrong shape: registration fails its gates -> 'failed (fit)'."""
    _no_depthpro_surface(monkeypatch)
    _write_cache(tmp_path, turn_clip, _sphere_like(true_object_mesh(turn_clip)))
    method = Img3DMethod(MODEL, "fixed", mask_source=SRC, cache_root=tmp_path)

    def no_surface(m):
        assert m._mesh is None

    outs = _run(turn_clip, method, _init(turn_clip, method), check=no_surface)
    assert method.status == "failed (fit)"
    for out in outs:
        assert out.lost and not out.valid.any()
        assert out.diagnostics["lost_reason"] == "failed (fit)"
    p = method.run_params
    assert p["status"] == "failed (fit)" and p["passed"] is False
    assert p["build_ms"] == BUILD_MS and p["peak_mem_mb"] == PEAK_MEM_MB
    assert np.asarray(p["T"]).shape == (4, 4) and p["registration_ms"] > 0


# --- the fixed variant ----------------------------------------------------------------------

def test_fixed_run_params_and_startup_mesh(fixed_run, long_turn_clip):
    method, outs = fixed_run
    assert method.status == "ok"
    p = method.run_params
    assert p["status"] == "ok" and p["passed"] is True and p["init_used"] == "model_pose"
    assert p["build_ms"] == BUILD_MS and p["peak_mem_mb"] == PEAK_MEM_MB
    assert p["n_faces_raw"] == len(true_object_mesh(long_turn_clip).faces) and p["decimated"] is False
    assert p["pose_convention"] == "test: canonical -> C0"
    assert p["registration_ms"] == pytest.approx(p["ms"])
    for key in ("scale", "fitness", "rmse", "silhouette_iou", "n_starts", "pose_fit"):
        assert key in p
    json.dumps(p)                                            # loggable as is
    # The registered mesh lands on the true frame-0 placement (C0 = O).
    true_c0 = transform(true_pose(long_turn_clip, 0), true_object_mesh(long_turn_clip).vertices)
    diag = np.linalg.norm(np.ptp(true_c0, axis=0))
    err = np.linalg.norm(method.startup_mesh.vertices - true_c0, axis=1)
    assert np.median(err) < 0.01 * diag
    attrs = method.startup_mesh.attributes
    assert np.array_equal(attrs["obj_ref"], method.startup_mesh.vertices)
    assert attrs["uv_ref"].shape == (len(method.startup_mesh.vertices), 2)
    # frame 0 is tracked at the identity on the predicted mesh
    assert not outs[0].lost and outs[0].coord_kind == "obj"
    np.testing.assert_allclose(outs[0].pose, np.eye(4))


def test_fixed_covers_hidden_side_at_return(fixed_run, long_turn_clip):
    """At the largest turn, the complete mesh covers more of the object than Exp 5's surface."""
    method, outs = fixed_run
    t = _peak_turn_frame(long_turn_clip)
    assert t not in (0, long_turn_clip.n_frames - 1)
    baseline = MemoryMethod("keyframes", schedule="triggered",
                            trigger_parameters=FROZEN_TRIGGER_PARAMETERS)
    assert baseline.name.startswith("memory_keyframes_triggered")
    base_outs = _run(long_turn_clip, baseline, _init(long_turn_clip, baseline))
    mask = np.asarray(long_turn_clip.input_masks(SRC)[t], bool)
    ours, theirs = _coverage(outs[t], mask), _coverage(base_outs[t], mask)
    assert ours > theirs, (t, ours, theirs)
    assert ours > 0.5, (t, ours)


def test_fixed_never_moves_vertices(fixed_run):
    method, _ = fixed_run
    n0 = len(method.startup_mesh.vertices)
    assert method._geometry_moved is False
    assert np.array_equal(method._mesh.vertices[:n0], method.startup_mesh.vertices)
    assert np.array_equal(method._mesh.attributes["obj_ref"][:n0],
                          method.startup_mesh.attributes["obj_ref"])


def test_export_meshes(fixed_run, tmp_path):
    method, _ = fixed_run
    method.export_meshes(tmp_path)
    for name, mesh in (("mesh_startup.npz", method.startup_mesh), ("mesh_final.npz", method._mesh)):
        with np.load(tmp_path / name) as z:
            assert set(z.files) == {"vertices", "faces", "obj_ref"}
            np.testing.assert_array_equal(z["vertices"], mesh.vertices)
            np.testing.assert_array_equal(z["faces"], mesh.faces)
            np.testing.assert_array_equal(z["obj_ref"], mesh.attributes["obj_ref"])


def test_moved_geometry_displays_obj_ref(fixed_run):
    """When vertices have moved, displayed obj_xyz comes from obj_ref, not the moved positions."""
    method, _ = fixed_run
    m = copy.copy(method)                     # shallow: the module fixture stays untouched
    mask = np.ones(method._depth0.shape, bool)
    delta = np.array([0.0, 0.0, 0.01])
    m._mesh = method._mesh.with_vertices(method._mesh.vertices + delta)
    r = m.renderer.render(m._mesh, np.eye(4), m._K)

    m._geometry_moved = False
    raw = m._render_output(r, mask, np.eye(4), {})
    m._geometry_moved = True
    diag = {}
    shown = m._render_output(r, mask, np.eye(4), diag)
    v = shown.valid
    assert v.sum() > 100 and diag["obj_ref_fallback_px"] == 0
    np.testing.assert_allclose(raw.obj_xyz[v], r.obj_xyz[v])
    np.testing.assert_allclose(shown.obj_xyz[v], r.obj_xyz[v] - delta, atol=1e-9)
    np.testing.assert_allclose(shown.normals_obj[v], raw.normals_obj[v], atol=1e-9)


def test_display_reference_coordinates_is_identity_on_unmoved_mesh(fixed_run):
    method, _ = fixed_run
    mask = np.ones(method._depth0.shape, bool)
    r = method.renderer.render(method._mesh, np.eye(4), method._K)
    out = method._render_output(r, mask, np.eye(4), {})
    before = out.obj_xyz.copy(), out.normals_obj.copy()
    diag = {}
    display_reference_coordinates(method._mesh, r, out, diag)
    np.testing.assert_allclose(out.obj_xyz[out.valid], before[0][out.valid], atol=1e-12)
    np.testing.assert_allclose(out.normals_obj[out.valid], before[1][out.valid], atol=1e-9)
    assert diag["obj_ref_fallback_px"] == 0


# --- fit-gate override (ruling R20, exploratory) ---------------------------------------------

def test_gate_override_name_and_params(tmp_path):
    from wrap3d import img3d_register
    gated = Img3DMethod(MODEL, "fixed", mask_source=SRC, cache_root=tmp_path)
    assert gated.name == "img3d_sam3d_fixed" and not gated.fit_gates_overridden
    assert (gated.run_params["fit_min_fitness"], gated.run_params["fit_min_iou"]) == (
        img3d_register.FIT_MIN_FITNESS, img3d_register.FIT_MIN_IOU)
    assert gated.run_params["fit_gates_overridden"] is False
    one = Img3DMethod(MODEL, "nudge", mask_source=SRC, cache_root=tmp_path, fit_min_iou=0.5)
    assert one.name == "img3d_sam3d_nudge_ungated"
    assert (one.run_params["fit_min_fitness"], one.run_params["fit_min_iou"]) == (
        img3d_register.FIT_MIN_FITNESS, 0.5)
    both = Img3DMethod(MODEL, "fixed", mask_source=SRC, cache_root=tmp_path,
                       fit_min_fitness=0.0, fit_min_iou=0.0)
    assert both.name == "img3d_sam3d_fixed_ungated"
    assert (both.run_params["fit_min_fitness"], both.run_params["fit_min_iou"]) == (0.0, 0.0)
    assert both.run_params["fit_gates_overridden"] is True
    with pytest.raises(ValueError):
        Img3DMethod(MODEL, "fixed", mask_source=SRC, cache_root=tmp_path, fit_min_iou=1.5)


def test_gate_override_passes_a_fit_defaults_fail(turn_clip, tmp_path, monkeypatch):
    """The sphere fails the default gates (test_failed_fit_is_lost_everywhere); with both gates
    at 0 the same registration is accepted, tracked, and still recorded in run_params."""
    from wrap3d import img3d_register
    _no_depthpro_surface(monkeypatch)
    _write_cache(tmp_path, turn_clip, _sphere_like(true_object_mesh(turn_clip)))
    method = Img3DMethod(MODEL, "fixed", mask_source=SRC, cache_root=tmp_path,
                         fit_min_fitness=0.0, fit_min_iou=0.0)
    seen = {}
    real = img3d_register.register_prediction

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr("wrap3d.methods.img3d.register_prediction", spy)
    init = _init(turn_clip, method)
    method.initialize(init)
    assert seen == {"min_fitness": 0.0, "min_iou": 0.0}
    p = method.run_params
    assert method.status == "ok" and p["status"] == "ok" and p["passed"] is True
    # The defaults would have failed this registration.
    assert not (p["fitness"] >= img3d_register.FIT_MIN_FITNESS
                and p["silhouette_iou"] >= img3d_register.FIT_MIN_IOU)
    assert p["init_used"] in ("model_pose", "multistart") and p["pose_fit"] is not None
    assert np.asarray(p["T"]).shape == (4, 4) and p["registration_ms"] > 0
    assert method.startup_mesh is not None
    mask = np.asarray(turn_clip.input_masks(SRC)[1], bool)
    out = method.update(turn_clip.frame(1), mask, float(turn_clip.timestamps[1]))
    validate_output(out, mask, frame_shape=mask.shape)
    assert not out.lost and out.valid.any()
