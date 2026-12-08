"""``img3d_<model>_nudge`` (Exp 10 Task X5): the nudge job and its integration.

Unit tests drive a predicted sphere (radius ``R_UNIT``, at ``Z_UNIT`` in front of the
camera; object frame = C0) through the real job (``_build_depth_keyframe``) and the real
release path (``WorkerAdapter(DeferredWorker)`` -> ``_integrate_ready``). Their "update
depth" is a tests-only stub: the render of a larger concentric sphere, handed to the method
through ``init.frame_depth``, the slot the real ``dav2_rel_small`` depth uses. The depth
alignment (Open3D ICP) is pinned to the identity at a chosen fitness: these tests are about
the nudge, and a rigid ICP would partly absorb a concentric scale change.

The clip test runs both variants over the 36-frame turn-away clip (``long_turn_clip``) from
a cache mesh shrunk 5% on its frame-0-hidden half. As in ``test_exp10_img3d.py``, the Depth
Pro and update depths are tests-only stubs equal to the true depth; ground truth enters the
comparison only through ``shape_error``.
"""
import math
from types import SimpleNamespace

import cv2
import numpy as np
import open3d as o3d
import pytest
from scipy.spatial.transform import Rotation

from wrap3d.async_worker import DeferredWorker, Job, WorkerAdapter
from wrap3d.camera import Intrinsics, invert_pose, transform
from wrap3d.depth import DepthResult
from wrap3d.exp2.harness import true_object_mesh, true_pose
from wrap3d.keyframes import Keyframe, KeyframeStore
from wrap3d.mesh import Mesh, attach_obj_ref, reference_diagonal
from wrap3d.methods import Img3DMethod, MemoryMethod
from wrap3d.methods import memory as memory_mod
from wrap3d.methods.base import WrapOutput, validate_output
from wrap3d.methods import img3d as img3d_mod
from wrap3d.methods.img3d import (NUDGE_CAP_FRAC, NudgeField, NudgeKeyframeResult, _copy_mesh,
                                  nudge_displacements)
from wrap3d.metrics.shape import shape_error
from wrap3d.registration import RegResult
from wrap3d.render import Open3DRaycastRenderer

from test_exp10_img3d import MODEL, SRC, _init, _no_depthpro_surface, _write_cache

K_UNIT = Intrinsics(150.0, 150.0, 79.5, 59.5, 160, 120)
R_UNIT, Z_UNIT = 0.3, 2.0
FPS = 30.0
NOMINAL = {"depth_keyframe": 100.0}            # released 3 frames after launch at 30 fps
DELAY = math.ceil(NOMINAL["depth_keyframe"] * FPS / 1000)


# --- helpers --------------------------------------------------------------------------------

def _sphere(radius: float, center=(0.0, 0.0, 0.0), resolution: int = 30) -> Mesh:
    s = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=resolution)
    return Mesh(np.asarray(s.vertices) + np.asarray(center, float), np.asarray(s.triangles))


def _unit_sphere_inputs(radius_obs: float, resolution: int = 30):
    """A unit sphere, radial normals, front-half visibility and the sphere at ``radius_obs``."""
    V = _sphere(1.0, resolution=resolution).vertices
    n = V / np.linalg.norm(V, axis=1, keepdims=True)
    visible = V[:, 2] < 0                         # the half facing a camera on the -z side
    observed = np.where(visible[:, None], radius_obs * n, np.nan)
    return V, n, visible, observed


def _pin_registration(monkeypatch, fitness: float) -> None:
    """The depth job's alignment accepts the overlap at the identity with ``fitness``.

    Only the unit tests of the nudge pin it; ``test_alignment_*`` run the real one.
    """
    def register_update(self, source, target, max_dist):
        del self, source, target, max_dist
        return RegResult(np.eye(4), 1.0, float(fitness), 1e-3, 1.0, np.empty((0, 2), np.intp), 0.0)
    monkeypatch.setattr(img3d_mod.Img3DMethod, "_register_update", register_update)
    monkeypatch.setattr(memory_mod, "estimate_normals", lambda cloud, radius: cloud)


def _disc(radius: float, z: float, n: int = 48) -> Mesh:
    """A flat disc facing the camera at depth ``z``."""
    angles = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    rim = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(n, z)])
    vertices = np.vstack([[0.0, 0.0, z], rim])
    faces = np.column_stack([np.zeros(n, int), 1 + np.arange(n), 1 + (np.arange(n) + 1) % n])
    return Mesh(vertices, faces)


def _unit_method(tmp_path, monkeypatch, radius_obs: float, *, fitness: float | None = 1.0,
                 plate_radius: float | None = None, shift=(0.0, 0.0, 0.0), **kw):
    """A nudge method on a predicted sphere of radius R_UNIT, observing one of ``radius_obs``.

    ``plate_radius``: the observed scene also has a flat plate through the sphere's centre,
    so the mask reaches past the predicted sphere and the job meshes an extension there.
    ``shift``: the observed scene is translated by this. ``fitness=None``: the real alignment
    runs (not pinned). Returns ``(method, frame, mask)``; ``mask`` is the observed scene's
    silhouette.
    """
    if fitness is not None:
        _pin_registration(monkeypatch, fitness)
    m = Img3DMethod(MODEL, "nudge", mask_source=SRC, cache_root=tmp_path, **kw)
    m._K, m._Kmat = K_UNIT, K_UNIT.matrix()
    m._mesh = attach_obj_ref(_sphere(R_UNIT, (0.0, 0.0, Z_UNIT)))
    m.startup_mesh = _copy_mesh(m._mesh)
    m._nudge_diagonal = float(reference_diagonal(m.startup_mesh))
    m.status = "ok"
    m._placement, m._depth0 = None, None
    m._tile_origin, m._tile_world = np.zeros(3), 0.25
    scene = _sphere(radius_obs, (0.0, 0.0, Z_UNIT))
    if plate_radius is not None:
        scene = Mesh.merged([scene, _disc(plate_radius, Z_UNIT)])
    scene = Mesh(scene.vertices + np.asarray(shift, float), scene.faces)
    observed = Open3DRaycastRenderer().render(scene, np.eye(4), K_UNIT)
    depth = np.where(observed.hit, observed.depth, np.nan).astype(np.float32)

    def frame_depth(source, t):
        assert source == memory_mod.UPDATE_DEPTH_SOURCE
        return DepthResult(depth=depth, kind="metric_Z", model_id="test-stub", focal_px=None,
                           device="cpu", ms=0.0)

    m._init = SimpleNamespace(clip_id="unit", frame_index=lambda ts: int(round(ts * FPS)),
                              frame_depth=frame_depth)
    m.worker = WorkerAdapter(DeferredWorker(NOMINAL, fps=FPS))
    m._generation = 0
    front = m._mesh.vertices[m._mesh.vertices[:, 2] < Z_UNIT - 0.15]
    m.points3d = front[:20].copy()
    m.ids = np.arange(len(m.points3d))
    m.pts = np.zeros((len(m.points3d), 2), np.float32)
    m.heldout = np.zeros(len(m.points3d), bool)
    m.keyframes = KeyframeStore()
    m.keyframes.add(Keyframe(0, np.eye(4), np.zeros((len(front), 2)), np.zeros((len(front), 128)),
                             np.arange(len(front)), front.copy(), np.asarray(observed.hit, bool)))
    rng = np.random.default_rng(3)
    noise = rng.integers(0, 256, (K_UNIT.height, K_UNIT.width, 3), dtype=np.uint8)
    frame = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 1.5), None, 0, 255,
                          cv2.NORM_MINMAX)                  # blob texture: SIFT finds features
    return m, frame, np.asarray(observed.hit, bool)


def _submit(m, frame, mask, src_frame: int, pose: np.ndarray = np.eye(4)) -> None:
    """Launch the depth job on the current mesh, as ``_launch_update`` does."""
    snapshot = m._mesh
    pose = np.asarray(pose, float).copy()
    job = Job(kind="depth_keyframe", src_frame=src_frame, src_timestamp=src_frame / FPS,
              src_pose=pose, generation=int(m.worker.generation),
              fn=lambda: m._build_depth_keyframe(src_frame, frame, mask, pose, snapshot))
    assert m.worker.submit(job)


def _out() -> WrapOutput:
    return WrapOutput(np.zeros((1, 1, 2), np.float32), np.ones((1, 1), bool), pose=np.eye(4))


def _release(m, src_frame: int) -> WrapOutput:
    out = _out()
    m._integrate_ready((src_frame + DELAY) / FPS, out)
    out.events.extend(m.worker.drain_events())
    return out


# --- nudge_displacements ---------------------------------------------------------------------

@pytest.mark.parametrize("cap_frac", [0.05, 0.01])
def test_displacement_moves_toward_surface(cap_frac):
    """A unit sphere observed at radius 1.05 moves its visible side out by min(0.05, cap)."""
    V, n, visible, observed = _unit_sphere_inputs(1.05)
    diagonal = 2.0 * math.sqrt(3.0)
    d = nudge_displacements(V, n, visible, observed, diagonal, sigma_frac=0.02,
                            cap_frac=cap_frac)
    expected = min(0.05, cap_frac * diagonal)
    interior = V[:, 2] < -0.3                     # visible, and > 2 sigma from the hidden side
    radial = np.einsum("ij,ij->i", d, n)
    np.testing.assert_allclose(radial[interior], expected, rtol=0.01)
    np.testing.assert_allclose(np.linalg.norm(d[interior], axis=1), radial[interior], rtol=1e-3)
    far = V[:, 2] > 2 * 0.02 * diagonal           # no measured vertex within 2 sigma
    assert np.all(d[far] == 0)


def test_cap_and_reject():
    """Review Focus 4: no vertex moves more than the cap; a residual past reject moves nothing."""
    V, n, visible, _ = _unit_sphere_inputs(1.0)
    diagonal = 2.0 * math.sqrt(3.0)
    rng = np.random.default_rng(0)
    observed = V + (0.05 + rng.normal(0.0, 0.03, len(V)))[:, None] * n   # mostly kept
    observed[~visible] = np.nan
    for cap_frac in (0.001, 0.005, 0.01):
        d = nudge_displacements(V, n, visible, observed, diagonal, 0.05, cap_frac)
        assert np.linalg.norm(d, axis=1).max() <= cap_frac * diagonal * (1 + 1e-12)
        assert np.linalg.norm(d, axis=1).max() > 0.5 * cap_frac * diagonal

    # Every residual (0.2) is beyond reject_frac * diagonal (0.104): nothing moves.
    _, _, _, too_far = _unit_sphere_inputs(1.2)
    d = nudge_displacements(V, n, visible, too_far, diagonal, 0.05, 0.05)
    assert np.all(d == 0)

    # Rejected residuals don't contribute: x < 0 is observed too far (rejected), x > 0 at
    # 1.05 (kept). Vertices more than 2 sigma from any kept residual stay put.
    mixed = np.where((V[:, 0] < 0)[:, None], 1.2 * n, 1.05 * n)
    mixed[~visible] = np.nan
    sigma_frac = 0.02
    d = nudge_displacements(V, n, visible, mixed, diagonal, sigma_frac, 0.05)
    assert np.all(d[V[:, 0] < -2 * sigma_frac * diagonal] == 0)
    assert np.all(np.linalg.norm(d[(V[:, 0] > 0.3) & (V[:, 2] < -0.3)], axis=1) > 0.04)


def _dense_field(field_: NudgeField, points: np.ndarray) -> np.ndarray:
    """The original O(queries x sources) evaluation of the field (reference for the fast path)."""
    points = np.asarray(points, float)
    out = np.zeros_like(points)
    finite = np.isfinite(points).all(axis=1)
    if len(field_.sources):
        d2 = ((points[finite][:, None, :] - field_.sources[None, :, :]) ** 2).sum(axis=2)
        w = np.where(d2 <= (2 * field_.sigma) ** 2, np.exp(-0.5 * d2 / field_.sigma ** 2), 0.0)
        total = w.sum(axis=1)
        ok = total > 0
        rows = np.flatnonzero(finite)[ok]
        out[rows] = (w[ok] @ field_.residuals) / total[ok, None]
    norms = np.linalg.norm(out, axis=1)
    over = norms > field_.cap
    out[over] *= (field_.cap / norms[over])[:, None]
    return out


@pytest.mark.parametrize("sigma_frac", [0.02, 0.05, 0.10])
@pytest.mark.parametrize("chunk_entries", [4_000_000, 500])
def test_radius_limited_field_matches_dense(monkeypatch, sigma_frac, chunk_entries):
    """The cube-blocked evaluation equals the dense evaluation (also in small chunks)."""
    monkeypatch.setattr(img3d_mod, "_FIELD_CHUNK_ENTRIES", chunk_entries)
    rng = np.random.default_rng(11)
    V = rng.uniform(-1.0, 1.0, (1500, 3))
    n = rng.normal(size=(1500, 3))
    visible = rng.random(1500) < 0.6
    observed = V + rng.normal(0.0, 0.05, (1500, 3))
    observed[rng.random(1500) < 0.1] = np.nan
    diagonal = float(np.linalg.norm(np.ptp(V, axis=0)))
    field_, counts = img3d_mod.nudge_field(V, n, visible, observed, diagonal, sigma_frac, 0.03)
    assert counts["n_rejected"] > 0 and len(field_.sources) > 100
    queries = np.vstack([V, rng.uniform(-2.0, 2.0, (300, 3)), np.full((2, 3), np.nan)])
    fast = field_(queries)
    np.testing.assert_allclose(fast, _dense_field(field_, queries), rtol=0, atol=1e-9)
    assert (np.linalg.norm(fast, axis=1) > 0).sum() > 500
    np.testing.assert_allclose(nudge_displacements(V, n, visible, observed, diagonal, sigma_frac,
                                                   0.03), fast[:len(V)], rtol=0, atol=1e-12)


def test_nudge_parameters_and_name(tmp_path):
    m = Img3DMethod(MODEL, "nudge", mask_source=SRC, cache_root=tmp_path, nudge_cap_frac=0.01)
    assert m.name == "img3d_sam3d_nudge"
    assert m.run_params["nudge_cap_frac"] == 0.01 and m.run_params["nudge_sigma_frac"] == 0.05
    assert m.run_params["nudge_reject_frac"] == 0.03
    with pytest.raises(ValueError, match="nudge"):
        Img3DMethod(MODEL, "fixed", mask_source=SRC, cache_root=tmp_path, nudge_cap_frac=0.01)
    assert "nudge_cap_frac" not in Img3DMethod(MODEL, "fixed", mask_source=SRC,
                                               cache_root=tmp_path).run_params


# --- the job and its integration -------------------------------------------------------------

def test_nudge_moves_mesh_tracks_and_keyframes(tmp_path, monkeypatch):
    m, frame, mask = _unit_method(tmp_path, monkeypatch, R_UNIT * 1.02)
    before = m._mesh.vertices.copy()
    tracks = m.points3d.copy()
    kf_points = m.keyframes.all()[0].points_obj.copy()
    _submit(m, frame, mask, 2)
    assert m._integrate_ready((2 + DELAY - 1) / FPS, _out()) is False     # not released yet
    out = _release(m, 2)

    assert "keyframe_added" in out.events
    (event,) = [e for e in out.events if e.startswith("mesh_nudged:")]
    n_moved = int(event.split(":")[1])
    info = out.diagnostics["nudge"]
    assert n_moved > 50 and info["n_moved"] == n_moved and info["skip"] is None
    assert m._geometry_moved
    n = len(before)
    moved = m._mesh.vertices[:n] - before
    center = np.array([0.0, 0.0, Z_UNIT])
    radial = np.einsum("ij,ij->i", moved, (before - center) / R_UNIT)
    front = before[:, 2] < Z_UNIT - 0.2
    # Toward the observed surface (0.006 out), a little less after Gaussian averaging.
    assert np.all(radial[front] > 0.8 * 0.02 * R_UNIT)
    assert np.all(radial[front] < 1.02 * 0.02 * R_UNIT)
    assert np.all(np.linalg.norm(moved, axis=1) <= NUDGE_CAP_FRAC * m._nudge_diagonal + 1e-12)
    assert info["max_disp_frac"] == pytest.approx(np.linalg.norm(moved, axis=1).max()
                                                  / m._nudge_diagonal)
    assert info["mesh_stretch"]["n_faces"] == len(m.startup_mesh.faces)
    assert info["mesh_stretch"]["n_flipped"] == 0
    assert info["integration_ms"] >= 0 and info["field_ms"] >= 0 and info["job_nudge_ms"] >= 0
    # Texture coordinates stay with the vertices' creation-time positions.
    np.testing.assert_array_equal(m._mesh.attributes["obj_ref"][:n], before)
    # Tracks and keyframe points move with the same field.
    result_field = _field_from_job(tmp_path, monkeypatch)
    np.testing.assert_allclose(m.points3d, tracks + result_field(tracks), atol=1e-12)
    kf0 = [kf for kf in m.keyframes.all() if kf.frame == 0][0]
    np.testing.assert_allclose(kf0.points_obj, kf_points + result_field(kf_points), atol=1e-12)
    assert np.linalg.norm(m.points3d - tracks, axis=1).min() > 0.5 * 0.02 * R_UNIT


def _field_from_job(tmp_path, monkeypatch):
    """The displacement field the same job computes (deterministic) on a fresh method."""
    m, frame, mask = _unit_method(tmp_path, monkeypatch, R_UNIT * 1.02)
    value = m._build_depth_keyframe(2, frame, mask, np.eye(4), m._mesh)
    assert isinstance(value, NudgeKeyframeResult) and value.displacement_field is not None
    return value.displacement_field


@pytest.mark.parametrize(("radius_obs", "fitness", "reason"), [
    (R_UNIT * 1.02, 0.3, "diverged"),           # far below its pre-ICP overlap (~1.0)
    (R_UNIT * 1.2, 1.0, "mostly_rejected"),     # aligned, but residuals beyond 3% of diag
    (R_UNIT * 1.02, 0.85, "low_fitness"),       # below NUDGE_MIN_FITNESS = 0.9 (ruling R15)
    (R_UNIT * 1.02, 0.0, "diverged"),           # no pair left after ICP, high identity overlap
])
def test_low_fitness_no_nudge(tmp_path, monkeypatch, radius_obs, fitness, reason):
    """Review Focus 4: a keyframe whose depth disagrees moves nothing, and says why."""
    m, frame, mask = _unit_method(tmp_path, monkeypatch, radius_obs, fitness=fitness)
    before = m._mesh.vertices.copy()
    tracks = m.points3d.copy()
    _submit(m, frame, mask, 2)
    out = _release(m, 2)

    assert "keyframe_added" in out.events                 # Exp 5's work still lands
    assert f"nudge_skipped:{reason}" in out.events
    assert not [e for e in out.events if e.startswith("mesh_nudged")]
    assert out.diagnostics["nudge"]["skip"] == reason
    assert out.diagnostics["nudge"]["fitness"] == pytest.approx(fitness)
    np.testing.assert_array_equal(m._mesh.vertices[:len(before)], before)
    np.testing.assert_array_equal(m.points3d, tracks)
    assert not m._geometry_moved


def test_stale_nudge_discarded(tmp_path, monkeypatch):
    """Review Focus 3: a relocalization between submit and release discards the nudge."""
    m, frame, mask = _unit_method(tmp_path, monkeypatch, R_UNIT * 1.02)
    before = m._mesh.vertices.copy()
    _submit(m, frame, mask, 2)
    # What MemoryMethod._on_lost does on a loss and a successful relocalization.
    m.worker.mark_lost(3)
    m.worker.clear_lost()
    m._generation = int(m.worker.generation)
    out = _release(m, 2)

    assert out.events == ["async_discarded:generation"]
    assert "nudge" not in out.diagnostics
    np.testing.assert_array_equal(m._mesh.vertices, before)
    assert len(m.keyframes.all()) == 1 and not m._geometry_moved


def test_nudge_after_extension_applies_to_snapshot(tmp_path, monkeypatch):
    """Review Focus 3: vertices appended after the job's snapshot are not moved by it."""
    m, frame, mask = _unit_method(tmp_path, monkeypatch, R_UNIT * 1.02)
    n_snapshot = len(m._mesh.vertices)
    _submit(m, frame, mask, 2)
    # A surface extension lands while the nudge is in flight (as an earlier job's would).
    ext = attach_obj_ref(_sphere(0.05, (0.0, -0.32, Z_UNIT - 0.05), resolution=6))
    ext = Mesh(ext.vertices, ext.faces, {**ext.attributes,
                                         "uv_ref": np.full((len(ext.vertices), 2), np.nan)})
    m._mesh = Mesh.merged([m._mesh, ext])
    snapshot_before = m._mesh.vertices[:n_snapshot].copy()
    out = _release(m, 2)

    assert any(e.startswith("mesh_nudged:") for e in out.events)
    assert out.diagnostics["nudge"]["n_snapshot"] == n_snapshot
    assert np.abs(m._mesh.vertices[:n_snapshot] - snapshot_before).max() > 1e-3
    n_ext = len(ext.vertices)
    np.testing.assert_array_equal(m._mesh.vertices[n_snapshot:n_snapshot + n_ext], ext.vertices)
    np.testing.assert_array_equal(m._mesh.attributes["obj_ref"][n_snapshot:n_snapshot + n_ext],
                                  ext.vertices)


def test_texture_coords_unchanged_by_nudge(tmp_path, monkeypatch):
    """At a fixed pixel on the nudged surface, displayed obj_xyz is the interpolated obj_ref."""
    m, frame, mask = _unit_method(tmp_path, monkeypatch, R_UNIT * 1.02)
    _submit(m, frame, mask, 2)
    _release(m, 2)
    assert m._geometry_moved
    r = m.renderer.render(m._mesh, np.eye(4), K_UNIT)
    diag = {}
    out = m._render_output(r, np.ones((K_UNIT.height, K_UNIT.width), bool), np.eye(4), diag)
    y, x = 60, 80                                          # the sphere's centre pixel
    assert out.valid[y, x] and diag["obj_ref_fallback_px"] == 0
    face = m._mesh.faces[r.tri_id[y, x]]
    b1, b2 = r.bary[y, x]
    obj_ref = m._mesh.attributes["obj_ref"][face]
    expected = (1 - b1 - b2) * obj_ref[0] + b1 * obj_ref[1] + b2 * obj_ref[2]
    np.testing.assert_allclose(out.obj_xyz[y, x], expected, atol=1e-9)
    moved = r.obj_xyz[y, x]                                 # the ray hit on the moved mesh
    assert np.linalg.norm(moved - expected) > 0.5 * 0.02 * R_UNIT
    normal = np.cross(obj_ref[1] - obj_ref[0], obj_ref[2] - obj_ref[0])
    normal /= np.linalg.norm(normal)
    assert abs(abs(float(out.normals_obj[y, x] @ normal)) - 1.0) < 1e-6


def _spy_job(m) -> dict:
    """Record each job's result and its keyframe points as the job returned them."""
    captured = {}
    build = m._build_depth_keyframe

    def spy(*args):
        value = build(*args)
        captured["value"] = value
        captured["points"] = value.keyframe.points_obj.copy()
        return value
    m._build_depth_keyframe = spy
    return captured


def test_keyframe_points_on_own_extension_not_nudged(tmp_path, monkeypatch):
    """Minor 1: the job's new keyframe points on its own (un-nudged) extension stay put."""
    m, frame, mask = _unit_method(tmp_path, monkeypatch, R_UNIT * 1.02, plate_radius=0.45)
    captured = _spy_job(m)
    _submit(m, frame, mask, 2)
    out = _release(m, 2)
    value = captured["value"]
    assert any(e.startswith("surface_extended:") for e in out.events)
    on_ext = value.keyframe_on_extension
    assert on_ext is not None and 0 < on_ext.sum() < len(on_ext)
    assert out.diagnostics["nudge"]["n_keyframe_points_on_extension"] == int(on_ext.sum())
    original = captured["points"]
    # Unflagged points lie on the predicted sphere (every bilinear tap on a snapshot face).
    centre = np.array([0.0, 0.0, Z_UNIT])
    assert np.all(np.abs(np.linalg.norm(original[~on_ext] - centre, axis=1) - R_UNIT) < 2e-3)
    (kf,) = [k for k in m.keyframes.all() if k is value.keyframe]
    np.testing.assert_array_equal(kf.points_obj[on_ext], original[on_ext])
    expected = original[~on_ext] + value.displacement_field(original[~on_ext])
    np.testing.assert_allclose(kf.points_obj[~on_ext], expected, atol=1e-12)
    assert np.abs(kf.points_obj[~on_ext] - original[~on_ext]).max() > 1e-3


def test_keyframe_too_small_keeps_job_skip_reason(tmp_path, monkeypatch):
    """Minor 2: a too-small keyframe's skip still reports the job's own reason."""
    m, _, mask = _unit_method(tmp_path, monkeypatch, R_UNIT * 1.02, fitness=0.85)
    flat = np.full((K_UNIT.height, K_UNIT.width, 3), 128, np.uint8)   # no SIFT features
    _submit(m, flat, mask, 2)
    out = _release(m, 2)
    assert "keyframe_added" not in out.events
    assert "nudge_skipped:keyframe_too_small" in out.events
    info = out.diagnostics["nudge"]
    assert info["skip"] == "keyframe_too_small" and info["job_skip"] == "low_fitness"
    assert info["fitness"] == pytest.approx(0.85)


# --- the depth alignment (not pinned; ruling R15) --------------------------------------------

K_ALIGN = Intrinsics(600.0, 600.0, 319.5, 239.5, 640, 480)


def _smooth_sphere() -> Mesh:
    """A smooth sphere 0.5 m away: the ill-conditioned case for 6-DOF point-to-plane ICP."""
    return _sphere(0.15, (0.0, 0.0, 0.5), resolution=60)


def _align(method, mesh: Mesh, depth: np.ndarray, mask: np.ndarray):
    """``method._align_update_depth`` at the identity pose with ``depth`` as update depth."""
    def frame_depth(source, t):
        assert source == memory_mod.UPDATE_DEPTH_SOURCE
        return DepthResult(depth=np.asarray(depth, np.float32), kind="metric_Z",
                           model_id="test-stub", focal_px=None, device="cpu", ms=0.0)
    method._K = K_ALIGN
    method._init = SimpleNamespace(clip_id="align", frame_depth=frame_depth)
    frame = np.zeros((K_ALIGN.height, K_ALIGN.width, 3), np.uint8)
    return method._align_update_depth(0, frame, mask, np.eye(4), mesh)


def _rendered_depth(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    r = Open3DRaycastRenderer().render(mesh, np.eye(4), K_ALIGN)
    hit = np.asarray(r.hit, bool)
    return np.where(hit, r.depth, np.nan), hit


@pytest.mark.parametrize("relief", [0.99, 1.01])
def test_alignment_on_smooth_mesh_at_true_pose(tmp_path, relief):
    """The mesh's own render with a 1% relief change, at the exact pose: aligned, not slid.

    The same input through Exp 5's 6-DOF point-to-plane (``MemoryMethod._register_update``,
    what img3d used before ruling R15) slides off the exact pose. The second half asserts
    that, so this fixture stays a witness of the bug (on the tuning clip's SAM 3D mesh the
    6-DOF slide was 1.5% / 0.6 deg here, and fitness 0.0 on real update depth).
    """
    mesh = _smooth_sphere()
    depth, hit = _rendered_depth(mesh)
    centre = np.nanmedian(depth)
    update = centre + relief * (depth - centre)
    alignment = _align(Img3DMethod(MODEL, "nudge", mask_source=SRC, cache_root=tmp_path), mesh,
                       update, hit)
    report = alignment.report()
    assert alignment.fitness >= img3d_mod.NUDGE_MIN_FITNESS
    assert report["correction_t_frac"] < 0.01 and report["correction_rot_deg"] == 0.0
    assert report["identity_fitness"] == pytest.approx(1.0) and report["icp_ran"]

    old = _align(MemoryMethod("keyframes", schedule="triggered"), mesh, update, hit).report()
    assert old["identity_fitness"] == pytest.approx(1.0)
    assert old["correction_t_frac"] >= 0.01 or old["correction_rot_deg"] > 1.0, old


@pytest.mark.parametrize(("report", "fitness", "reason"), [
    ({"icp_ran": False, "identity_fitness": 0.9}, 0.0, "too_few_points"),
    ({"icp_ran": True, "identity_fitness": 0.9}, 0.0, "diverged"),
    ({"icp_ran": True, "identity_fitness": 0.95}, 0.6, "diverged"),   # partial divergence
    ({"icp_ran": True, "identity_fitness": 0.5}, 0.75, "low_fitness"),
    ({"icp_ran": True, "identity_fitness": 0.5, "correction_t_across_frac": 0.031}, 0.95, "slid"),
    ({"icp_ran": True, "identity_fitness": 0.5, "correction_t_across_frac": 0.029,
      "correction_t_along_frac": -0.15}, 0.95, None),     # along-ray drift is not gated
])
def test_alignment_skip_reasons(report, fitness, reason):
    assert img3d_mod._alignment_skip(fitness, report) == reason


def test_slide_across_ray_skipped(tmp_path, monkeypatch):
    """R17: a depth slid across the viewing ray by more than 3% of the diagonal: no nudge, no
    extension, ``slid`` (real alignment, not pinned)."""
    diagonal = float(reference_diagonal(_sphere(R_UNIT)))
    m, frame, mask = _unit_method(tmp_path, monkeypatch, R_UNIT * 1.02, fitness=None,
                                  shift=(0.045 * diagonal, 0.0, 0.0))
    _submit(m, frame, mask, 2)
    out = _release(m, 2)
    info = out.diagnostics["nudge"]
    assert info["fitness"] >= img3d_mod.NUDGE_MIN_FITNESS, info
    assert info["correction_t_across_frac"] > img3d_mod.NUDGE_MAX_SLIDE_FRAC, info
    assert abs(info["correction_t_along_frac"]) < 0.01, info
    assert "nudge_skipped:slid" in out.events and "alignment_slid" in out.events
    assert not any(e.startswith(("mesh_nudged", "surface_extended")) for e in out.events)
    assert not m._geometry_moved
    k = out.diagnostics["last_depth_keyframe"]
    assert k["correction_t_across_frac"] == pytest.approx(info["correction_t_across_frac"])


def test_drift_along_ray_not_slid(tmp_path, monkeypatch):
    """R17: depth drift along the viewing ray (here 4% of the diagonal) is logged, not gated."""
    diagonal = float(reference_diagonal(_sphere(R_UNIT)))
    m, frame, mask = _unit_method(tmp_path, monkeypatch, R_UNIT * 1.02, fitness=None,
                                  shift=(0.0, 0.0, 0.04 * diagonal))
    _submit(m, frame, mask, 2)
    out = _release(m, 2)
    info = out.diagnostics["nudge"]
    assert info["fitness"] >= img3d_mod.NUDGE_MIN_FITNESS, info
    assert info["correction_t_along_frac"] < -0.03, info     # moved back toward the camera
    assert info["correction_t_across_frac"] < 0.005, info
    assert "alignment_slid" not in out.events and info["skip"] is None
    assert any(e.startswith("mesh_nudged:") for e in out.events)


def test_alignment_recovers_translated_depth(tmp_path):
    """An update depth shifted by 2% of the diagonal is moved back onto the mesh."""
    mesh = _smooth_sphere()
    diagonal = float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
    shift = 0.02 * diagonal * np.array([0.8, -0.36, 0.48])
    depth, hit = _rendered_depth(Mesh(mesh.vertices + shift, mesh.faces))
    alignment = _align(Img3DMethod(MODEL, "fixed", mask_source=SRC, cache_root=tmp_path), mesh,
                       depth, hit)
    assert alignment.fitness >= 0.99
    np.testing.assert_allclose(alignment.correction[:3, 3], -shift, atol=0.001 * diagonal)
    np.testing.assert_array_equal(alignment.correction[:3, :3], np.eye(3))


def _exp5_align_reference(method, frame_index, frame, mask, pose, mesh_snapshot):
    """``MemoryMethod._align_update_depth`` as it was before the ``_register_update`` hook."""
    from wrap3d.pointcloud import estimate_normals, masked_cloud, voxel_downsample
    depth = np.asarray(method._init.frame_depth(memory_mod.UPDATE_DEPTH_SOURCE, frame_index).depth,
                       float)
    rendered = Open3DRaycastRenderer(cache_size=2).render(mesh_snapshot, pose, method._K)
    overlap = (mask & rendered.hit & np.isfinite(depth) & np.isfinite(rendered.depth)
               & (depth > 0) & (rendered.depth > 0))
    diagonal = max(float(np.linalg.norm(np.ptp(mesh_snapshot.vertices, axis=0))), 1e-3)
    voxel = max(diagonal * 0.01, 1e-4)
    max_dist = max(diagonal * 0.03, 1e-3)
    normal_radius = max(diagonal * memory_mod.EXTENSION_MAX_NORMAL_RADIUS_FRAC, voxel * 2.0)
    source = voxel_downsample(masked_cloud(depth, overlap, method._K, rgb=frame,
                                           erode_px=0, grad_thresh=3.0), voxel)
    target = voxel_downsample(masked_cloud(rendered.depth, overlap, method._K,
                                           erode_px=0, grad_thresh=3.0), voxel)
    fitness, rmse, correction = 0.0, float("nan"), np.eye(4)
    if min(len(source.points), len(target.points)) >= 30:
        target = estimate_normals(target, normal_radius)
        aligned = memory_mod.register(source, target, "p2plane", np.eye(4), max_dist=max_dist,
                                      iters=30)
        fitness, rmse = float(aligned.fitness), float(aligned.rmse)
        if np.isfinite(aligned.T).all():
            correction = aligned.T
    return fitness, rmse, correction, len(source.points)


@pytest.mark.parametrize("relief", [1.0, 0.97, 0.85])
def test_memory_method_alignment_unchanged(relief):
    """MemoryMethod (Exp 5/6, BATracker) still runs its 6-DOF point-to-plane alignment."""
    mesh = _sphere(0.15, (0.0, 0.0, 0.5), resolution=30)
    mesh = Mesh(mesh.vertices * [1.0, 0.8, 0.66] + [0.0, 0.0, 0.17], mesh.faces)   # ellipsoid
    depth, hit = _rendered_depth(Mesh(mesh.vertices + [0.004, -0.002, 0.003], mesh.faces))
    centre = np.nanmedian(depth)
    depth = centre + relief * (depth - centre)
    method = MemoryMethod("keyframes", schedule="triggered")
    alignment = _align(method, mesh, depth, hit)
    frame = np.zeros((K_ALIGN.height, K_ALIGN.width, 3), np.uint8)
    fitness, rmse, correction, n = _exp5_align_reference(method, 0, frame, hit, np.eye(4), mesh)
    assert alignment.fitness == pytest.approx(fitness, abs=1e-9)
    assert alignment.rmse == pytest.approx(rmse, abs=1e-9, nan_ok=True)
    np.testing.assert_allclose(alignment.correction, correction, atol=1e-9)
    assert alignment.overlap_points == n
    assert MemoryMethod._extension_min_fitness == memory_mod.EXTENSION_MIN_FITNESS == 0.6
    assert Img3DMethod._extension_min_fitness == img3d_mod.NUDGE_MIN_FITNESS == 0.9


def test_alignment_report_logged(tmp_path, monkeypatch):
    """Pre-ICP overlap and the correction size reach both diagnostics."""
    m, frame, mask = _unit_method(tmp_path, monkeypatch, R_UNIT * 1.02)
    _submit(m, frame, mask, 2)
    out = _release(m, 2)
    for diag in (out.diagnostics["last_depth_keyframe"], out.diagnostics["nudge"]):
        assert diag["identity_fitness"] > 0.9
        assert diag["correction_rot_deg"] == 0.0 and diag["correction_t_frac"] == 0.0


# --- on the long turn-away clip --------------------------------------------------------------

def _shrink_hidden_half(clip, frac: float = 0.05) -> Mesh:
    """The true object mesh with its frame-0-far half pulled 5% toward the centroid.

    A ramp over 10% of the depth extent joins the halves (no tear).
    """
    mesh = true_object_mesh(clip)
    T0 = true_pose(clip, 0)
    c0 = transform(T0, mesh.vertices)
    centre = c0.mean(axis=0)
    ramp = np.clip((c0[:, 2] - centre[2]) / (0.1 * np.ptp(c0[:, 2])), 0.0, 1.0)
    shrunk = centre + (1.0 - frac * ramp)[:, None] * (c0 - centre)
    return Mesh(transform(invert_pose(T0), shrunk), mesh.faces)


def _run_with_worker(clip, method, init):
    """The offline runner's loop: a deferred worker, prefetch around each update."""
    worker = WorkerAdapter(DeferredWorker(NOMINAL))
    method.worker = worker
    method.initialize(init)
    masks = clip.input_masks(SRC)
    outs = []
    for t in range(clip.n_frames):
        mask = np.asarray(masks[t], bool)
        worker.prefetch(t, frame_waiting=True)
        out = method.update(clip.frame(t), mask, float(clip.timestamps[t]))
        worker.prefetch(t, frame_waiting=True)
        out.events.extend(worker.drain_events())
        validate_output(out, mask, frame_shape=mask.shape)
        outs.append(out)
    return outs


def _true_update_depth(clip):
    """Tests-only stub for ``dav2_rel_small``: the true depth of frame ``t``."""
    def frame_depth(source, t):
        assert source == memory_mod.UPDATE_DEPTH_SOURCE
        return DepthResult(depth=clip.dense_gt.frame(t).depth.astype(np.float32),
                           kind="metric_Z", model_id="test-stub", focal_px=None, device="cpu",
                           ms=0.0)
    return frame_depth


@pytest.fixture(scope="module")
def shrunk_runs(long_turn_clip, tmp_path_factory):
    """Both variants over the long turn-away clip from a hidden-half-shrunk cache mesh."""
    clip = long_turn_clip
    root = tmp_path_factory.mktemp("img3d_shrunk")
    _write_cache(root, clip, _shrink_hidden_half(clip))
    runs = {}
    with pytest.MonkeyPatch.context() as mp:
        _no_depthpro_surface(mp)
        for correction in ("fixed", "nudge"):
            method = Img3DMethod(MODEL, correction, mask_source=SRC, cache_root=root)
            init = _init(clip, method)
            init.frame_depth = _true_update_depth(clip)
            runs[correction] = (method, _run_with_worker(clip, method, init), init)
    return runs


def _final_shape(clip, method, init) -> dict:
    T0 = true_pose(clip, 0)
    true_mesh = true_object_mesh(clip)
    true_c0 = Mesh(transform(T0, true_mesh.vertices), true_mesh.faces)
    n0 = len(method.startup_mesh.vertices)
    pred = Mesh(method._mesh.vertices[:n0], method.startup_mesh.faces)
    return shape_error(pred, true_c0, np.eye(4), init.K, clip.dense_gt.frame(0).depth)


def test_nudge_on_clip_respects_gates(shrunk_runs, long_turn_clip):
    """Both variants over the turn-away clip from a hidden-half-shrunk cache.

    PnP on this 160x120 clip is 14-19 deg off by the first job (x7-nudge-debug.md shows the
    same on the tuning clip), so the R15/R17 gates reject the jobs: the first as ``slid``
    (its translation absorbs the pose error across the ray), later ones as ``low_fitness``.
    The hidden-side improvement is tested at a known pose
    (``test_nudge_reduces_hidden_shape_error_at_known_pose``). Here: every applied nudge
    passed the gates, every skip is named, and the nudge doesn't make the hidden side worse.
    """
    fixed, fixed_outs, fixed_init = shrunk_runs["fixed"]
    nudge, nudge_outs, nudge_init = shrunk_runs["nudge"]
    assert fixed.status == nudge.status == "ok"
    np.testing.assert_array_equal(fixed.startup_mesh.vertices, nudge.startup_mesh.vertices)
    events = [e for out in nudge_outs for e in out.events]
    assert not [e for e in events if e.startswith("async_error")]
    assert not any(e.startswith(("mesh_nudged", "nudge_skipped"))
                   for out in fixed_outs for e in out.events)
    assert not fixed._geometry_moved
    # Both variants launch the same first depth job (same Exp 5 job and schedule).
    first = [next(t for t, out in enumerate(outs) if "keyframe_update_started" in out.events)
             for outs in (fixed_outs, nudge_outs)]
    assert first[0] == first[1]
    reasons = {"low_fitness", "diverged", "too_few_points", "slid", "mostly_rejected",
               "no_measured_vertices", "keyframe_too_small"}
    n_jobs = 0
    for out in nudge_outs:
        info = out.diagnostics.get("nudge")
        if info is None:
            continue
        n_jobs += 1
        if info["skip"] is None:
            assert info["fitness"] >= img3d_mod.NUDGE_MIN_FITNESS
            assert info["correction_t_across_frac"] <= img3d_mod.NUDGE_MAX_SLIDE_FRAC
        else:
            assert info["skip"] in reasons and f"nudge_skipped:{info['skip']}" in out.events
    assert n_jobs >= 3
    err_fixed = _final_shape(long_turn_clip, fixed, fixed_init)
    err_nudge = _final_shape(long_turn_clip, nudge, nudge_init)
    assert err_nudge["hidden0"]["median"] <= err_fixed["hidden0"]["median"] * 1.02, \
        (err_fixed, err_nudge)
    np.testing.assert_array_equal(nudge._mesh.attributes["obj_ref"][:len(nudge.startup_mesh.vertices)],
                                  nudge.startup_mesh.vertices)


def test_nudge_reduces_hidden_shape_error_at_known_pose(tmp_path, monkeypatch):
    """A sphere whose frame-0-far half is 5% too small, seen side-on (rotated 90 deg about y)
    with exact depth: the real alignment passes the gates and the nudge brings the hidden
    half closer to the true sphere (``shape_error`` hidden0). ``fixed`` would keep it."""
    centre = np.array([0.0, 0.0, Z_UNIT])
    true = _sphere(R_UNIT, centre)
    offset = true.vertices - centre
    ramp = np.clip(offset[:, 2] / (0.1 * R_UNIT), 0.0, 1.0)         # far half, smooth seam
    shrunk = Mesh(centre + (1.0 - 0.05 * ramp)[:, None] * offset, true.faces)
    m, _, _ = _unit_method(tmp_path, monkeypatch, R_UNIT, fitness=None)
    m._mesh = attach_obj_ref(shrunk)
    m.startup_mesh = _copy_mesh(m._mesh)
    m._nudge_diagonal = float(reference_diagonal(m.startup_mesh))
    to_c = np.eye(4); to_c[:3, 3] = -centre
    back = np.eye(4); back[:3, 3] = centre
    turn = np.eye(4)
    turn[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    pose = back @ turn @ to_c                                          # C0 -> side-on camera
    observed = Open3DRaycastRenderer().render(true, pose, K_UNIT)
    depth = np.where(observed.hit, observed.depth, np.nan).astype(np.float32)
    m._init.frame_depth = lambda source, t: DepthResult(
        depth=depth, kind="metric_Z", model_id="test-stub", focal_px=None, device="cpu", ms=0.0)
    rng = np.random.default_rng(5)
    frame = cv2.normalize(cv2.GaussianBlur(rng.integers(0, 256, (K_UNIT.height, K_UNIT.width, 3),
                                                        dtype=np.uint8), (0, 0), 1.5),
                          None, 0, 255, cv2.NORM_MINMAX)
    _submit(m, frame, np.asarray(observed.hit, bool), 2, pose=pose)
    out = _release(m, 2)
    info = out.diagnostics["nudge"]
    assert info["skip"] is None, info
    assert info["correction_t_across_frac"] <= img3d_mod.NUDGE_MAX_SLIDE_FRAC

    depth0 = Open3DRaycastRenderer().render(true, np.eye(4), K_UNIT).depth
    n0 = len(shrunk.vertices)
    before = shape_error(shrunk, true, np.eye(4), K_UNIT, depth0)
    after = shape_error(Mesh(m._mesh.vertices[:n0], shrunk.faces), true, np.eye(4), K_UNIT,
                        depth0)
    # Overall hidden0 (the side view sees about half of the hidden half) improves ...
    assert after["hidden0"]["median"] < 0.97 * before["hidden0"]["median"], (before, after)
    assert after["visible0"]["median"] < 0.002, after
    # ... and so does the radius error on the part of the hidden half this view sees. Only
    # modestly: half the view is the true sphere, so the translation-only alignment absorbs
    # part of the one-sided shrink (t ~1.6% of the diagonal here) before the nudge sees it.
    seen = (offset[:, 2] > 0.1 * R_UNIT) & (
        np.einsum("ij,ij->i", (pose[:3, :3] @ offset.T).T,
                  -transform(pose, true.vertices)) > 0.3 * R_UNIT * Z_UNIT)
    radial_before = np.abs(np.linalg.norm(shrunk.vertices - centre, axis=1) - R_UNIT)[seen]
    radial_after = np.abs(np.linalg.norm(m._mesh.vertices[:n0] - centre, axis=1) - R_UNIT)[seen]
    assert seen.sum() > 50
    assert np.median(radial_after) < 0.97 * np.median(radial_before), \
        (np.median(radial_before), np.median(radial_after))
