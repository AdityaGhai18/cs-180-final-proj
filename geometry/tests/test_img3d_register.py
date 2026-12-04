import numpy as np
import open3d as o3d
import pytest
from scipy.spatial.transform import Rotation

from wrap3d.camera import Intrinsics, make_pose, rotation_angle_deg, transform
from wrap3d.img3d_register import N_ORIENTATIONS, register_prediction
from wrap3d.mesh import Mesh
from wrap3d.render import Open3DRaycastRenderer
from wrap3d.synthetic.generate import object_mesh

K = Intrinsics(150.0, 150.0, 80.0, 60.0, 160, 120)
MODEL_SCALE = 0.5
RUNTIME_BUDGET_MS = 20_000


def _sim(R, s, t):
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


def _decompose(T):
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    return T[:3, :3] / s, s


def _errors(T, truth):
    R, s = _decompose(T)
    Rt, st = _decompose(truth)
    return rotation_angle_deg(R @ Rt.T), abs(s / st - 1.0)


def _render_scene(true, K_):
    R_obj = Rotation.from_euler("xyz", [8, 12, -6], degrees=True).as_matrix()
    T_cam_obj = make_pose(R_obj, np.array([0.02, -0.01, 0.6]))
    out = Open3DRaycastRenderer().render(true, T_cam_obj, K_)
    return T_cam_obj, out.depth.astype(float), out.hit


@pytest.fixture(scope="module")
def scene():
    true = object_mesh("asymmetric")
    # Fixture pose: a mild tilt, chosen so the nearest cube rotation start is within
    # about 15 degrees and the near-spherical asymmetric mesh stays in the ICP basin.
    R_obj = Rotation.from_euler("xyz", [8, 12, -6], degrees=True).as_matrix()
    T_cam_obj = make_pose(R_obj, np.array([0.02, -0.01, 0.6]))
    out = Open3DRaycastRenderer().render(true, T_cam_obj, K)
    # The model mesh is the true object in another frame and at another scale.
    return true, T_cam_obj, out.depth.astype(float), out.hit


def _model(true, R_canon):
    return Mesh(transform(_sim(R_canon, MODEL_SCALE, np.zeros(3)), true.vertices), true.faces)


def _truth(T_cam_obj, R_canon):
    S = _sim(R_canon, MODEL_SCALE, np.zeros(3))
    return T_cam_obj @ np.linalg.inv(S)


def test_recovers_known_similarity_from_pose(scene):
    true, T_cam_obj, depth, mask = scene
    R_canon = Rotation.from_euler("xyz", [0, 0, 0], degrees=True).as_matrix()
    model = _model(true, R_canon)
    truth = _truth(T_cam_obj, R_canon)
    R, s = _decompose(truth)
    kick = Rotation.from_rotvec(np.radians(10) * np.array([1, 2, 2]) / 3).as_matrix()
    pose = _sim(kick @ R, s * 1.2, truth[:3, 3] + [0.01, 0.0, 0.0])
    fit = register_prediction(model, pose, depth, mask, K)
    rot_err, scale_err = _errors(fit.T, truth)
    assert fit.init_used == "model_pose" and fit.passed
    assert rot_err < 2.0 and scale_err < 0.03
    assert fit.scale == pytest.approx(_decompose(fit.T)[1])


def test_multistart_without_pose(scene):
    true, T_cam_obj, depth, mask = scene
    R_canon = Rotation.from_euler("xy", [90, 90], degrees=True).as_matrix()
    model = _model(true, R_canon)
    truth = _truth(T_cam_obj, R_canon)
    fit = register_prediction(model, None, depth, mask, K)
    rot_err, scale_err = _errors(fit.T, truth)
    assert fit.init_used == "multistart" and fit.n_starts == N_ORIENTATIONS == 24
    assert fit.passed and rot_err < 2.0 and scale_err < 0.03


def test_flipped_pose_rejected_then_recovered(scene):
    true, T_cam_obj, depth, mask = scene
    R_canon = np.eye(3)
    model = _model(true, R_canon)
    truth = _truth(T_cam_obj, R_canon)
    R, s = _decompose(truth)
    flip = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    pose = _sim(flip @ R, s, truth[:3, 3])
    fit = register_prediction(model, pose, depth, mask, K)
    rot_err, scale_err = _errors(fit.T, truth)
    assert fit.init_used == "model_pose" and fit.passed
    assert rot_err < 2.0 and scale_err < 0.03
    assert fit.scale == pytest.approx(_decompose(fit.T)[1])


def test_multistart_without_pose(scene):
    true, T_cam_obj, depth, mask = scene
    R_canon = Rotation.from_euler("xy", [90, 90], degrees=True).as_matrix()
    model = _model(true, R_canon)
    truth = _truth(T_cam_obj, R_canon)
    fit = register_prediction(model, None, depth, mask, K)
    rot_err, scale_err = _errors(fit.T, truth)
    assert fit.init_used == "multistart" and fit.n_starts == N_ORIENTATIONS == 24
    assert fit.passed and rot_err < 2.0 and scale_err < 0.03


def test_flipped_pose_rejected_then_recovered(scene):
    true, T_cam_obj, depth, mask = scene
    R_canon = np.eye(3)
    model = _model(true, R_canon)
    truth = _truth(T_cam_obj, R_canon)
    R, s = _decompose(truth)
    flip = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    pose = _sim(flip @ R, s, truth[:3, 3])
    # The blobby fixture fits depth well from the back (flipped IoU 0.83-0.89), so only
    # the IoU gate rejects it; the true fit scores IoU 1.0.
    fit = register_prediction(model, pose, depth, mask, K)
    rot_err, scale_err = _errors(fit.T, truth)
    assert fit.init_used == "multistart" and fit.n_starts == 24
    assert fit.passed and rot_err < 2.0 and scale_err < 0.03
    # The rejected model-pose attempt is recorded; the flipped fit fails the IoU gate.
    assert fit.pose_fit is not None and fit.pose_fit["failed_gates"]
    assert "iou" in fit.pose_fit["failed_gates"]


def test_true_pose_scores_high_and_noise_still_passes(scene):
    true, T_cam_obj, depth, mask = scene
    R_canon = np.eye(3)
    model = _model(true, R_canon)
    truth = _truth(T_cam_obj, R_canon)
    fit = register_prediction(model, truth, depth, mask, K)
    assert fit.passed and fit.fitness >= 0.9 and fit.silhouette_iou >= 0.95
    diameter = float(np.linalg.norm(np.ptp(true.vertices, axis=0)))
    noisy = depth + np.random.default_rng(0).normal(0.0, 0.01 * diameter, depth.shape)
    fit = register_prediction(model, truth, noisy, mask, K)
    assert fit.passed and fit.init_used == "model_pose"


def test_odd_frame_size():
    true = object_mesh("asymmetric")
    K_odd = Intrinsics(150.0, 150.0, 80.0, 60.0, 161, 121)
    T_cam_obj, depth, mask = _render_scene(true, K_odd)
    model = _model(true, np.eye(3))
    fit = register_prediction(model, _truth(T_cam_obj, np.eye(3)), depth, mask, K_odd)
    assert fit.passed and fit.fitness >= 0.9


def test_runtime_budget_at_640x480():
    true = object_mesh("asymmetric")
    K_big = Intrinsics(600.0, 600.0, 320.0, 240.0, 640, 480)
    T_cam_obj, depth, mask = _render_scene(true, K_big)
    R_canon = Rotation.from_euler("xy", [90, 90], degrees=True).as_matrix()
    fit = register_prediction(_model(true, R_canon), None, depth, mask, K_big)
    # One-off startup cost: about 9 s measured, so 20 s is about 2x.
    assert fit.n_starts == 24 and fit.ms < RUNTIME_BUDGET_MS
    assert fit.passed


@pytest.mark.parametrize("bad", ["nan", "mirrored"])
def test_invalid_pose_raises(scene, bad):
    true, _, depth, mask = scene
    pose = np.eye(4)
    if bad == "nan":
        pose[0, 3] = np.nan
    else:
        pose[0, 0] = -1.0
    with pytest.raises(ValueError):
        register_prediction(true, pose, depth, mask, K)


def test_unrelated_shape_fails(scene):
    _, _, depth, mask = scene
    s = o3d.geometry.TriangleMesh.create_sphere(radius=0.1, resolution=20)
    tri = np.asarray(s.triangles)
    for scale in ([1.0, 1.0, 1.0], [3.0, 1.0, 1.0]):  # sphere, elongated ellipsoid
        mesh = Mesh(np.asarray(s.vertices) * np.array(scale), tri)
        fit = register_prediction(mesh, None, depth, mask, K)
        assert not fit.passed
        assert fit.init_used == "multistart" and fit.pose_fit is None
        assert np.isfinite(fit.fitness) and np.isfinite(fit.silhouette_iou)
