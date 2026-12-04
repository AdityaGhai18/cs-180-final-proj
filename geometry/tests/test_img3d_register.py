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


@pytest.fixture(scope="module")
def scene():
    true = object_mesh("asymmetric")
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
    assert fit.init_used == "multistart" and fit.n_starts == 24
    assert fit.passed and rot_err < 2.0 and scale_err < 0.03


def test_unrelated_shape_fails(scene):
    _, _, depth, mask = scene
    s = o3d.geometry.TriangleMesh.create_sphere(radius=0.1, resolution=20)
    sphere = Mesh(np.asarray(s.vertices), np.asarray(s.triangles))
    fit = register_prediction(sphere, None, depth, mask, K)
    assert not fit.passed
    assert fit.init_used == "multistart"
    assert np.isfinite(fit.fitness) and np.isfinite(fit.silhouette_iou)
