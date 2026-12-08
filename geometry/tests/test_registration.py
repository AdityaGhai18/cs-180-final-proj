import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wrap3d.camera import Intrinsics, make_pose, rotation_angle_deg
from wrap3d.pointcloud import Cloud, estimate_normals, masked_cloud, voxel_downsample
from wrap3d.registration import register, umeyama


def _cloud(points, colors=None, normals=None):
    pixels = np.column_stack((np.arange(len(points)), np.zeros(len(points), dtype=int)))
    return Cloud(points, colors, normals, pixels)


@pytest.fixture
def asymmetric_points():
    rng = np.random.default_rng(24)
    return rng.uniform(-1, 1, size=(300, 3)) * [0.28, 0.18, 0.12] + [0.1, -0.04, 0.55]


@pytest.fixture
def textured_plane():
    x, y = np.meshgrid(np.linspace(-0.15, 0.15, 31), np.linspace(-0.15, 0.15, 31))
    points = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
    luminance = 0.5 + 0.2 * np.sin(23 * x + 15 * y) + 0.2 * np.cos(19 * y - 12 * x)
    colors = np.repeat(luminance.reshape(-1, 1), 3, axis=1)
    normals = np.tile([0.0, 0.0, -1.0], (len(points), 1))
    src = _cloud(points, colors, normals)
    shift = np.array([0.004, -0.003, 0.0])
    dst = _cloud(points + shift, colors, normals)
    return src, dst, shift


@pytest.mark.parametrize("with_scale,expected_scale", [(True, 1.3), (False, 1.0)])
def test_umeyama_recovers_similarity(asymmetric_points, with_scale, expected_scale):
    rot = Rotation.random(rng=np.random.default_rng(14)).as_matrix()
    translation = np.array([0.2, 0.03, -0.06])
    dst = expected_scale * asymmetric_points @ rot.T + translation
    scale, R, t = umeyama(asymmetric_points, dst, with_scale)
    assert scale == pytest.approx(expected_scale, abs=1e-9)
    np.testing.assert_allclose(R, rot, atol=1e-9)
    np.testing.assert_allclose(t, translation, atol=1e-9)


def test_register_p2p_recovers_small_motion(asymmetric_points):
    rot = Rotation.from_euler("z", 5.0, degrees=True).as_matrix()
    translation = np.array([0.02, 0.0, 0.0])
    permutation = np.random.default_rng(40).permutation(len(asymmetric_points))
    target_points = asymmetric_points[permutation] @ rot.T + translation
    source_points = np.vstack((asymmetric_points, [[5.0, 0.0, 1.0]]))
    result = register(_cloud(source_points), _cloud(target_points), "p2p", np.eye(4), 0.07)

    assert rotation_angle_deg(result.T[:3, :3] @ rot.T) < 0.2
    np.testing.assert_allclose(result.T[:3, 3], translation, atol=1e-4)
    assert result.scale == 1.0
    assert result.fitness == pytest.approx(300 / 301)
    assert result.overlap == pytest.approx(300 / 301)
    assert 0 <= result.rmse < 1e-4
    assert result.ms >= 0
    src_idx, dst_idx = result.correspondences.T
    np.testing.assert_array_equal(np.sort(src_idx), np.arange(300))
    np.testing.assert_array_equal(src_idx, permutation[dst_idx])


def test_register_sim_scale(asymmetric_points):
    rotation = Rotation.from_euler("x", 3.0, degrees=True).as_matrix()
    translation = np.array([0.01, -0.02, -0.005])
    dst = 1.1 * asymmetric_points @ rotation.T + translation
    result = register(_cloud(asymmetric_points), _cloud(dst), "sim_p2p", np.eye(4), 0.12)
    assert result.scale == pytest.approx(1.1, rel=0.01)
    np.testing.assert_allclose(result.T[:3, :3], rotation, atol=1e-4)
    np.testing.assert_allclose(result.T[:3, 3], translation, atol=1e-4)
    np.testing.assert_array_equal(result.T[3], [0, 0, 0, 1])
    assert result.fitness == pytest.approx(1.0)
    src_idx, dst_idx = result.correspondences.T
    moved = result.scale * asymmetric_points[src_idx] @ result.T[:3, :3].T + result.T[:3, 3]
    residuals = moved - dst[dst_idx]
    assert result.rmse == pytest.approx(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))
    np.testing.assert_allclose(moved, dst[dst_idx], atol=1e-4)


def test_colored_icp_runs(textured_plane):
    src, dst, _ = textured_plane
    result = register(src, dst, "colored", np.eye(4), 0.02)
    assert result.scale == 1.0
    assert result.overlap > 0.95
    assert np.all(np.isfinite(result.T))
    assert np.isfinite(result.rmse)


def test_point_to_plane_tracks_displacement_along_normal(textured_plane):
    src, _, _ = textured_plane
    shift = np.array([0, 0, 0.01])
    dst = _cloud(src.points + shift, normals=src.normals)
    result = register(src, dst, "p2plane", np.eye(4), 0.02)
    np.testing.assert_allclose(result.T[:3, 3], shift, atol=1e-8)
    assert result.overlap == pytest.approx(1.0)


def test_sliding_on_plane_detected(textured_plane):
    # With identical geometry in the plane's interior, tangential motion
    # changes the color residual while leaving the point-to-plane residual zero.
    src, dst, shift = textured_plane
    geometric = register(src, dst, "p2plane", np.eye(4), 0.02)
    colored = register(src, dst, "colored", np.eye(4), 0.02)
    geometric_error = np.linalg.norm(geometric.T[:3, 3] - shift)
    colored_error = np.linalg.norm(colored.T[:3, 3] - shift)
    assert geometric_error > colored_error
    assert colored_error < 0.5 * np.linalg.norm(shift)


@pytest.mark.parametrize("method", ["p2p", "p2plane", "colored", "sim_p2p"])
@pytest.mark.parametrize("case", ["empty", "tiny", "disjoint", "collinear"])
def test_registration_returns_no_matches_for_degenerate_input(textured_plane, method, case):
    src, dst, _ = textured_plane
    if case == "empty":
        src = _cloud(np.empty((0, 3)))
    elif case == "tiny":
        src = _cloud(src.points[:2])
    elif case == "disjoint":
        dst.points += [10, 0, 0]
    else:
        points = src.points[:31]
        src = _cloud(points, src.colors[:31], src.normals[:31])
        dst = _cloud(points, dst.colors[:31], dst.normals[:31])
    init = make_pose(np.eye(3), [0.001, -0.002, 0.0])
    result = register(src, dst, method, init, 0.02)
    assert result.correspondences.shape == (0, 2)
    assert result.fitness == result.overlap == result.rmse == 0.0
    assert result.scale == 1.0
    np.testing.assert_array_equal(result.T, init)


def test_registration_separates_initial_similarity_when_no_points_match(asymmetric_points):
    rotation = Rotation.from_euler("y", 15.0, degrees=True).as_matrix()
    translation = np.array([0.02, 0.03, 0.04])
    init = make_pose(1.2 * rotation, translation)
    src = _cloud(asymmetric_points)
    dst = _cloud(asymmetric_points + [5, 0, 0])
    result = register(src, dst, "sim_p2p", init, 0.05)
    assert result.scale == pytest.approx(1.2)
    assert result.fitness == result.overlap == 0.0
    np.testing.assert_allclose(result.T, make_pose(rotation, translation), atol=1e-12)
    np.testing.assert_array_equal(init, make_pose(1.2 * rotation, translation))


def test_masked_cloud_drops_edges():
    K = Intrinsics(10, 20, 3, 4, 12, 12)
    depth = np.ones((12, 12))
    depth[:, 6:] = 2.0
    depth[3, 3] = np.nan
    depth[7, 7] = 0.0
    mask = np.zeros((12, 12), dtype=bool)
    mask[1:11, 1:11] = True
    rgb = np.arange(12 * 12 * 3, dtype=np.uint8).reshape(12, 12, 3)
    cloud = masked_cloud(depth, mask, K, rgb, erode_px=1)

    u, v = cloud.pixels.T
    assert len(cloud.points) == 8 * 6 - 2
    assert np.all((u >= 2) & (u <= 9) & (v >= 2) & (v <= 9))
    assert not np.isin(u, [5, 6]).any()
    Z = depth[v, u]
    assert np.all(np.isfinite(Z) & (Z > 0))
    np.testing.assert_allclose(cloud.points, np.column_stack(((u - 3) * Z / 10, (v - 4) * Z / 20, Z)))
    np.testing.assert_allclose(cloud.colors, rgb[v, u] / 255)


def test_mask_pipeline_accepts_empty_and_single_pixel_depth():
    K = Intrinsics(1, 1, 0, 0, 1, 1)
    depth = np.ones((1, 1))
    empty = masked_cloud(depth, [[True]], K)
    np.testing.assert_array_equal(empty.points, np.empty((0, 3)))
    np.testing.assert_array_equal(empty.pixels, np.empty((0, 2)))
    assert empty.colors is empty.normals is None
    single = masked_cloud(depth, [[True]], K, erode_px=0)
    np.testing.assert_array_equal(single.points, [[0, 0, 1]])


def test_voxel_downsample_keeps_attributes_of_same_input_point():
    points = np.array([[0.04, 0, 1], [0.16, 0, 1], [0.45, 0, 1], [-0.1, 0, 1]])
    colors = np.eye(4, 3)
    normals = np.array([[0, 0, -1], [0, 1, 0], [0, -1, 0], [1, 0, 0]])
    cloud = _cloud(points, colors, normals)
    sampled = voxel_downsample(cloud, 0.2)
    original_rows = sampled.pixels[:, 0]
    assert len(original_rows) == 3
    assert np.count_nonzero(original_rows < 2) == 1
    assert {2, 3}.issubset(original_rows)
    np.testing.assert_array_equal(sampled.points, cloud.points[original_rows])
    np.testing.assert_array_equal(sampled.colors, cloud.colors[original_rows])
    np.testing.assert_array_equal(sampled.normals, cloud.normals[original_rows])


def test_estimate_normals_orients_toward_camera_and_keeps_indices(textured_plane):
    src, _, _ = textured_plane
    cloud = _cloud(src.points, src.colors)
    result = estimate_normals(cloud, 0.03)
    np.testing.assert_array_equal(result.points, cloud.points)
    np.testing.assert_array_equal(result.colors, cloud.colors)
    np.testing.assert_array_equal(result.pixels, cloud.pixels)
    np.testing.assert_allclose(result.normals, src.normals, atol=1e-8)
    assert np.all(np.einsum("ij,ij->i", result.normals, result.points) < 0)
    assert cloud.normals is None
