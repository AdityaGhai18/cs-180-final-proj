import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from wrap3d.camera import make_pose, transform
from wrap3d.data.kubric import load_kubric
from wrap3d.texture import Placement

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_kubric.py"
_spec = importlib.util.spec_from_file_location("convert_kubric", SCRIPT)
ck = importlib.util.module_from_spec(_spec)
sys.modules["convert_kubric"] = ck
_spec.loader.exec_module(ck)

W = H = 64
F, CX, CY = 100.0, 32.0, 32.0
Z0 = 2.0
N = 12
STEP = 0.02          # object translation per frame along camera x (m)
HALF = 0.4           # half side of the square object, in its own frame


def _pixel_grid():
    v, u = np.mgrid[0:H, 0:W].astype(float)
    return (u - CX) / F * Z0, (v - CY) / F * Z0     # camera X, Y on the plane Z = Z0


def _make_scene(root: Path, hole_in_frame0: bool = False) -> Path:
    """A fronto-parallel square at Z = 2 m sliding in +x; background depth is 5 m."""
    gx, gy = _pixel_grid()
    rgb, mask, depth, T_cam_obj = [], [], [], []
    for t in range(N):
        T = make_pose(np.eye(3), [STEP * t, 0.0, Z0])
        m = (np.abs(gx - STEP * t) <= HALF) & (np.abs(gy) <= HALF)
        if hole_in_frame0 and t == 0:       # something in front of the object
            m[20:30, 25:35] = False
        d = np.where(m, Z0, 5.0).astype(np.float32)
        if hole_in_frame0 and t == 0:
            d[20:30, 25:35] = 1.0
        img = np.zeros((H, W, 3), np.uint8)
        img[m] = (200, 120, 40)
        rgb.append(img), mask.append(m), depth.append(d), T_cam_obj.append(T)
    T_cam_world = [np.eye(4)] * N
    return ck.write_scene(
        root, scene_id="fx", rgb=np.stack(rgb), mask=np.stack(mask), z_depth=np.stack(depth),
        object_coordinates=None,
        K={"fx": F, "fy": F, "cx": CX, "cy": CY, "width": W, "height": H},
        T_cam_obj=np.stack(T_cam_obj), T_cam_world=np.stack(T_cam_world),
        T_world_obj=np.stack(T_cam_obj),
        info={"fps": 12.0, "diameter": 2 * HALF * np.sqrt(2), "video_name": "fx",
              "instance": 0})


def test_load_kubric_fixture(tmp_path):
    clip = load_kubric(_make_scene(tmp_path / "fx"))
    clip.validate()
    assert clip.id == "kubric/fx" and clip.n_frames == N
    assert clip.meta["scene_type"] == "indoor" and clip.meta["dataset"] == "kubric"
    assert clip.K.fx == F and clip.K.source == "dataset"
    assert clip.frames[0].shape == (H, W, 3) and clip.frames[0].dtype == np.uint8
    assert clip.masks["gt"][0].dtype == bool and clip.masks["gt"][0].sum() > 100

    placement = Placement.from_mask(clip.masks["gt"][0])
    assert clip.dense_gt.placement == placement
    # Object point (0.1, 0.04, 0) projects to pixel (37 + t, 34) at frame t: its uv_ref is the
    # frame-0 projection's uv at every frame.
    want = placement.uv_of_pixels(np.array([[37.0, 34.0]]))[0]
    for t in range(N):
        g = clip.dense_gt.frame(t)
        assert g.visible[34, 37 + t]
        np.testing.assert_allclose(g.uv_ref[34, 37 + t], want, atol=1e-5)
        np.testing.assert_allclose(g.obj_xyz[34, 37 + t], [0.1, 0.04, 0.0], atol=1e-5)
        assert g.depth[34, 37 + t] == pytest.approx(Z0)
        np.testing.assert_allclose(g.T_cam_obj[:3, 3], [STEP * t, 0, Z0])
    g3 = clip.dense_gt.frame(3)
    assert np.isnan(g3.uv_ref[~g3.visible]).all() and np.isnan(g3.depth[~g3.visible]).all()
    assert np.isfinite(g3.uv_ref[g3.visible]).all()


def test_uv_ref_nan_where_hidden_in_frame0(tmp_path):
    clip = load_kubric(_make_scene(tmp_path / "fx", hole_in_frame0=True))
    # Object point at pixel (30, 25) in frame 0 is behind the occluder: at frame t it is at
    # (30 + t, 25) and has no texture coordinate; its neighbour that was seen does.
    g = clip.dense_gt.frame(4)
    assert g.visible[25, 34] and np.isnan(g.uv_ref[25, 34]).all()
    assert np.isfinite(g.uv_ref[40, 34]).all()
    # the gap is where the frame-0 depth test fails, not a shift of everything else
    want = clip.dense_gt.placement.uv_of_pixels(np.array([[34.0 - 4, 40.0]]))[0]
    np.testing.assert_allclose(g.uv_ref[40, 34], want, atol=1e-5)


def test_landmarks_follow_the_object(tmp_path):
    clip = load_kubric(_make_scene(tmp_path / "fx"))
    ls = clip.landmarks["kubric"]
    assert ls.source == "kubric" and ls.strength == "exact" and ls.clip_id == clip.id
    assert len(ls.landmarks) == 30 and ls.frames == list(range(N))
    for lm in ls.landmarks:
        x0, y0, s0 = lm.track[0]
        assert s0 == "visible"
        for t in range(N):
            x, y, s = lm.track[t]
            assert (x, y) == pytest.approx((x0 + t, y0), abs=1e-4)   # the plane slides 1 px per frame
            assert s == "visible"


def test_loader_does_not_import_tensorflow():
    code = ("import sys, wrap3d.data.kubric; "
            "assert not any(m == 'tensorflow' or m.startswith('tensorflow.') for m in sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_scene_dir_names_the_converter(tmp_path):
    with pytest.raises(FileNotFoundError, match="convert_kubric"):
        load_kubric(tmp_path / "nope")


# ---- converter helpers (pure numpy; the TF reader itself needs the throwaway env) ----

def test_quat_wxyz_to_matrix():
    s = np.sqrt(0.5)
    R = ck.quat_to_matrix([s, 0, 0, s])                  # 90 degrees about z
    np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(ck.quat_to_matrix([2.0, 0, 0, 0]), np.eye(3), atol=1e-12)


def test_intrinsics_from_focal_and_sensor_width():
    K = ck.intrinsics_dict(focal_length=35.0, sensor_width=32.0, width=256, height=256)
    assert K["fx"] == pytest.approx(35.0 / 32.0 * 256) and K["fy"] == K["fx"]
    assert (K["cx"], K["cy"]) == (127.5, 127.5)          # pixel-centre convention


def test_blender_camera_to_opencv():
    # identity Blender camera looks down -z with y up: the point (0, 0, -3) in the world is
    # 3 m straight ahead; (0, 1, -3) is above the axis, so y < 0 in OpenCV (y down)
    T_cw = ck.opencv_T_cam_world(position=[0, 0, 0], quaternion=[1, 0, 0, 0])
    np.testing.assert_allclose(transform(T_cw, [[0, 0, -3.0]])[0], [0, 0, 3.0], atol=1e-12)
    np.testing.assert_allclose(transform(T_cw, [[0, 1.0, -3.0]])[0], [0, -1.0, 3.0], atol=1e-12)


def test_depth_decode_euclidean_to_z():
    raw = np.array([[0, 65535]], np.uint16)
    d = ck.decode_depth(raw, (5.0, 15.0))
    np.testing.assert_allclose(d, [[5.0, 15.0]])
    # Kubric depth is the distance to the camera centre; convert to distance along the axis
    K = {"fx": 100.0, "fy": 100.0, "cx": 0.0, "cy": 0.0}
    z = ck.euclidean_to_z(np.full((1, 2), 5.0), K)
    assert z[0, 0] == pytest.approx(5.0)                              # on the axis
    assert z[0, 1] == pytest.approx(5.0 / np.sqrt(1 + 0.01 ** 2))     # pixel x = 1, X/Z = 0.01


def test_select_instance_wants_large_moving_visible_object():
    T = 6
    seg = np.zeros((T, 40, 40), np.uint8)
    seg[:, :10, :10] = 1             # 6.25% of pixels, moving: chosen
    seg[:, 20:30, 20:30] = 2         # 6.25%, static
    seg[:, 35:, 35:] = 3             # 1.6%, moving
    pos = np.zeros((3, T, 3))
    pos[0, :, 0] = np.linspace(0, 3, T)
    pos[2, :, 0] = np.linspace(0, 3, T)
    dyn = np.array([True, False, True])
    assert ck.select_instance(seg, pos, dyn) == 0
    assert ck.select_instance(seg, pos[:, :, :] * 0, dyn) is None       # nothing moves
    seg_small = seg.copy(); seg_small[:, :10, :10] = 0
    assert ck.select_instance(seg_small, pos, dyn) is None             # nothing large enough


def test_written_png_roundtrips(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 255, (3, 5, 7, 3), dtype=np.uint8)
    ck.write_pngs(tmp_path, rgb)
    for t in range(3):
        img = cv2.cvtColor(cv2.imread(str(tmp_path / f"{t:06d}.png")), cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(img, rgb[t])


def test_scene_layout(tmp_path):
    root = _make_scene(tmp_path / "fx")
    assert sorted(p.name for p in root.iterdir()) == [
        "K.json", "depth.npz", "mask.npz", "poses.json", "rgb", "scene.json"]
    assert len(list((root / "rgb").glob("*.png"))) == N
    poses = json.loads((root / "poses.json").read_text())
    assert set(poses) == {"T_cam_obj", "T_cam_world", "T_world_obj"} and len(poses["T_cam_obj"]) == N
