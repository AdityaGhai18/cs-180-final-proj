import json

import cv2
import numpy as np
import pytest

from wrap3d.camera import Intrinsics, make_pose, project, transform
from wrap3d.groundtruth.schema import DenseGT
from wrap3d.mesh import Mesh
from wrap3d.render import Open3DRaycastRenderer
from wrap3d.texture import Placement

W, H = 80, 60
CAM_K = [100.0, 0.0, 39.5, 0.0, 100.0, 29.5, 0.0, 0.0, 1.0]
_g = np.linspace(-50, 50, 5)
SQUARE_MM = np.array([[x, y, 0] for y in _g for x in _g], float)   # 100 mm square, 5x5 vertices
FACES = [f for r in range(4) for c in range(4)
         for f in ([5 * r + c, 5 * r + c + 1, 5 * r + c + 6], [5 * r + c, 5 * r + c + 6, 5 * r + c + 5])]


def _rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


POSES_MM = [(np.eye(3), [0.0, 0.0, 500.0]), (_rot_z(20), [5.0, -3.0, 520.0])]


def _write_ply(path, V, F):
    lines = ["ply", "format ascii 1.0", f"element vertex {len(V)}", "property float x",
             "property float y", "property float z", f"element face {len(F)}",
             "property list uchar int vertex_indices", "end_header"]
    lines += [" ".join(f"{x:g}" for x in v) for v in V]
    lines += ["3 " + " ".join(str(i) for i in f) for f in F]
    path.write_text("\n".join(lines) + "\n")


def _make_bop(root, cam_Ks=None):
    """Tiny BOP scene 1 with object 7 (a 100 mm square) and a distractor object 3."""
    (root / "models").mkdir(parents=True)
    _write_ply(root / "models" / "obj_000007.ply", SQUARE_MM, FACES)
    (root / "models" / "models_info.json").write_text(json.dumps({"7": {"diameter": 141.42}}))
    sdir = root / "test" / "000001"
    for sub in ("rgb", "depth", "mask_visib"):
        (sdir / sub).mkdir(parents=True)
    K = Intrinsics(100, 100, 39.5, 29.5, W, H)
    mesh_m = Mesh(SQUARE_MM / 1000, FACES)
    cam, gt, masks = {}, {}, []
    for i, (R, t_mm) in enumerate(POSES_MM):
        im = i + 1
        cam[str(im)] = {"cam_K": (cam_Ks or [CAM_K, CAM_K])[i], "depth_scale": 0.1}
        gt[str(im)] = [
            {"cam_R_m2c": np.eye(3).ravel().tolist(), "cam_t_m2c": [0, 0, 900], "obj_id": 3},
            {"cam_R_m2c": R.ravel().tolist(), "cam_t_m2c": list(t_mm), "obj_id": 7},
        ]
        hit = Open3DRaycastRenderer().render(mesh_m, make_pose(R, np.array(t_mm) / 1000), K).hit
        mask = hit.copy()
        if i == 1:
            mask[:, : W // 2] = False           # something covers the left half in frame 2
        masks.append(mask)
        rgb = np.zeros((H, W, 3), np.uint8)
        rgb[..., 0] = 200                       # red, stored BGR by cv2
        cv2.imwrite(str(sdir / "rgb" / f"{im:06d}.png"), rgb[..., ::-1])
        depth = np.where(hit, 5000, 0).astype(np.uint16)   # 5000 * 0.1 mm = 0.5 m
        cv2.imwrite(str(sdir / "depth" / f"{im:06d}.png"), depth)
        cv2.imwrite(str(sdir / "mask_visib" / f"{im:06d}_000001.png"), mask.astype(np.uint8) * 255)
        cv2.imwrite(str(sdir / "mask_visib" / f"{im:06d}_000000.png"), np.zeros((H, W), np.uint8))
    (sdir / "scene_camera.json").write_text(json.dumps(cam))
    (sdir / "scene_gt.json").write_text(json.dumps(gt))
    return masks


def test_load_ycbv_fixture(tmp_path):
    from wrap3d.data.ycbv import load_ycbv_scene, ycbv_dense_gt_cache
    masks = _make_bop(tmp_path / "ycbv")
    clip = load_ycbv_scene(tmp_path / "ycbv", 1, 7, cache_root=tmp_path / "cache")
    clip.validate()
    assert clip.id == "ycbv/000001_000007"
    assert clip.n_frames == 2 and clip.meta["scene_type"] == "indoor"
    assert clip.K.source == "dataset" and (clip.K.fx, clip.K.cx, clip.K.width) == (100, 39.5, W)
    assert tuple(clip.frame(0)[0, 0]) == (200, 0, 0)               # RGB order
    np.testing.assert_array_equal(clip.masks["gt"][1], masks[1])
    d0 = clip.meta["sensor_depth"][0]
    assert d0.dtype == np.float32 and d0[H // 2, W // 2] == pytest.approx(0.5)
    assert np.isnan(d0[0, 0])                                      # 0 = no reading
    assert clip.dense_gt.placement == Placement.from_mask(masks[0])
    assert clip.dense_gt.diameter == pytest.approx(0.14142)

    g0, g1 = clip.dense_gt.frame(0), clip.dense_gt.frame(1)
    T0 = make_pose(*POSES_MM[0]); T0[:3, 3] /= 1000
    T1 = make_pose(*POSES_MM[1]); T1[:3, 3] /= 1000
    np.testing.assert_allclose(g0.T_cam_obj, T0)
    np.testing.assert_allclose(g1.T_cam_obj, T1)
    assert g0.depth[H // 2, W // 2] == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_array_equal(g1.visible, masks[1])            # covered half is not visible
    assert g1.visible.sum() > 20
    # frame 0: uv of a pixel is its own placement uv
    v, u = H // 2, W // 2
    np.testing.assert_allclose(g0.uv_ref[v, u], clip.dense_gt.placement.uv_of_pixels([u, v]), atol=1e-4)
    # frame 1: uv of a visible pixel is the frame-0 projection of the same surface point
    vs, us = np.nonzero(g1.visible)
    P_obj = g1.obj_xyz[vs[0], us[0]].astype(float)
    np.testing.assert_allclose(P_obj[2], 0.0, atol=1e-6)               # on the square, metres
    uv0 = project(clip.K, transform(T0, P_obj[None]))
    np.testing.assert_allclose(g1.uv_ref[vs[0], us[0]],
                               clip.dense_gt.placement.uv_of_pixels(uv0)[0], atol=1e-3)

    ls = clip.landmarks["ycbv_render"]
    assert (ls.source, ls.strength, ls.clip_id) == ("ycbv_render", "exact", clip.id)
    assert ls.frames == [0, 1] and len(ls.landmarks) >= 2
    x, y, state = ls.landmarks[0].track[0]
    assert state == "visible" and 0 <= x < W and 0 <= y < H

    out = ycbv_dense_gt_cache(clip)
    assert out == tmp_path / "cache" / "000001_000007"
    assert sorted(p.name for p in (out / "gt").glob("*.npz")) == ["000000.npz", "000001.npz"]
    with np.load(out / "gt" / "000001.npz") as z:
        assert z["uv_ref"].dtype == np.float32 and z["depth"].dtype == np.float32
    cached = DenseGT(out, clip.dense_gt.placement, clip.dense_gt.diameter).frame(1)
    np.testing.assert_array_equal(cached.uv_ref, g1.uv_ref)
    np.testing.assert_array_equal(cached.visible, g1.visible)
    again = load_ycbv_scene(tmp_path / "ycbv", 1, 7, cache_root=tmp_path / "cache")
    assert again.landmarks["ycbv_render"].landmarks[0].track == ls.landmarks[0].track


def test_constant_K_asserted(tmp_path):
    from wrap3d.data.ycbv import load_ycbv_scene
    other = list(CAM_K)
    other[0] = 101.0
    _make_bop(tmp_path / "ycbv", cam_Ks=[CAM_K, other])
    with pytest.raises(ValueError, match="cam_K"):
        load_ycbv_scene(tmp_path / "ycbv", 1, 7, cache_root=tmp_path / "cache")


@pytest.mark.slow
def test_real_pose_reprojects_onto_mask_visib(tmp_path):
    from wrap3d.data.ycbv import YCBV_ROOT, YCBV_SELECTION, load_ycbv_scene, ycbv_mesh
    pick = YCBV_SELECTION[0]
    a = pick["frame_range"][0]
    clip = load_ycbv_scene(YCBV_ROOT, pick["scene"], pick["obj"], frame_range=(a, a + 2),
                           cache_root=tmp_path)
    T = clip.dense_gt.frame(0).T_cam_obj
    hit = Open3DRaycastRenderer().render(ycbv_mesh(YCBV_ROOT, pick["obj"]), T, clip.K).hit
    mask = np.asarray(clip.masks["gt"][0], bool)
    iou = (hit & mask).sum() / (hit | mask).sum()
    assert iou > 0.9, f"IoU {iou:.3f}"


def test_best_window(tmp_path):
    from wrap3d.data.ycbv import best_window
    sdir = tmp_path / "test" / "000002"
    sdir.mkdir(parents=True)
    deg = np.concatenate([np.zeros(10), np.arange(0, 50, 2.0)])      # 35 frames: still, then 2 deg/frame
    vis = np.ones(len(deg)); vis[30:] = 0.5                           # late frames mostly hidden
    gt = {str(i + 1): [{"cam_R_m2c": _rot_z(d).ravel().tolist(), "cam_t_m2c": [0, 0, 500],
                        "obj_id": 7}] for i, d in enumerate(deg)}
    info = {str(i + 1): [{"visib_fract": float(v)}] for i, v in enumerate(vis)}
    (sdir / "scene_gt.json").write_text(json.dumps(gt))
    (sdir / "scene_gt_info.json").write_text(json.dumps(info))
    w = best_window(tmp_path, 2, 7, length=20, min_rot_deg=30)
    # 30 deg needs a >= 6, full visibility needs a <= 10; a = 10 rotates most (38 deg)
    assert w["frame_range"] == (10, 30)
    assert w["max_rot_deg"] == pytest.approx(38.0)
    assert w["min_visib_fract"] == 1.0
    with pytest.raises(ValueError, match="30"):
        best_window(tmp_path, 2, 7, length=5, min_rot_deg=30)


def test_range_fetch_refuses_non_206(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import zipfile
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "download_ycbv.py"
    spec = importlib.util.spec_from_file_location("download_ycbv", path)
    dl = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, dl)
    spec.loader.exec_module(dl)

    class Resp:                      # a server that ignores Range and sends the whole zip
        status_code, headers = 200, {"Content-Length": "14969383039"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, *a, **k):
            raise AssertionError("body read before the 206 check")

        @property
        def content(self):
            raise AssertionError("body read before the 206 check")

    calls = []
    monkeypatch.setattr(dl, "_headers", lambda: {})
    monkeypatch.setattr(dl.requests, "get", lambda *a, **k: calls.append(k) or Resp())
    info = zipfile.ZipInfo("test/000001/rgb/000001.png")
    info.header_offset, info.file_size, info.CRC = 100, 10, 0
    with pytest.raises(SystemExit, match="206"):
        dl.fetch_members([dl.Member(info, 200)], tmp_path)
    assert calls and calls[0].get("stream") is True
