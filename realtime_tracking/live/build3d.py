"""Background job after Find: a full 3D mesh of the object, lined up with the Find frame.

    python live/build3d.py frame.png mask.png out.npz [--glb path]   # --glb: wait for a mesh made elsewhere

1. SF3D (separate process and environment) guesses the whole object, back included.
2. Meanwhile Depth Pro gives depth and focal length for the Find frame.
3. Registration: try ~250 rotations, size and place each so its rendered outline covers the
   mask and its front matches the depth (render and compare); refine the best with scaled ICP.
Writes vertices (in the Find frame's camera coordinates), faces, K and fit scores.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(DATA / "geometry_ref" / "geometry"))  # teammate's wrap3d (deena/geometry-wrap-3d)
import open3d as o3d  # noqa: E402
from wrap3d.camera import Intrinsics, unproject  # noqa: E402
from wrap3d.depth import DepthModel, rescale_depth_to_focal  # noqa: E402
from wrap3d.mesh import Mesh  # noqa: E402
from wrap3d.render import Open3DRaycastRenderer  # noqa: E402

SF3D_PY = DATA / "sf3d_venv" / "bin" / "python"


def register(V, F, mask, depth, K, n_rot=250, seed=0):
    """Similarity transform putting mesh (V, F) on the object: returns camera-frame vertices, scores."""
    H, W = mask.shape
    core = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    vs, us = np.nonzero(core & np.isfinite(depth))
    obs = unproject(K, np.stack([us, vs], 1).astype(float), depth[vs, us])
    V = (V - (V.max(0) + V.min(0)) / 2) / np.ptp(V, 0).max()
    S = 4
    Ks = K.scale_to(W // S, H // S)
    mask_s = cv2.resize(mask.astype(np.uint8), (W // S, H // S), interpolation=cv2.INTER_NEAREST) > 0
    depth_s = cv2.resize(np.nan_to_num(depth, nan=0).astype(np.float32), (W // S, H // S),
                         interpolation=cv2.INTER_NEAREST)
    ren = Open3DRaycastRenderer()
    ys, xs = np.nonzero(mask_s)
    mask_c, mask_area = np.array([xs.mean(), ys.mean()]), mask_s.sum()

    def render(R, s, t, Kr):
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
        return ren.render(Mesh(V * s, F), T, Kr)

    def score(r, msk, dep):
        iou = (r.hit & msk).sum() / max((r.hit | msk).sum(), 1)
        both = r.hit & msk & (dep > 0)
        rel = float(np.median(np.abs(r.depth[both] - dep[both]) / dep[both])) if both.sum() > 20 else 1.0
        return iou - 0.5 * rel, float(iou), rel

    def place(R):
        s = np.ptp(obs, 0).max(); t = obs.mean(0) + np.array([0, 0, 0.25 * s])
        for _ in range(4):
            r = render(R, s, t, Ks)
            if r.hit.sum() < 10:
                s *= 0.7; continue
            yy, xx = np.nonzero(r.hit)
            s *= np.sqrt(mask_area / r.hit.sum())
            du, dv = mask_c - np.array([xx.mean(), yy.mean()])
            t = t + np.array([du * t[2] / Ks.fx, dv * t[2] / Ks.fy, 0])
            both = r.hit & mask_s & (depth_s > 0)
            if both.sum() > 20:
                t[2] += np.median(depth_s[both] - r.depth[both])
        return s, t

    rots = np.concatenate([Rotation.create_group("O").as_matrix(),
                           Rotation.random(n_rot, random_state=seed).as_matrix()])
    cands = []
    for R in rots:
        s, t = place(R)
        cands.append((score(render(R, s, t, Ks), mask_s, depth_s)[0], R, s, t))
    cands = sorted(cands, key=lambda c: -c[0])[:6]
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(obs[:: max(1, len(obs) // 20000)]))
    dep0 = np.nan_to_num(depth)
    best = None
    for _, R, s, t in cands:
        for refine in (False, True):  # unrefined candidates compete too: ICP can shrink the mesh
            if refine:
                for _ in range(3):
                    r = render(R, s, t, K)
                    vv, uu = np.nonzero(r.hit & np.isfinite(r.depth))
                    src = unproject(K, np.stack([uu, vv], 1).astype(float), r.depth[vv, uu])
                    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src[:: max(1, len(src) // 20000)]))
                    reg = o3d.pipelines.registration.registration_icp(
                        src, tgt, 0.15 * s, np.eye(4),
                        o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50))
                    A = reg.transformation[:3, :3]; k = np.cbrt(np.linalg.det(A))
                    R, s, t = (A / k) @ R, k * s, A @ t + reg.transformation[:3, 3]
            sc = score(render(R, s, t, K), mask, dep0)
            if best is None or sc[0] > best[0][0]:
                best = (sc, R.copy(), s, t.copy())
    (_, iou, rel), R, s, t = best
    return (s * V) @ R.T + t, iou, rel


def main():
    frame_p, mask_p, out_p = sys.argv[1:4]
    t0 = time.time()
    if "--glb" in sys.argv:  # the server's resident SF3D worker is making it
        glb, sf3d = sys.argv[sys.argv.index("--glb") + 1], None
    else:
        glb = str(Path(out_p).with_suffix(".glb"))
        sf3d = subprocess.Popen([str(SF3D_PY), str(HERE / "sf3d_cli.py"), frame_p, mask_p, glb])
    frame = np.array(Image.open(frame_p).convert("RGB"))
    mask = np.array(Image.open(mask_p).convert("L")) > 127
    H, W = mask.shape
    dm = DepthModel.load("depthpro")
    d = dm.predict(frame)
    f = float(d.focal_px)
    K = Intrinsics(fx=f, fy=f, cx=W / 2, cy=H / 2, width=W, height=H, source="depthpro")
    depth = rescale_depth_to_focal(d.depth, f, f).astype(np.float64)
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    del dm
    t_depth = time.time() - t0
    if sf3d is not None and sf3d.wait() != 0:
        sys.exit("SF3D failed")
    while not Path(glb).exists():
        if time.time() - t0 > 300:
            sys.exit("timed out waiting for the SF3D mesh")
        time.sleep(0.2)
    t_sf3d = time.time() - t0
    m = o3d.io.read_triangle_mesh(glb)
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    Vc, iou, rel = register(V, F, mask, depth, K)
    np.savez(out_p, vertices=Vc, faces=F, K=[f, f, W / 2, H / 2, W, H], iou=iou, depth_err=rel)
    print(json.dumps({"depth_s": round(t_depth, 1), "sf3d_done_s": round(t_sf3d, 1),
                      "total_s": round(time.time() - t0, 1), "iou": round(iou, 3),
                      "depth_err": round(rel, 3)}), flush=True)


if __name__ == "__main__":
    main()
