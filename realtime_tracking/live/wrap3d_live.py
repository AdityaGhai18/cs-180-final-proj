"""3D wrap for the live demo: a full mesh (SF3D, back included) tracked with the teammate's PnP.

After Find the mesh is built in the background (build3d.py + a resident SF3D worker, ~40-60 s)
while the flat wrap keeps running. When it is ready, the object has usually moved, so the mesh
(lined up with the Find frame) is moved to the current frame first: SIFT matches between the
Find frame and now, with 3D points read off the mesh, give the pose (PnP). From then on the
teammate's PnPMethod (wrap3d, branch deena/geometry-wrap-3d) tracks it, and the texture is
sampled in object coordinates (triplanar), so newly visible sides are covered.

Rigid objects only: the mesh never bends.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(DATA / "geometry_ref" / "geometry"))
from wrap3d.camera import Intrinsics, transform, unproject  # noqa: E402
from wrap3d.mesh import Mesh  # noqa: E402
from wrap3d.methods import PnPMethod  # noqa: E402
from wrap3d.methods.base import InitData  # noqa: E402
from wrap3d.render import Open3DRaycastRenderer  # noqa: E402
from wrap3d.texture import Placement, triplanar, triplanar_placement  # noqa: E402

TMP = DATA / "live3d_tmp"
LOST_RETRY = 5      # lost frames in a row before re-finding the object
REF_EVERY = 10      # good frames between updates of the reference view used for re-finding
SF3D_PY = DATA / "sf3d_venv" / "bin" / "python"


class Live3D:
    def __init__(self):
        TMP.mkdir(exist_ok=True)
        # SF3D stays loaded in its own environment; jobs go in on stdin
        self.sf3d = subprocess.Popen([str(SF3D_PY), str(HERE / "sf3d_cli.py"), "--serve"],
                                     stdin=subprocess.PIPE, text=True)
        self.job = 0
        self.reset()

    def reset(self):
        self.status = "off"          # off | building | aligning | ready | lost | failed
        self.builder = None
        self.method = None
        self.t = 0.0
        self.started = None
        self.timings: dict = {}
        self.lost_streak = 0
        self.good = 0
        self.mesh0 = None

    # --- after Find -------------------------------------------------------------------
    def start(self, frame: np.ndarray, mask: np.ndarray) -> None:
        if self.builder is not None and self.builder.poll() is None:
            self.builder.kill()
        self.reset()
        self.job += 1
        base = TMP / f"job{self.job}"
        Image.fromarray(frame).save(f"{base}_frame.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(f"{base}_mask.png")
        glb = Path(f"{base}.glb"); glb.unlink(missing_ok=True)
        self.sf3d.stdin.write(f"{base}_frame.png {base}_mask.png {glb}\n"); self.sf3d.stdin.flush()
        self.builder = subprocess.Popen([sys.executable, str(HERE / "build3d.py"), f"{base}_frame.png",
                                         f"{base}_mask.png", f"{base}.npz", "--glb", str(glb)])
        self.frame0, self.mask0, self.npz = frame, mask, f"{base}.npz"
        self.status, self.started = "building", time.time()

    # --- every frame --------------------------------------------------------------------
    def step(self, frame: np.ndarray, mask: np.ndarray, texture: np.ndarray | None):
        """Returns an RGBA layer (texture where the mesh covers the object) or None."""
        if self.status == "building":
            if self.builder.poll() is None:
                return None
            if self.builder.returncode != 0 or not Path(self.npz).exists():
                self.status = "failed"
                return None
            self.timings["build_s"] = round(time.time() - self.started, 1)
            self.status = "aligning"
        if self.status in ("aligning", "lost"):
            self._try_init(frame, mask)
            return None
        if self.status != "ready" or texture is None or not mask.any():
            return None
        self.t += 1 / 30
        out = self.method.update(frame, mask, self.t)
        if out.lost or not out.valid.any():
            self.lost_streak += 1
            self.timings["lost_frames"] = self.timings.get("lost_frames", 0) + 1
            if self.lost_streak >= LOST_RETRY:
                self.status = "lost"  # re-find from the last good view on the next frames
            return None
        self.lost_streak = 0
        self.good += 1
        T_now = self.method.pose @ self.T_init  # mesh0 -> current camera
        if self.good % REF_EVERY == 0:
            self.ref = (frame.copy(), mask.copy(), T_now)
        # texture in mesh0's coordinates, so it stays put on the object across re-inits
        v = out.valid
        Rinv = self.T_init[:3, :3].T
        obj0 = (out.obj_xyz[v] - self.T_init[:3, 3]) @ Rinv.T
        nrm0 = out.normals_obj[v] @ Rinv.T
        q = (obj0 - self.tile_origin) / self.tile_world
        layer = np.zeros(frame.shape[:2] + (4,), np.uint8)
        # cv2.remap (inside triplanar) caps each map side at 32767, so sample as rows of 1024
        n, pad = len(q), (-len(q)) % 1024
        qq = np.concatenate([q, np.zeros((pad, 3))]).reshape(-1, 1024, 3)
        nn = np.concatenate([nrm0, np.tile([0, 0, 1.0], (pad, 1))]).reshape(-1, 1024, 3)
        layer[v, :3] = (triplanar(texture, qq, nn).reshape(-1, 3)[:n] * 255).astype(np.uint8)
        layer[v, 3] = 255
        return layer

    def _try_init(self, frame: np.ndarray, mask: np.ndarray) -> None:
        if self.mesh0 is None:
            z = np.load(self.npz)
            fx, fy, cx, cy, w, h = z["K"]
            self.K = Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=int(w), height=int(h), source="depthpro")
            self.mesh0 = Mesh(z["vertices"], z["faces"])
            self.tile_origin, self.tile_world = triplanar_placement(self.mesh0.vertices, 4)
            self.ref = (self.frame0, self.mask0, np.eye(4))
            self.timings["iou"] = round(float(z["iou"]), 3)
        if not mask.any():
            return
        T = self._relocalize(frame, mask)
        if T is None:
            if self.status == "aligning" and time.time() - self.started > 300:
                self.status = "failed"
            return  # try again on the next frame
        mesh = Mesh(transform(T, self.mesh0.vertices), self.mesh0.faces)
        self.T_init = T
        self.method = PnPMethod(mapping="triplanar", depth_source="gt_mesh")
        self.method.initialize(InitData(frame=frame, mask=mask, timestamp=0.0, K=self.K,
                                        placement=Placement.from_mask(mask), controls={"gt_mesh": mesh}))
        self.method.update(frame, mask, 0.0)  # the first update is the init frame
        self.t = 0.0
        self.lost_streak = 0
        if self.status == "lost":
            self.timings["refound"] = self.timings.get("refound", 0) + 1
        else:
            self.timings["ready_s"] = round(time.time() - self.started, 1)
        self.status = "ready"

    def _relocalize(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        """Pose (4x4, mesh0 -> current camera) by matching the current frame to the reference view."""
        f_ref, m_ref, T_ref = self.ref
        inter = (m_ref & mask).sum() / max((m_ref | mask).sum(), 1)
        sift = cv2.SIFT_create(1500)
        g0, g1 = (cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in (f_ref, frame))
        k0, d0 = sift.detectAndCompute(g0, m_ref.astype(np.uint8) * 255)
        k1, d1 = sift.detectAndCompute(g1, mask.astype(np.uint8) * 255)
        if d0 is not None and d1 is not None and len(k0) >= 8 and len(k1) >= 8:
            pairs = [m for m, n in cv2.BFMatcher().knnMatch(d0, d1, k=2) if m.distance < 0.75 * n.distance]
            if len(pairs) >= 15:
                r0 = Open3DRaycastRenderer().render(self.mesh0, T_ref, self.K)
                p0 = np.array([k0[m.queryIdx].pt for m in pairs]); p1 = np.array([k1[m.trainIdx].pt for m in pairs])
                zz = r0.depth[p0[:, 1].astype(int).clip(0, r0.depth.shape[0] - 1),
                              p0[:, 0].astype(int).clip(0, r0.depth.shape[1] - 1)]
                ok = np.isfinite(zz)
                if ok.sum() >= 15:
                    P = unproject(self.K, p0[ok], zz[ok])
                    good, rvec, tvec, inl = cv2.solvePnPRansac(P, p1[ok], self.K.matrix(), None,
                                                               reprojectionError=4.0, flags=cv2.SOLVEPNP_SQPNP)
                    if good and inl is not None and len(inl) >= 15:
                        T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rvec)[0]; T[:3, 3] = tvec.ravel()
                        self.timings["relocalize"] = f"{len(inl)} matches"
                        return T @ T_ref  # matched points are in the reference camera's frame
        if inter > 0.85:  # barely moved: keep the reference pose
            self.timings["relocalize"] = "unchanged pose"
            return T_ref.copy()
        return None

    def close(self):
        for p in (self.builder, self.sf3d):
            if p is not None and p.poll() is None:
                p.kill()
