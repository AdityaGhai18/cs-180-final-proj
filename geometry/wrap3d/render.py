"""Open3D ray-casting renderer.

Camera axes are OpenCV; integer pixel coordinates are pixel centers, so the ray
for pixel (u, v) has camera-frame direction ``K^-1 [u, v, 1]`` (z = 1) and the
ray parameter ``t_hit`` equals the depth Z. Open3D works in float32; hit
positions, depth and normals are recomputed in float64 from the hit triangle.

Normals are the geometric (flat) face normals, flipped to face the ray. On a
tessellated curved surface they are exact at face centres, not smooth.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import open3d as o3d

from .camera import Intrinsics, invert_pose, pixel_grid, transform
from .mesh import Mesh


@dataclass
class RenderOutput:
    hit: np.ndarray  # (H,W) bool
    depth: np.ndarray  # (H,W) float32, NaN where miss
    obj_xyz: np.ndarray  # (H,W,3) object-frame hit points, NaN where miss
    normal_obj: np.ndarray  # (H,W,3) unit face normals facing the ray
    normal_cam: np.ndarray  # (H,W,3)
    tri_id: np.ndarray  # (H,W) int32, -1 = miss
    bary: np.ndarray  # (H,W,2) weights of vertices 1 and 2, NaN where miss
    attrs: dict[str, np.ndarray] = field(default_factory=dict)  # (H,W,k)
    ms: float = 0.0


class Renderer(Protocol):
    def render(
        self, mesh: Mesh, T_cam_obj: np.ndarray, K: Intrinsics, attributes: list[str] | None = None
    ) -> RenderOutput: ...


class Open3DRaycastRenderer:
    def __init__(self, cache_size: int = 8):
        self.cache_size = cache_size
        self._cache: OrderedDict[str, o3d.t.geometry.RaycastingScene] = OrderedDict()
        self._builds = 0

    def _scene(self, mesh: Mesh) -> o3d.t.geometry.RaycastingScene:
        scene = self._cache.get(mesh.uid)
        if scene is not None:
            self._cache.move_to_end(mesh.uid)
            return scene
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(mesh.vertices.astype(np.float32)),
            o3d.core.Tensor(mesh.faces.astype(np.uint32)),
        )
        self._builds += 1
        self._cache[mesh.uid] = scene
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return scene

    def render(
        self, mesh: Mesh, T_cam_obj: np.ndarray, K: Intrinsics, attributes: list[str] | None = None
    ) -> RenderOutput:
        t0 = time.perf_counter()
        H, W = K.height, K.width
        scene = self._scene(mesh)

        T_obj_cam = invert_pose(T_cam_obj)
        uv = pixel_grid(H, W).reshape(-1, 2)
        d_cam = np.stack([(uv[:, 0] - K.cx) / K.fx, (uv[:, 1] - K.cy) / K.fy, np.ones(len(uv))], 1)
        d_obj = d_cam @ T_obj_cam[:3, :3].T  # unnormalized: t_hit == Z
        o_obj = np.broadcast_to(T_obj_cam[:3, 3], d_obj.shape)
        rays = np.concatenate([o_obj, d_obj], axis=1).astype(np.float32)
        ans = scene.cast_rays(o3d.core.Tensor(rays))

        t_hit = ans["t_hit"].numpy()
        hit = np.isfinite(t_hit)
        prim = ans["primitive_ids"].numpy().astype(np.int64)
        puv = ans["primitive_uvs"].numpy().astype(np.float64)

        N = H * W
        obj_xyz = np.full((N, 3), np.nan)
        normal_obj = np.full((N, 3), np.nan)
        normal_cam = np.full((N, 3), np.nan)
        depth = np.full(N, np.nan, dtype=np.float32)
        tri_id = np.full(N, -1, dtype=np.int32)
        bary = np.full((N, 2), np.nan)
        attrs: dict[str, np.ndarray] = {}
        for name in attributes or []:
            a = np.asarray(mesh.attributes[name], dtype=float)
            attrs[name] = np.full((N,) + a.shape[1:], np.nan)

        if hit.any():
            faces = mesh.faces[prim[hit]]
            u, v = puv[hit, 0], puv[hit, 1]
            w = np.stack([1.0 - u - v, u, v], axis=1)  # weights of v0, v1, v2
            tri = mesh.vertices[faces]  # (n,3,3)
            p = np.einsum("nk,nkc->nc", w, tri)
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            n[np.sum(n * d_obj[hit], axis=1) > 0] *= -1
            obj_xyz[hit] = p
            normal_obj[hit] = n
            normal_cam[hit] = n @ T_cam_obj[:3, :3].T
            depth[hit] = transform(T_cam_obj, p)[:, 2]
            tri_id[hit] = prim[hit]
            bary[hit] = puv[hit]
            for name, out in attrs.items():
                a = np.asarray(mesh.attributes[name], dtype=float)
                out[hit] = np.einsum("nk,nk...->n...", w, a[faces])

        return RenderOutput(
            hit=hit.reshape(H, W),
            depth=depth.reshape(H, W),
            obj_xyz=obj_xyz.reshape(H, W, 3),
            normal_obj=normal_obj.reshape(H, W, 3),
            normal_cam=normal_cam.reshape(H, W, 3),
            tri_id=tri_id.reshape(H, W),
            bary=bary.reshape(H, W, 2),
            attrs={k: x.reshape((H, W) + x.shape[1:]) for k, x in attrs.items()},
            ms=(time.perf_counter() - t0) * 1e3,
        )
