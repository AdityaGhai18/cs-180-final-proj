"""Triangle meshes: from depth maps, and synthetic primitives.

Camera axes are OpenCV (x right, y down, z forward). Depth meshes are wound
so face normals point toward the camera; primitives have outward normals.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Intrinsics, unproject


@dataclass
class Mesh:
    vertices: np.ndarray  # (V,3) float64
    faces: np.ndarray  # (F,3) int32
    attributes: dict[str, np.ndarray] = field(default_factory=dict)
    _uid: str = field(default_factory=lambda: uuid.uuid4().hex, init=False, repr=False, compare=False)

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int32).reshape(-1, 3)

    @property
    def uid(self) -> str:
        """Unique id assigned at creation (renderer cache key). Read-only."""
        return self._uid

    @staticmethod
    def merged(meshes: list["Mesh"]) -> "Mesh":
        """Concatenate meshes; attributes missing from some meshes become NaN."""
        meshes = list(meshes)
        vertices = np.concatenate([m.vertices for m in meshes], axis=0)
        offsets = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
        faces = np.concatenate([m.faces + np.int32(o) for m, o in zip(meshes, offsets)], axis=0)
        attrs: dict[str, np.ndarray] = {}
        for name in dict.fromkeys(k for m in meshes for k in m.attributes):
            trailing = next(m.attributes[name].shape[1:] for m in meshes if name in m.attributes)
            parts = [
                np.asarray(m.attributes[name], dtype=float)
                if name in m.attributes
                else np.full((len(m.vertices),) + trailing, np.nan)
                for m in meshes
            ]
            attrs[name] = np.concatenate(parts, axis=0)
        return Mesh(vertices, faces, attrs)


def mesh_from_depth(
    depth: np.ndarray,
    mask: np.ndarray,
    K: Intrinsics,
    erode_px: int = 1,
    max_rel_jump: float = 0.05,
    stride: int = 1,
) -> Mesh:
    """Back-project a depth map into a triangle mesh in the camera frame.

    A pixel is valid if it is inside the mask (eroded ``erode_px`` times with a
    3x3 kernel) and its depth is finite and > 0. A grid quad becomes two
    triangles only if all 4 corners are valid and (maxZ - minZ) / minZ <=
    ``max_rel_jump``. Vertices exist only for pixels used by a kept face. The
    ``"pixel"`` attribute is (u, v) = (column, row). Faces are wound toward the
    camera. ``stride`` subsamples the pixel grid.
    """
    depth = np.asarray(depth, dtype=float)
    m = np.asarray(mask).astype(np.uint8)
    if erode_px > 0:
        m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=erode_px)
    with np.errstate(invalid="ignore"):
        valid = (m > 0) & np.isfinite(depth) & (depth > 0)

    rows = np.arange(0, depth.shape[0], stride)
    cols = np.arange(0, depth.shape[1], stride)
    ok = valid[np.ix_(rows, cols)]
    Z = np.where(ok, depth[np.ix_(rows, cols)], np.nan)

    # corners: a=(i,j) b=(i,j+1) c=(i+1,j) d=(i+1,j+1)
    corners = [(slice(None, -1), slice(None, -1)), (slice(None, -1), slice(1, None)),
               (slice(1, None), slice(None, -1)), (slice(1, None), slice(1, None))]
    if ok.shape[0] < 2 or ok.shape[1] < 2:
        keep = np.zeros((max(ok.shape[0] - 1, 0), max(ok.shape[1] - 1, 0)), bool)
        zs = None
    else:
        zs = np.stack([Z[s] for s in corners])
        with np.errstate(invalid="ignore"):
            zmin, zmax = zs.min(axis=0), zs.max(axis=0)
            keep = np.all([ok[s] for s in corners], axis=0) & ((zmax - zmin) / zmin <= max_rel_jump)

    ncols = len(cols)
    idx = np.arange(len(rows) * ncols).reshape(len(rows), ncols)
    qi, qj = np.nonzero(keep)
    a, b = idx[qi, qj], idx[qi, qj + 1]
    c, d = idx[qi + 1, qj], idx[qi + 1, qj + 1]
    # (a, c, b) and (b, c, d): counter-clockwise seen from the camera
    faces_grid = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)], axis=0)

    used = np.unique(faces_grid)
    remap = np.full(idx.size, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    faces = remap[faces_grid].astype(np.int32)

    ri, ci = np.divmod(used, ncols)
    uv = np.stack([cols[ci], rows[ri]], axis=1).astype(float)
    vertices = unproject(K, uv, Z[ri, ci]) if len(used) else np.zeros((0, 3))
    return Mesh(vertices, faces, {"pixel": uv})


def _grid_faces(n_rows: int, n_cols: int, flip: bool = False) -> np.ndarray:
    idx = np.arange(n_rows * n_cols).reshape(n_rows, n_cols)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    f = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)], axis=0)
    return f[:, ::-1] if flip else f


def make_plane(width: float, height: float, n: int = 64) -> Mesh:
    """Plane centered on the origin in the xy plane, normal +z.

    ``uv_mesh`` = (x, y) / width.
    """
    x = np.linspace(-width / 2, width / 2, n + 1)
    y = np.linspace(-height / 2, height / 2, n + 1)
    X, Y = np.meshgrid(x, y)  # rows indexed by y
    v = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    faces = _grid_faces(n + 1, n + 1)  # (a,b,c): +x then +y -> +z normal
    return Mesh(v, faces, {"uv_mesh": v[:, :2] / width})


def make_cylinder(radius: float, height: float, n_theta: int = 128, n_h: int = 32) -> Mesh:
    """Uncapped cylinder about the y axis, outward normals.

    The seam vertex column is duplicated so ``uv_mesh`` is continuous:
    ``uv_mesh`` = (theta/2pi * circumference, y) / height.
    """
    theta = np.linspace(0, 2 * np.pi, n_theta + 1)
    y = np.linspace(-height / 2, height / 2, n_h + 1)
    T, Y = np.meshgrid(theta, y)  # rows indexed by y, columns by theta
    v = np.stack([radius * np.cos(T.ravel()), Y.ravel(), radius * np.sin(T.ravel())], axis=1)
    uv = np.stack([T.ravel() / (2 * np.pi) * 2 * np.pi * radius, Y.ravel()], axis=1) / height
    # grid (a,b,c) has e1 = +theta, e2 = +y; theta x y points inward, so flip
    faces = _grid_faces(n_h + 1, n_theta + 1, flip=True)
    return Mesh(v, faces, {"uv_mesh": uv})


_ASYM_AXES = np.array([0.12, 0.09, 0.07])
_ASYM_BUMP_DIR = np.array([0.6, 0.5, 0.62]) / np.linalg.norm([0.6, 0.5, 0.62])
_ASYM_TILE_M = 0.1  # uv_mesh length of one texture tile, in metres of arc


def make_asymmetric(n: int = 96) -> Mesh:
    """Asymmetric closed shape with outward normals.

    UV-sphere (``n`` segments in phi, ``n // 2`` in theta) mapped onto an
    ellipsoid with semi-axes (0.12, 0.09, 0.07); plus a radial Gaussian bump
    (amplitude 0.03, sigma 0.03 in Euclidean distance from the bump centre on
    the ellipsoid) towards (0.6, 0.5, 0.62)/|.|; then x is clamped to >= -0.08
    (flattening that side).

    ``uv_mesh`` uses the spherical angles of each final vertex about the origin
    (the ellipsoid centre) with the polar axis along y: phi = atan2(z, x),
    theta = arccos(y / r), as (phi, theta) * mean_radius / 0.1 m, where
    mean_radius = mean of the semi-axes. The uv poles are at +/-y (top and
    bottom when y is vertical, e.g. on a turntable about y) and phi jumps at the
    +/-pi seam on the -x (flattened) side; texturing treats it as periodic.
    """
    n_phi, n_th = n, max(n // 2, 2)
    phi = np.arange(n_phi) * 2 * np.pi / n_phi
    th = np.arange(1, n_th) * np.pi / n_th
    Th, Ph = np.meshgrid(th, phi, indexing="ij")
    ring = np.stack([np.sin(Th) * np.cos(Ph), np.sin(Th) * np.sin(Ph), np.cos(Th)], axis=-1)
    dirs = np.concatenate([[[0, 0, 1.0]], ring.reshape(-1, 3), [[0, 0, -1.0]]], axis=0)
    v = dirs * _ASYM_AXES

    # centre of the bump on the surface: scale the direction to hit the ellipsoid
    center = _ASYM_BUMP_DIR / np.sqrt(np.sum((_ASYM_BUMP_DIR / _ASYM_AXES) ** 2))
    d2 = np.sum((v - center) ** 2, axis=1)
    radial = v / np.linalg.norm(v, axis=1, keepdims=True)
    v = v + radial * (0.03 * np.exp(-d2 / (2 * 0.03**2)))[:, None]
    v[:, 0] = np.maximum(v[:, 0], -0.08)

    north, south = 0, len(v) - 1
    r = lambda k, j: 1 + k * n_phi + (j % n_phi)  # noqa: E731
    faces = []
    for j in range(n_phi):
        faces.append((north, r(0, j), r(0, j + 1)))
        faces.append((r(n_th - 2, j), south, r(n_th - 2, j + 1)))
    for k in range(n_th - 2):
        for j in range(n_phi):
            a, b, c, d = r(k, j), r(k, j + 1), r(k + 1, j), r(k + 1, j + 1)
            faces.append((a, c, b))
            faces.append((b, c, d))

    rad = np.linalg.norm(v, axis=1)
    phi_v = np.arctan2(v[:, 2], v[:, 0])
    th_v = np.arccos(np.clip(v[:, 1] / rad, -1, 1))
    uv = np.stack([phi_v, th_v], axis=1) * (_ASYM_AXES.mean() / _ASYM_TILE_M)
    return Mesh(v, np.array(faces, dtype=np.int32), {"uv_mesh": uv})
