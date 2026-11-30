"""Small vectorized 2D triangle rasterizer (barycentric attribute interpolation).

Integer pixel coordinates are pixel centers. Vectorized over each triangle's
bounding box; triangles are processed in index order and the first one to claim
a pixel keeps it, so pixels on shared edges belong to exactly one triangle.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-9


def signed_areas(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Signed area of each face, (F,); sign follows the (x, y) vertex order."""
    v = np.asarray(verts, float)[np.asarray(faces)]
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                  - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))


def rasterize_2d(verts: np.ndarray, faces: np.ndarray, attrs: np.ndarray, height: int,
                 width: int, face_ok: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate per-vertex ``attrs`` (V,k) over ``faces`` (F,3).

    Returns ``(attr_map (H,W,k) float32, NaN where empty; tri_id (H,W) int32, -1 where
    empty)``. Faces with ``face_ok`` False and degenerate faces are skipped.
    """
    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, int)
    attrs = np.asarray(attrs, np.float64)
    if attrs.ndim == 1:
        attrs = attrs[:, None]
    k = attrs.shape[1]
    amap = np.full((height, width, k), np.nan, np.float32)
    tri_id = np.full((height, width), -1, np.int32)
    if len(faces) == 0:
        return amap, tri_id
    ok = np.ones(len(faces), bool) if face_ok is None else np.asarray(face_ok, bool)
    area2 = 2.0 * signed_areas(verts, faces)
    tv = verts[faces]                                    # (F,3,2)
    lo = np.floor(tv.min(axis=1)).astype(int)
    hi = np.ceil(tv.max(axis=1)).astype(int)
    x0 = np.clip(lo[:, 0], 0, width - 1)
    x1 = np.clip(hi[:, 0], 0, width - 1)
    y0 = np.clip(lo[:, 1], 0, height - 1)
    y1 = np.clip(hi[:, 1], 0, height - 1)
    for f in np.flatnonzero(ok & (np.abs(area2) > 1e-12) & np.isfinite(area2)):
        if hi[f, 0] < 0 or lo[f, 0] > width - 1 or hi[f, 1] < 0 or lo[f, 1] > height - 1:
            continue
        xs = np.arange(x0[f], x1[f] + 1)
        ys = np.arange(y0[f], y1[f] + 1)
        px, py = np.meshgrid(xs, ys)
        a, b, c = tv[f]
        w1 = ((px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])) / area2[f]
        w2 = ((b[0] - a[0]) * (py - a[1]) - (px - a[0]) * (b[1] - a[1])) / area2[f]
        w0 = 1.0 - w1 - w2
        inside = (w0 >= -_EPS) & (w1 >= -_EPS) & (w2 >= -_EPS)
        free = tri_id[y0[f]:y1[f] + 1, x0[f]:x1[f] + 1] < 0
        take = inside & free
        if not take.any():
            continue
        va = attrs[faces[f]]                             # (3,k)
        vals = w0[take, None] * va[0] + w1[take, None] * va[1] + w2[take, None] * va[2]
        yy, xx = py[take], px[take]
        amap[yy, xx] = vals.astype(np.float32)
        tri_id[yy, xx] = f
    return amap, tri_id
