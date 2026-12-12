"""Texture coordinates that follow the object's surface, so the texture wraps around it.

The triplanar texture is a function of 3D position seen along three axes: on a surface that
faces the camera it is a straight projection, so a checker keeps the same square size right
up to the outline, like a slide projector on a curtain. Printed fabric would bunch up where
the surface curves away. Here each vertex gets a 2D coordinate measured along the surface:

- ``lscm``: least-squares conformal map (Levy et al. 2002). It flattens the mesh keeping
  angles, so the pattern's squares stay square on the surface and shrink on screen where
  the surface turns away. A weak pull towards a ``prior`` (the frame-0 x, y) fixes the free
  rotation and position; ``rescale_to_area`` then makes one texture unit one unit of surface.
- Grown pieces are solved the same way with strong ``anchors``: the vertices that overlap the
  old surface take the old coordinates there, so the pattern continues across the seam.

A few thousand vertices solve in a few ms (sparse normal equations, SuperLU); large meshes
are solved on a coarser grid and interpolated (``grid_uv``).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ANCHOR_WEIGHT = 10.0    # vs the conformal energy, per vertex (relative to the mean face)
PRIOR_WEIGHT = 1e-3     # just enough to fix the free similarity transform
PIN_WEIGHT = 1e3        # vertices whose value is already known (the coarse solve)


def _faces_for_uv(faces: np.ndarray) -> np.ndarray:
    """Meshes from ``mesh_from_depth`` are wound towards the camera; flipped, (u, v) = (x, y)
    of a camera-facing plane is orientation preserving (so the texture is not mirrored)."""
    return np.asarray(faces)[:, [0, 2, 1]]


def lscm(vertices: np.ndarray, faces: np.ndarray, prior: np.ndarray,
         anchors: np.ndarray | None = None, anchor_uv: np.ndarray | None = None,
         prior_weight: float = PRIOR_WEIGHT, anchor_weight: float = ANCHOR_WEIGHT) -> np.ndarray:
    """(V, 2) coordinates minimizing the conformal energy + a weak pull to ``prior`` (V, 2)
    + a strong pull of vertices ``anchors`` to ``anchor_uv``. Vertices in no face get the prior."""
    V = np.asarray(vertices, np.float64)
    F = _faces_for_uv(faces)
    n = len(V)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    nrm = np.cross(e1, e2)
    dbl = np.linalg.norm(nrm, axis=1)  # 2 * area
    l1 = np.linalg.norm(e1, axis=1)
    ok = (dbl > 1e-12 * max(np.median(dbl), 1e-30)) & (l1 > 0) & np.isfinite(dbl)
    F, e1, e2, dbl, l1, nrm = F[ok], e1[ok], e2[ok], dbl[ok], l1[ok], nrm[ok]
    m = len(F)
    if m == 0:
        return np.asarray(prior, np.float64).copy()
    # local 2D coordinates: q0 = 0, q1 = (|e1|, 0), q2 = (e2.x, e2.y), counter-clockwise
    xh = e1 / l1[:, None]
    yh = np.cross(nrm / dbl[:, None], xh)
    q = np.zeros((m, 3, 2))
    q[:, 1, 0] = l1
    q[:, 2, 0], q[:, 2, 1] = (e2 * xh).sum(1), (e2 * yh).sum(1)
    # grad(phi_j) = rot90(q_l - q_k) / (2A) for (j, k, l) cyclic
    g = np.zeros((m, 3, 2))
    for j, (k, l) in enumerate(((1, 2), (2, 0), (0, 1))):
        d = q[:, l] - q[:, k]
        g[:, j, 0], g[:, j, 1] = -d[:, 1] / dbl, d[:, 0] / dbl
    sw = np.sqrt(dbl / 2)[:, None]  # sqrt(area)
    # Cauchy-Riemann: grad v = rot90(grad u): rows  gv_x + gu_y = 0  and  gv_y - gu_x = 0
    rows = np.arange(m)
    cols_u, cols_v = F, F + n
    r_i, c_i, val = [], [], []
    for row_off, (cu, cv) in ((0, (g[..., 1], g[..., 0])), (m, (-g[..., 0], g[..., 1]))):
        r = np.repeat(rows + row_off, 3)
        r_i += [r, r]
        c_i += [cols_u.ravel(), cols_v.ravel()]
        val += [(cu * sw).ravel(), (cv * sw).ravel()]
    A = sp.csr_matrix((np.concatenate(val), (np.concatenate(r_i), np.concatenate(c_i))),
                      shape=(2 * m, 2 * n))
    mean_area = float(np.mean(dbl) / 2)
    h2 = float(np.mean(l1) ** 2)
    scale = mean_area / h2  # puts the pull terms on the conformal energy's scale
    w = np.full(n, prior_weight * scale)
    target = np.asarray(prior, np.float64).copy()
    if anchors is not None and len(anchors):
        w[anchors] = anchor_weight * scale
        target[anchors] = anchor_uv
    W = sp.diags(np.concatenate([w, w]))
    M = (A.T @ A + W).tocsc()
    b = np.concatenate([w * target[:, 0], w * target[:, 1]])
    x = spla.spsolve(M, b)
    return np.column_stack([x[:n], x[n:]])


def rescale_to_area(uv: np.ndarray, vertices: np.ndarray, faces: np.ndarray,
                    center: np.ndarray | None = None) -> np.ndarray:
    """Scale ``uv`` about ``center`` (default: its median) so the flattened area equals the
    surface area: one texture unit is then one unit of length on the surface."""
    V = np.asarray(vertices, float)
    a3 = np.linalg.norm(np.cross(V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]]), axis=1).sum()
    d1, d2 = uv[faces[:, 1]] - uv[faces[:, 0]], uv[faces[:, 2]] - uv[faces[:, 0]]
    a2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum()
    if not (np.isfinite(a2) and a2 > 0):
        return uv
    c = np.nanmedian(uv, axis=0) if center is None else center
    return c + (uv - c) * np.sqrt(a3 / a2)


def face_uv(uv_vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(F, 3, 2) float32 per-face corner coordinates, for ``pixel_uv`` (cache per mesh)."""
    return np.ascontiguousarray(np.asarray(uv_vertices, np.float32)[faces])


def pixel_uv(face_uvs: np.ndarray, tri_id: np.ndarray, bary: np.ndarray,
             hit: np.ndarray) -> np.ndarray:
    """(H, W, 2) surface coordinates of a render: barycentric blend of the hit face's
    corners (``face_uv``); NaN where not ``hit``."""
    out = np.full(hit.shape + (2,), np.nan, np.float32)
    if not hit.any():
        return out
    rows, cols = np.flatnonzero(hit.any(1)), np.flatnonzero(hit.any(0))
    sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    h = hit[sl]
    f = face_uvs[tri_id[sl][h]]                       # (N, 3, 2)
    b = bary[sl][h].astype(np.float32)
    val = f[:, 0] + b[:, :1] * (f[:, 1] - f[:, 0]) + b[:, 1:] * (f[:, 2] - f[:, 0])
    sub = out[sl]
    sub[h] = val
    return out


def grid_uv(vertices: np.ndarray, faces: np.ndarray, pixels: np.ndarray, prior: np.ndarray,
            max_vertices: int = 6000) -> np.ndarray:
    """``lscm`` of a mesh built on a pixel grid (``pixels``: (V, 2) column, row per vertex),
    solved on every k-th grid row and column when it is large and interpolated back."""
    pixels = np.rint(np.asarray(pixels)).astype(np.int64)
    k = max(1, int(np.ceil(np.sqrt(len(vertices) / max_vertices))))
    if k == 1:
        return lscm(vertices, faces, prior)
    # coarse vertices: grid nodes on multiples of k; coarse faces: quads of 4 such nodes
    x0, y0 = pixels.min(0)
    gx, gy = (pixels[:, 0] - x0), (pixels[:, 1] - y0)
    step = max(int(np.gcd.reduce(np.concatenate([gx, gy]))), 1)  # meshes built at a stride
    gx, gy = gx // step, gy // step
    H, W = gy.max() + 1, gx.max() + 1
    index = np.full((H, W), -1, np.int64)
    index[gy, gx] = np.arange(len(pixels))
    sub = index[::k, ::k]
    a, b, c, d = sub[:-1, :-1], sub[:-1, 1:], sub[1:, :-1], sub[1:, 1:]
    quad = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    # same winding as mesh_from_depth: (a, c, b) and (b, c, d)
    cf = np.concatenate([np.stack([a[quad], c[quad], b[quad]], 1), np.stack([b[quad], c[quad], d[quad]], 1)])
    used = np.unique(cf)
    if len(cf) < 8:
        return lscm(vertices, faces, prior)
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used))
    uv_c = lscm(np.asarray(vertices)[used], remap[cf], np.asarray(prior)[used])
    # back to every vertex. Within a coarse cell the map is close to affine in 3D position
    # (the tangent plane), not in pixel position: on a steep side many surface units share a
    # pixel, and pixel-linear interpolation would squash the texture there like a projection.
    # Each cell: least-squares affine map 3D -> uv through its corner nodes (min-norm along
    # the normal, where the corners are coplanar).
    V = np.asarray(vertices, np.float64)
    grid = np.full(sub.shape + (2,), np.nan)
    sy, sx = np.nonzero(sub >= 0)
    have = remap[sub[sy, sx]] >= 0
    grid[sy[have], sx[have]] = uv_c[remap[sub[sy[have], sx[have]]]]
    gpos = np.full(sub.shape + (3,), np.nan)
    gpos[sy, sx] = V[sub[sy, sx]]
    cy = np.minimum(gy // k, grid.shape[0] - 2)
    cx = np.minimum(gx // k, grid.shape[1] - 2)
    cells, inv = np.unique(cy * grid.shape[1] + cx, return_inverse=True)
    ccy, ccx = cells // grid.shape[1], cells % grid.shape[1]
    corner_uv = np.stack([grid[ccy + a, ccx + b] for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))], 1)
    corner_p = np.stack([gpos[ccy + a, ccx + b] for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))], 1)
    full_cell = np.isfinite(corner_uv).all((1, 2)) & np.isfinite(corner_p).all((1, 2))
    bil = np.full((len(V), 2), np.nan)
    if full_cell.any():
        P = corner_p[full_cell]
        c = P.mean(1, keepdims=True)
        X = P - c                                    # (n, 4, 3)
        Y = corner_uv[full_cell]                     # (n, 4, 2)
        coef = np.linalg.pinv(X, rcond=1e-3) @ (Y - Y.mean(1, keepdims=True))  # (n, 3, 2)
        idx = np.full(len(cells), -1)
        idx[np.flatnonzero(full_cell)] = np.arange(full_cell.sum())
        vi = idx[inv]
        okv = vi >= 0
        j = vi[okv]
        bil[okv] = Y.mean(1)[j] + np.einsum("nk,nkd->nd", V[okv] - c[j, 0], coef[j])
    out = bil
    miss = ~np.isfinite(out).all(1)
    if miss.any():
        # the outline band (cells without 4 solved nodes, often steep sides that turn into view
        # later): solved at full resolution, pinned to the interpolated values around it
        from scipy.spatial import cKDTree
        solved = np.isfinite(grid).all(-1)
        ny, nx = np.nonzero(solved)
        tree = cKDTree(np.column_stack([ny * k, nx * k]))
        _, j = tree.query(np.column_stack([gy[miss], gx[miss]]))
        node = sub[ny[j], nx[j]]
        guess = out.copy()  # start: the prior around the nearest solved node
        guess[miss] = grid[ny[j], nx[j]] + (np.asarray(prior)[miss] - np.asarray(prior)[node])
        F = np.asarray(faces)
        fm = miss[F].any(1)
        verts = np.unique(F[fm])
        local = np.full(len(vertices), -1, np.int64)
        local[verts] = np.arange(len(verts))
        pinned = np.flatnonzero(~miss[verts])
        band = lscm(np.asarray(vertices)[verts], local[F[fm]], guess[verts], pinned,
                    out[verts[pinned]], anchor_weight=PIN_WEIGHT)
        out = guess
        out[verts] = np.where(miss[verts, None], band, out[verts])
    return out


def fit_rigid_2d(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R (2x2, no reflection) and shift t minimizing |src @ R.T + t - dst|^2."""
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, d]) @ U.T
    return R, md - ms @ R.T


def fade_from_seam(residual: np.ndarray, seam_points: np.ndarray, points: np.ndarray,
                   sigma: float) -> np.ndarray:
    """Per point, the seam ``residual`` (at ``seam_points``) averaged with Gaussian weights by
    3D distance and faded to 0 over ~2 ``sigma`` away from the seam."""
    from scipy.spatial import cKDTree
    k = min(16, len(seam_points))
    d, j = cKDTree(seam_points).query(points, k=k, distance_upper_bound=3 * sigma)
    d, j = np.atleast_2d(d.T).T, np.atleast_2d(j.T).T
    w = np.where(np.isfinite(d), np.exp(-0.5 * (np.nan_to_num(d, posinf=0) / sigma) ** 2), 0.0)
    w[~np.isfinite(d)] = 0.0
    jj = np.where(j < len(seam_points), j, 0)
    wsum = w.sum(1, keepdims=True)
    avg = (w[..., None] * residual[jj]).sum(1) / np.maximum(wsum, 1e-12)
    fade = np.exp(-0.5 * (np.where(np.isfinite(d[:, :1]), d[:, :1], np.inf) / sigma) ** 2)
    return np.where(wsum > 0, avg * fade, 0.0)
