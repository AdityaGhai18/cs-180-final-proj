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
from .texture import Placement, triplanar_placement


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

    def with_vertices(self, new_vertices: np.ndarray) -> Mesh:
        """Replace positions in vertex order while retaining topology and attributes."""
        vertices = np.asarray(new_vertices, dtype=np.float64).reshape(-1, 3)
        if len(vertices) != len(self.vertices):
            raise ValueError("replacement vertices must preserve the vertex count")
        return Mesh(vertices, self.faces, self.attributes.copy())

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


def attach_uv_ref(mesh: Mesh, placement: Placement, K: Intrinsics) -> Mesh:
    """Store frame-0 projection UV for newly created vertices in C_0."""
    if "uv_ref" in mesh.attributes:
        return mesh
    vertices = mesh.vertices
    projectable = np.isfinite(vertices).all(axis=1) & (vertices[:, 2] > 0)
    uv_ref = np.full((len(vertices), 2), np.nan)
    uv_ref[projectable] = placement.uv_from_points(K, vertices[projectable])
    return Mesh(vertices, mesh.faces, {**mesh.attributes, "uv_ref": uv_ref})


def attach_obj_ref(mesh: Mesh) -> Mesh:
    """Store each vertex's creation-time object coordinate as ``obj_ref``.

    Methods that later move vertices (bundle adjustment) display texture coordinates
    interpolated from ``obj_ref``, so a surface point keeps its coordinate (spec §6.8).
    """
    if "obj_ref" in mesh.attributes:
        return mesh
    return Mesh(mesh.vertices, mesh.faces,
                {**mesh.attributes, "obj_ref": mesh.vertices.copy()})


def reference_diagonal(mesh: Mesh) -> float:
    """Return the reference mesh's axis-aligned bounding-box diagonal."""
    _, diagonal = triplanar_placement(mesh.vertices, repeats=1)
    return diagonal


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
    return make_sheet(width, height, (n, n))


def make_sheet(width: float = 0.3, height: float = 0.2, n: tuple[int, int] = (60, 40)) -> Mesh:
    """Flat xy sheet with n subdivisions along x and y, and (x, y) / width UVs."""
    nx, ny = n
    x = np.linspace(-width / 2, width / 2, nx + 1)
    y = np.linspace(-height / 2, height / 2, ny + 1)
    X, Y = np.meshgrid(x, y)  # rows indexed by y
    v = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    faces = _grid_faces(ny + 1, nx + 1)  # (a,b,c): +x then +y -> +z normal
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


# --------------------------------------------------------------------------
# Primitive fits (spec 6.3). Each fit clips its mesh to the observed points'
# extent along the fit's own parameterisation. Camera at the origin, +z
# forward (OpenCV).
# --------------------------------------------------------------------------


def _scale(points: np.ndarray) -> float:
    """Bounding-box diagonal: the length scale for RANSAC thresholds."""
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def _perp_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit (u, v) with u x v = axis."""
    helper = np.eye(3)[int(np.argmin(np.abs(axis)))]
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def _circular_range(angles: np.ndarray) -> tuple[float, float]:
    """Smallest arc (start, length) covering ``angles``: the complement of the largest gap."""
    a = np.sort(np.mod(angles, 2 * np.pi))
    gaps = np.diff(np.concatenate([a, [a[0] + 2 * np.pi]]))
    i = int(np.argmax(gaps))
    return float(a[(i + 1) % len(a)]), float(2 * np.pi - gaps[i])


def _observed(fit, points: np.ndarray | None) -> np.ndarray:
    """Points that define the clipped extent.

    ``points=None`` means the fit's own inliers (outliers excluded); explicit
    ``points`` are used as given, in full.
    """
    if points is None:
        if fit.points is None:
            raise ValueError("fit has no stored points; pass points explicitly")
        return fit.points[fit.inliers]
    return np.asarray(points, dtype=float).reshape(-1, 3)


@dataclass
class PlaneFit:
    """Plane ``normal . x + d = 0``; the normal faces the camera (``d >= 0``).

    ``points`` are the fitted points and ``inliers`` a bool mask over them.
    ``to_mesh()`` clips to the inliers; ``to_mesh(pts)`` clips to all of ``pts``.
    """

    normal: np.ndarray
    d: float
    inliers: np.ndarray
    points: np.ndarray | None = field(default=None, repr=False)

    def to_mesh(self, points: np.ndarray | None = None, n: int = 64) -> Mesh:
        """Grid over the in-plane bounding box of the observed points (own inliers if ``points`` is None)."""
        obs = _observed(self, points)
        e1, e2 = _perp_basis(self.normal)  # e1 x e2 = normal
        foot = -self.d * self.normal
        s, t = (obs - foot) @ e1, (obs - foot) @ e2
        s0, s1, t0, t1 = s.min(), s.max(), t.min(), t.max()
        S, T = np.meshgrid(np.linspace(s0, s1, n + 1), np.linspace(t0, t1, n + 1))
        v = foot + S.ravel()[:, None] * e1 + T.ravel()[:, None] * e2
        width = max(s1 - s0, 1e-12)
        uv = np.stack([S.ravel(), T.ravel()], axis=1) / width
        return Mesh(v, _grid_faces(n + 1, n + 1), {"uv_mesh": uv})


def fit_plane(points: np.ndarray, iters: int = 500, thresh_frac: float = 0.01, seed: int = 0) -> PlaneFit:
    """RANSAC plane (inlier distance ``thresh_frac`` x bbox diagonal), refined by SVD on the inliers."""
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(P) < 3:
        raise ValueError("need at least 3 points to fit a plane")
    rng = np.random.default_rng(seed)
    thresh = thresh_frac * _scale(P)
    best, best_count = None, -1
    for _ in range(iters):
        tri = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        norm = np.linalg.norm(nrm)
        if norm < 1e-12:
            continue
        nrm /= norm
        mask = np.abs((P - tri[0]) @ nrm) < thresh
        if mask.sum() > best_count:
            best, best_count = mask, int(mask.sum())
    if best is None or best_count < 3:
        raise ValueError("degenerate points: no plane found")
    centroid = P[best].mean(axis=0)
    normal = np.linalg.svd(P[best] - centroid, full_matrices=False)[2][2]
    inliers = np.abs((P - centroid) @ normal) < thresh
    d = -float(normal @ centroid)
    if d < 0:  # face the camera at the origin
        normal, d = -normal, -d
    return PlaneFit(normal, d, inliers, P)


@dataclass
class CylinderFit:
    """Infinite cylinder: ``point`` on the axis, unit ``axis``, ``radius``.

    ``points`` are the fitted points and ``inliers`` a bool mask over them.
    ``to_mesh()`` clips to the inliers; ``to_mesh(pts)`` clips to all of ``pts``.
    """

    point: np.ndarray
    axis: np.ndarray
    radius: float
    inliers: np.ndarray
    points: np.ndarray | None = field(default=None, repr=False)

    def to_mesh(self, points: np.ndarray | None = None, n: int = 64) -> Mesh:
        """Uncapped patch over the angular and axial range of the observed points; outward normals."""
        obs = _observed(self, points)
        u, v = _perp_basis(self.axis)  # u x v = axis
        q = obs - self.point
        t = q @ self.axis
        theta0, span = _circular_range(np.arctan2(q @ v, q @ u))
        t0, t1 = t.min(), t.max()
        T, H = np.meshgrid(theta0 + np.linspace(0, span, n + 1), np.linspace(t0, t1, n + 1))
        Tr, Hr = T.ravel()[:, None], H.ravel()[:, None]
        verts = self.point + self.radius * (np.cos(Tr) * u + np.sin(Tr) * v) + Hr * self.axis
        uv = np.stack([T.ravel() * self.radius, H.ravel()], axis=1) / max(t1 - t0, 1e-12)
        # e_theta x e_axis points outward for a right-handed (u, v, axis) frame
        return Mesh(verts, _grid_faces(n + 1, n + 1), {"uv_mesh": uv})


def _knn_normals(P: np.ndarray, k: int = 20) -> np.ndarray:
    from scipy.spatial import cKDTree

    k = min(k, len(P))
    idx = cKDTree(P).query(P, k=k)[1]
    nb = P[idx] - P[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    return np.linalg.eigh(cov)[1][:, :, 0]  # smallest-eigenvalue direction


def _cyl_dist(P: np.ndarray, point: np.ndarray, axis: np.ndarray) -> np.ndarray:
    q = P - point
    return np.linalg.norm(q - np.outer(q @ axis, axis), axis=1)


def fit_cylinder(points: np.ndarray, iters: int = 500, seed: int = 0) -> CylinderFit:
    """RANSAC on axis and radius, then a robust least-squares polish.

    Candidates come from two points with k-NN PCA normals: the axis is
    perpendicular to both normals, and the circle in the cross-section follows
    from the two point/normal lines. The polish minimises point-to-surface
    distance (soft-L1) over axis direction, axis offset and radius, followed by
    plain least squares on a 3-sigma (MAD) inlier set, since soft-L1 alone is
    biased low on partial arcs. Radius error (%) at sigma = 1% of size, 20%
    outliers, 1600 inliers, 8 seeds (before -> after):
    180 deg: 0.1..1.2 -> 0.1..0.2; 120 deg: 3.1..8.8 -> 0.1..3.0;
    90 deg: 11..18 -> 1.2..8.9 (still unreliable below ~120 deg).
    """
    from scipy.optimize import least_squares

    P = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(P) < 10:
        raise ValueError("need at least 10 points to fit a cylinder")
    rng = np.random.default_rng(seed)
    scale = _scale(P)
    thresh = 0.02 * scale
    normals = _knn_normals(P)
    best, best_count = None, -1
    for _ in range(iters):
        i, j = rng.choice(len(P), 2, replace=False)
        axis = np.cross(normals[i], normals[j])
        norm = np.linalg.norm(axis)
        if norm < 0.2:
            continue
        axis /= norm
        u, v = _perp_basis(axis)
        p = np.array([[P[i] @ u, P[i] @ v], [P[j] @ u, P[j] @ v]])
        m = np.array([[normals[i] @ u, normals[i] @ v], [normals[j] @ u, normals[j] @ v]])
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
        A = np.array([m[0], -m[1]]).T
        if abs(np.linalg.det(A)) < 0.1:
            continue
        t = np.linalg.solve(A, p[1] - p[0])
        c2 = p[0] + t[0] * m[0]
        radius = float(np.linalg.norm(p[0] - c2))
        if not (1e-3 * scale < radius < 5 * scale):
            continue
        centre = c2[0] * u + c2[1] * v
        count = int(np.sum(np.abs(_cyl_dist(P, centre, axis) - radius) < thresh))
        if count > best_count:
            best, best_count = (centre, axis, radius), count
    if best is None:
        raise ValueError("degenerate points: no cylinder candidate found")

    centre, axis, radius = best
    u, v = _perp_basis(axis)

    def unpack(x):
        a = axis + x[0] * u + x[1] * v
        a = a / np.linalg.norm(a)
        return centre + x[2] * u + x[3] * v, a, x[4]

    def residual(x):
        c, a, r = unpack(x)
        return _cyl_dist(P, c, a) - r

    sol = least_squares(residual, [0, 0, 0, 0, radius], loss="soft_l1", f_scale=thresh / 2)
    # The soft-L1 fit is biased on partial arcs (one-sided outliers pull the
    # radius). Re-estimate with plain least squares on a tightened inlier set.
    x = sol.x
    for _ in range(5):
        res = residual(x)
        sigma = 1.4826 * np.median(np.abs(res - np.median(res)))
        keep = np.abs(res) < max(3 * sigma, 1e-9 * scale)
        if keep.sum() < 10:
            break
        x = least_squares(lambda y: residual(y)[keep], x).x
    centre, axis, radius = unpack(x)
    centre = centre - (centre @ axis) * axis  # axis point closest to the origin
    inliers = np.abs(_cyl_dist(P, centre, axis) - radius) < thresh
    return CylinderFit(centre, axis, float(radius), inliers, P)


@dataclass
class EllipsoidFit:
    """Ellipsoid: ``center``, semi-axis lengths ``axes`` along the columns of rotation ``R``.

    There is no inlier set: ``to_mesh()`` clips to all fitted ``points`` (outliers
    included); ``to_mesh(pts)`` clips to all of ``pts``.
    """

    center: np.ndarray
    axes: np.ndarray
    R: np.ndarray
    points: np.ndarray | None = field(default=None, repr=False)

    def to_mesh(self, points: np.ndarray | None = None, n: int = 64) -> Mesh:
        """Patch over the observed (theta, phi) box about the centre (polar axis = local z); outward normals."""
        if points is None:
            if self.points is None:
                raise ValueError("fit has no stored points; pass points explicitly")
            points = self.points
        local = (np.asarray(points, dtype=float) - self.center) @ self.R / self.axes
        r = np.linalg.norm(local, axis=1)
        keep = r > 1e-12
        local, r = local[keep], r[keep]
        theta = np.arccos(np.clip(local[:, 2] / r, -1, 1))
        phi0, span = _circular_range(np.arctan2(local[:, 1], local[:, 0]))
        Th, Ph = np.meshgrid(np.linspace(theta.min(), theta.max(), n + 1), phi0 + np.linspace(0, span, n + 1))
        # rows follow phi, columns follow theta
        d = np.stack([np.sin(Th) * np.cos(Ph), np.sin(Th) * np.sin(Ph), np.cos(Th)], axis=-1).reshape(-1, 3)
        verts = self.center + (d * self.axes) @ self.R.T
        uv = np.stack([Ph.ravel(), Th.ravel()], axis=1) * (self.axes.mean() / _ASYM_TILE_M)
        # e_theta x e_phi points outward, and rows=phi, cols=theta give that order
        return Mesh(verts, _grid_faces(n + 1, n + 1), {"uv_mesh": uv})


def fit_ellipsoid(points: np.ndarray) -> EllipsoidFit:
    """Algebraic least squares of x'Ax + 2b'x = 1 on mean-centred points.

    Raises ValueError if the points do not determine a quadric (rank
    deficient, e.g. coplanar) or the quadric is not a real ellipsoid (A not
    positive-definite).
    """
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(P) < 9:
        raise ValueError("need at least 9 points to fit an ellipsoid")
    mean = P.mean(axis=0)
    Q = P - mean
    x, y, z = Q.T
    D = np.stack([x * x, y * y, z * z, 2 * y * z, 2 * x * z, 2 * x * y, 2 * x, 2 * y, 2 * z], axis=1)
    if np.linalg.matrix_rank(D, tol=1e-8 * np.linalg.norm(D, 2)) < 9:
        raise ValueError("degenerate points: they do not determine an ellipsoid")
    c = np.linalg.lstsq(D, np.ones(len(D)), rcond=None)[0]
    A = np.array([[c[0], c[5], c[4]], [c[5], c[1], c[3]], [c[4], c[3], c[2]]])
    b = c[6:9]
    w = np.linalg.eigvalsh(A)
    if w[0] <= 1e-12 * max(w[-1], 1e-300):
        raise ValueError("fitted quadric is not positive-definite (not an ellipsoid)")
    centre = -np.linalg.solve(A, b)
    k = 1.0 + b @ np.linalg.solve(A, b)
    if k <= 0:
        raise ValueError("fitted quadric is not a real ellipsoid")
    evals, evecs = np.linalg.eigh(A / k)
    R = evecs.copy()
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    return EllipsoidFit(centre + mean, 1.0 / np.sqrt(evals), R, P)
