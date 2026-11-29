"""Ground truth from a known mesh and pose: dense maps and landmarks.

3D texture coordinates follow plan §Texture placement: a surface point gets
the uv of its projection through the frame-0 camera, and only if it is visible
in frame 0. Visibility is a depth test with 1% relative tolerance against a
rendered depth map (NaN where the object is not visible).
"""
from __future__ import annotations

import numpy as np

from ..camera import Intrinsics, project, transform
from ..mesh import Mesh
from ..render import Open3DRaycastRenderer, RenderOutput
from ..texture import Placement
from .schema import DenseGTFrame, Landmark, LandmarkSet

REL_TOL = 0.01


def depth_test(K: Intrinsics, P_cam: np.ndarray, depth: np.ndarray, rel_tol: float = REL_TOL):
    """Project camera-frame points and test them against a depth map.

    Returns ``(uv, in_frame, visible)``. ``in_frame``: Z > 0 and the projection
    falls on a pixel (pixel-centre convention). ``visible``: in frame and
    ``|Z - Z_map| <= rel_tol * Z_map``, where Z_map is the depth map sampled
    bilinearly (if all 4 taps are finite) or at the nearest pixel; either passing
    counts. NaN depth means "not visible there".
    """
    P = np.asarray(P_cam, float).reshape(-1, 3)
    H, W = depth.shape
    z = P[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = project(K, P)
    in_frame = ((z > 0) & np.isfinite(uv).all(axis=1)
                & (uv[:, 0] >= -0.5) & (uv[:, 0] < W - 0.5)
                & (uv[:, 1] >= -0.5) & (uv[:, 1] < H - 0.5))
    visible = np.zeros(len(P), bool)
    idx = np.nonzero(in_frame)[0]
    if idx.size == 0:
        return uv, in_frame, visible
    u, v, zi = uv[idx, 0], uv[idx, 1], z[idx]

    def close(Zm):
        with np.errstate(invalid="ignore"):
            return np.isfinite(Zm) & (np.abs(zi - Zm) <= rel_tol * Zm)

    near = depth[np.clip(np.rint(v).astype(int), 0, H - 1), np.clip(np.rint(u).astype(int), 0, W - 1)]
    x0 = np.clip(np.floor(u).astype(int), 0, W - 2)
    y0 = np.clip(np.floor(v).astype(int), 0, H - 2)
    fx, fy = np.clip(u - x0, 0, 1), np.clip(v - y0, 0, 1)
    bil = (depth[y0, x0] * (1 - fx) * (1 - fy) + depth[y0, x0 + 1] * fx * (1 - fy)
           + depth[y0 + 1, x0] * (1 - fx) * fy + depth[y0 + 1, x0 + 1] * fx * fy)
    visible[idx] = close(near) | close(bil)
    return uv, in_frame, visible


def dense_gt_frame(
    mesh: Mesh,
    T_t: np.ndarray,
    T_0: np.ndarray,
    K: Intrinsics,
    placement: Placement,
    frame0_render: RenderOutput,
    *,
    render_t: RenderOutput | None = None,
    mask_t: np.ndarray | None = None,
    frame0_mask: np.ndarray | None = None,
    renderer: Open3DRaycastRenderer | None = None,
) -> DenseGTFrame:
    """Dense ground truth for frame t of a rigid mesh.

    ``uv_ref = placement.uv_from_points(K, transform(T_0, obj_xyz))`` where the
    surface point passes the depth test against ``frame0_render`` restricted to
    ``frame0_mask`` (default: its hits), NaN elsewhere. ``visible`` is
    ``mask_t`` (default: hits of ``render_t``, rendered here if not given);
    ``obj_xyz`` and ``depth`` are NaN outside it.
    """
    if render_t is None:
        render_t = (renderer or Open3DRaycastRenderer()).render(mesh, T_t, K)
    vis = np.asarray(render_t.hit if mask_t is None else mask_t, bool)
    m0 = np.asarray(frame0_render.hit if frame0_mask is None else frame0_mask, bool)
    depth0 = np.where(m0, frame0_render.depth, np.nan)

    obj_xyz = np.where(vis[..., None], render_t.obj_xyz, np.nan)
    P0 = transform(T_0, obj_xyz[vis])
    _, _, ok = depth_test(K, P0, depth0)
    uv_vis = np.full((len(P0), 2), np.nan)
    uv_vis[ok] = placement.uv_from_points(K, P0[ok])
    uv_ref = np.full(vis.shape + (2,), np.nan)
    uv_ref[vis] = uv_vis
    return DenseGTFrame(
        uv_ref=uv_ref.astype(np.float32),
        obj_xyz=obj_xyz.astype(np.float32),
        depth=np.where(vis, render_t.depth, np.nan).astype(np.float32),
        T_cam_obj=np.asarray(T_t, np.float64),
        visible=vis,
    )


def _farthest_points(X: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    chosen = [int(rng.integers(len(X)))]
    d = np.linalg.norm(X - X[chosen[0]], axis=1)
    for _ in range(min(n, len(X)) - 1):
        chosen.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(X - X[chosen[-1]], axis=1))
    return np.array(chosen)


def landmarks_from_mesh(
    mesh: Mesh,
    poses: list[np.ndarray],
    K: Intrinsics,
    depth_frames,
    n: int = 30,
    seed: int = 0,
    source: str = "synthetic",
    strength: str = "exact",
    *,
    clip_id: str = "synthetic/unnamed",
    clip_identity: dict | None = None,
) -> LandmarkSet:
    """Landmarks at mesh vertices, chosen by farthest-point sampling (object
    frame) among vertices visible at frame 0.

    Per frame, the state is ``out_of_frame`` if the projection leaves the image
    (or is behind the camera), ``visible`` if it passes the depth test against
    ``depth_frames[t]`` (NaN where the object is not visible), else ``occluded``.
    Every frame gets an entry, with the projected position.
    """
    V = mesh.vertices
    _, _, vis0 = depth_test(K, transform(poses[0], V), np.asarray(depth_frames[0]))
    cand = np.nonzero(vis0)[0]
    if cand.size == 0:
        raise ValueError("landmarks_from_mesh: no mesh vertex is visible at frame 0")
    pick = cand[_farthest_points(V[cand], n, np.random.default_rng(seed))]

    tracks: list[dict[int, tuple[float, float, str]]] = [{} for _ in pick]
    for t, T in enumerate(poses):
        uv, in_frame, vis = depth_test(K, transform(T, V[pick]), np.asarray(depth_frames[t]))
        for i in range(len(pick)):
            state = "visible" if vis[i] else ("occluded" if in_frame[i] else "out_of_frame")
            tracks[i][t] = (float(uv[i, 0]), float(uv[i, 1]), state)

    return LandmarkSet(
        clip_id=clip_id,
        clip_identity=clip_identity or {},
        source=source,
        strength=strength,
        annotator="wrap3d.groundtruth.mesh_projection",
        target={"object": "synthetic mesh", "mask_source": "gt"},
        frames=list(range(len(poses))),
        landmarks=[Landmark(i, 0, tr) for i, tr in enumerate(tracks)],
        notes=f"mesh vertices {pick.tolist()}; depth-test visibility, {REL_TOL:.0%} tolerance",
    )
