"""Ground truth from a known mesh and pose: dense maps and landmarks.

3D texture coordinates follow plan §Texture placement. Rigid surfaces use the
frame-0 projection of each visible point. Deforming surfaces interpolate
coordinates stored on the mesh vertices at frame 0.
"""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import open3d as o3d

from ..camera import Intrinsics, invert_pose, project, transform
from ..mesh import Mesh
from ..render import Open3DRaycastRenderer, RenderOutput
from ..texture import Placement
from .schema import DenseGTFrame, Landmark, LandmarkSet

REL_TOL = 0.01
EDGE_MARGIN_PX = 3
MIN_FACING = 0.3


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


def vertex_normals(mesh: Mesh) -> np.ndarray:
    """Area-weighted unit vertex normals, oriented like the faces' winding."""
    tri = mesh.vertices[mesh.faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(mesh.vertices)
    for k in range(3):
        np.add.at(vn, mesh.faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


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
    """Dense ground truth for frame t, rendering the current mesh geometry.

    ``uv_ref = placement.uv_from_points(K, transform(T_0, obj_xyz))`` where the
    surface point passes the depth test against ``frame0_render`` restricted to
    ``frame0_mask`` (default: its hits), NaN elsewhere. A mesh with fixed
    per-vertex ``uv_ref`` uses the barycentrically interpolated render attribute
    instead. ``visible`` is
    ``mask_t`` (default: hits of ``render_t``, rendered here if not given);
    ``obj_xyz`` and ``depth`` are NaN outside it.
    """
    fixed_uv = "uv_ref" in mesh.attributes
    if render_t is None:
        render_t = (renderer or Open3DRaycastRenderer()).render(
            mesh, T_t, K, attributes=["uv_ref"] if fixed_uv else None)
    vis = np.asarray(render_t.hit if mask_t is None else mask_t, bool)

    obj_xyz = np.where(vis[..., None], render_t.obj_xyz, np.nan)
    if fixed_uv:
        uv_ref = np.where(vis[..., None], render_t.attrs["uv_ref"], np.nan)
    else:
        m0 = np.asarray(frame0_render.hit if frame0_mask is None else frame0_mask, bool)
        depth0 = np.where(m0, frame0_render.depth, np.nan)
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


def _ray_hit(scene, origin: np.ndarray, points: np.ndarray) -> np.ndarray:
    rays = np.concatenate([np.broadcast_to(origin, points.shape), points - origin], axis=1)
    return scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()


def _vertex_visibility(scene, K: Intrinsics, T_cam_obj: np.ndarray, V: np.ndarray,
                       visible_pixels: np.ndarray, rel_tol: float = REL_TOL, *,
                       occluder: tuple[o3d.t.geometry.RaycastingScene, np.ndarray] | None = None):
    """``(uv, in_frame, visible)`` for mesh vertices ``V`` (object frame).

    ``visible``: in frame; the ray from the camera centre to the vertex hits the
    mesh no earlier than ``(1 - rel_tol)`` of the way (no self-occlusion, the
    1% depth test along the ray); and some pixel of the 3x3 neighbourhood of the
    vertex's pixel is in ``visible_pixels`` (the object is visible there, so nothing
    else covers it). When foreground geometry is supplied, rays must also
    miss it on their way to the vertex. Ray casting avoids depth-map sampling
    at grazing angles and within a pixel of the foreground silhouette.
    """
    o = invert_pose(T_cam_obj)[:3, 3]
    unoccluded = ~(_ray_hit(scene, o, V) < 1.0 - rel_tol)
    P = transform(T_cam_obj, V)
    if occluder is not None:
        card_scene, T_cam_card = occluder
        T_card_cam = invert_pose(T_cam_card)
        unoccluded &= ~(_ray_hit(card_scene, T_card_cam[:3, 3], transform(T_card_cam, P)) < 1.0)

    H, W = visible_pixels.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = project(K, P)
    in_frame = ((P[:, 2] > 0) & np.isfinite(uv).all(axis=1)
                & (uv[:, 0] >= -0.5) & (uv[:, 0] < W - 0.5)
                & (uv[:, 1] >= -0.5) & (uv[:, 1] < H - 0.5))
    near_mask = cv2.dilate(visible_pixels.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    on_mask = np.zeros(len(V), bool)
    px = np.rint(uv[in_frame]).astype(int)
    on_mask[in_frame] = near_mask[np.clip(px[:, 1], 0, H - 1), np.clip(px[:, 0], 0, W - 1)]
    return uv, in_frame, in_frame & unoccluded & on_mask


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
    frame_vertices: Sequence[np.ndarray] | None = None,
    occluder: tuple[Mesh, Sequence[np.ndarray]] | None = None,
) -> LandmarkSet:
    """Landmarks at mesh vertices, chosen by farthest-point sampling (object
    frame) among well-observed frame-0 vertices: visible, projecting at least ``EDGE_MARGIN_PX`` inside the frame-0 mask (finite
    ``depth_frames[0]``), and with |cos| between the vertex normal and the
    viewing ray > ``MIN_FACING``. Without these, farthest-point sampling picks
    silhouette vertices whose visibility flickers.

    Per frame, the state is ``out_of_frame`` if the projection leaves the image
    (or is behind the camera), ``visible`` if it passes ``_vertex_visibility``
    against the mesh and ``depth_frames[t]`` (NaN where the object is not
    visible), else ``occluded``. Every frame gets an entry, with the projected
    position. ``frame_vertices``, if supplied, preserves the initial topology and
    vertex ids and supplies the deformed positions for projection and ray casting.
    Boolean mask sequences are also accepted in ``depth_frames``. The optional
    ``occluder`` specifies a rigid foreground mesh and its camera-frame poses.
    """
    faces = o3d.core.Tensor(mesh.faces.astype(np.uint32))

    def raycast_scene(vertices, triangles):
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), triangles)
        return scene

    def visible_pixels(t):
        depth = np.asarray(depth_frames[t])
        return depth if depth.dtype == np.bool_ else np.isfinite(depth)

    if occluder is not None:
        card, card_poses = occluder
        card_scene = raycast_scene(card.vertices, o3d.core.Tensor(card.faces.astype(np.uint32)))

    def foreground(t):
        return None if occluder is None else (card_scene, card_poses[t])

    V = mesh.vertices if frame_vertices is None else frame_vertices[0]
    scene = raycast_scene(V, faces)
    mask0 = visible_pixels(0)
    P0 = transform(poses[0], V)
    uv0, _, vis0 = _vertex_visibility(scene, K, poses[0], V, mask0, occluder=foreground(0))
    k = 2 * EDGE_MARGIN_PX + 1
    inner = cv2.erode(mask0.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    H, W = mask0.shape
    px = np.rint(np.nan_to_num(uv0, nan=-1.0)).astype(int)
    inb = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    inside = np.zeros(len(V), bool)
    inside[inb] = inner[px[inb, 1], px[inb, 0]]
    rest_mesh = mesh if frame_vertices is None else mesh.with_vertices(V)
    n_cam = vertex_normals(rest_mesh) @ poses[0][:3, :3].T
    facing = np.abs(np.sum(n_cam * P0, axis=1)) / np.linalg.norm(P0, axis=1)
    cand = np.nonzero(vis0 & inside & (facing > MIN_FACING))[0]
    if cand.size == 0:
        raise ValueError("landmarks_from_mesh: no mesh vertex is visible at frame 0")
    pick = cand[_farthest_points(V[cand], n, np.random.default_rng(seed))]

    tracks: list[dict[int, tuple[float, float, str]]] = [{} for _ in pick]
    for t, T in enumerate(poses):
        if frame_vertices is not None and t > 0:
            V = frame_vertices[t]
            scene = raycast_scene(V, faces)
        uv, in_frame, vis = _vertex_visibility(
            scene, K, T, V[pick], visible_pixels(t), occluder=foreground(t))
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
        notes=(f"mesh vertices {pick.tolist()}; candidates >= {EDGE_MARGIN_PX} px inside the "
               f"frame-0 mask with facing > {MIN_FACING}; visibility by ray cast to the "
               f"vertex ({REL_TOL:.0%} tolerance) and the gt mask"
               + ("; foreground ray test" if occluder is not None else "")),
    )
