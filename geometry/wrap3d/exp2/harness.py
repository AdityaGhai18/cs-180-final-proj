"""Experiment 2: does better geometry produce better wrapping? (plan §Experiment 2, spec §8.2)

Tracking is held out. Every geometry option is built once from frame 0, in the frame-0
camera frame ``C_0`` (the object frame of every option, ``O = C_0``), and rendered at the
true relative pose ``ΔT_k = T_k · T_0⁻¹`` of each evaluation frame ``k``.

- **Scale alignment** (``scale_aligned=True``): ``s = median(Z_true / Z_geometry)`` over
  the initial mask (``metrics.depth_scale``) on frame 0, where ``Z_geometry`` is the
  geometry's own frame-0 render. The vertices are multiplied by ``s``, which scales the
  geometry about the camera centre, so frame 0's image is unchanged. ``s`` is logged; the
  raw-scale secondary row uses ``s = 1``.
- **Projection mapping**: ``uv = placement.uv_from_points(K, P_C0)``, valid only where the
  surface point passes the frame-0 visibility rule: a depth test with 1% relative
  tolerance against the geometry's own frame-0 render, restricted to the initial mask.
  The ground truth is the clip's dense ``uv_ref``, stored as float32; method uv is
  compared at that precision.
- **Triplanar mapping**: ``q = (P_C0 - o) / λ`` with face normals. The origin ``o`` is
  the centroid of the geometry's own frame-0 cloud (render hits in the initial mask) and
  ``λ = L / repeats`` with ``L`` that cloud's bounding-box diagonal; both are fixed once
  from frame 0. (An origin at the camera centre would turn a small error in ``λ`` into a
  pattern shift of ``distance / λ`` times that error.) Scaling about the camera centre
  scales ``o`` and ``λ`` alike, so it leaves ``q`` unchanged. The truth is the true mesh,
  rendered as the dense ground truth is, with ``o`` and ``λ`` from the true frame-0 cloud.
- **Scores** on frame ``k``'s true visible pixels that have a true coordinate (the
  others are excluded and counted): coordinate error in tiles (``|uv - uv_true|``; for
  triplanar ``|q - q_true|``), distortion (projection only; triplanar has no single 2D
  map), coverage restricted to pixels with a true coordinate, and the replacement-image
  L1 / MSE / PSNR against ``shade(lookup(tex, true coordinates))`` (``triplanar`` for that
  mapping), with the same ``shade`` call on the same original frame. The replacement
  error is reported twice: ``*_covered`` over pixels both the method and the truth
  cover, and ``*_full`` (the headline) over every pixel with a true coordinate, where a
  pixel the method leaves invalid shows the original frame, as the composite would.

Controls: ``dav2_rel_oracle_mesh`` (DA-V2 relative inverse depth converted to Z by an
oracle affine-inverse fit to the true depth, ``controls_used = ["gt_depth"]``) and
``gt_mesh`` (the true mesh at the true frame-0 pose, ``controls_used = ["gt_mesh"]``).
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..camera import Intrinsics, invert_pose, make_pose, rotation_angle_deg, transform
from ..depth import (DepthResult, cached_depth, match_depth_to_K, rescale_depth_to_focal,
                     resolve_depth_model)
from ..groundtruth.mesh_projection import REL_TOL, depth_test
from ..mesh import Mesh, fit_cylinder, fit_ellipsoid, fit_plane, mesh_from_depth
from ..metrics import coverage_frame, depth_scale, distortion_frame, distortion_summary
from ..render import Open3DRaycastRenderer, RenderOutput
from ..runner.runlog import git_info, make_run_dir, package_versions, write_json
from ..synthetic.materials import load_replacement
from ..synthetic.trajectories import rot_y
from ..texture import Placement, lookup, numbered_grid, shade, triplanar

log = logging.getLogger("wrap3d.exp2")

EXPERIMENT = "exp2"
GEOMETRY_OPTIONS = ["plane_fit", "cylinder_fit", "ellipsoid_fit", "depthpro_mesh",
                    "dav2_metric_mesh", "dav2_rel_oracle_mesh", "gt_mesh"]
CONTROLS: dict[str, list[str]] = {"dav2_rel_oracle_mesh": ["gt_depth"], "gt_mesh": ["gt_mesh"]}
MAPPINGS = ["projection", "triplanar"]
SCALE_MODES = ("aligned", "raw")
ROTATION_TARGETS_DEG = (5.0, 15.0, 30.0, 45.0)
ROTATION_SLACK_DEG = 2.5          # a target is used if the clip turns to within this of it
TRANSLATION_MIN_FRAC = 0.05       # translation frames need a shift > 5% of the diameter
NOVEL_ANGLES = (-30, -15, 15, 30)
FIT_MAX_POINTS = 20000
SEED = 0
REPLACEMENT = "orange_peel"
PSNR_CAP_DB = 100.0               # identical images: MSE floored at 1e-10
PANEL_SCALE = 0.5

DepthFn = Callable[[object, str, int], DepthResult]
_RENDERER = Open3DRaycastRenderer()
_TRUE_MESHES: dict[str, Mesh] = {}


def _local_frame(mesh: Mesh) -> tuple[Mesh, np.ndarray]:
    """``(local mesh, T_C0_local)`` with ``mesh.vertices == transform(T_C0_local, local)``.

    The ray caster stores vertices and rays in float32, so a mesh far from its own origin
    (every geometry here lives in ``C_0``, ~0.6 m or more from the camera) loses
    precision. By default the local frame is the mesh re-centred on its bounding-box
    centre; ``gt_mesh`` registers the true object frame, so it is cast exactly as the
    dense ground truth was. The frame is stored on the mesh object itself.
    """
    local = getattr(mesh, "_exp2_local", None)
    if local is None:
        c = (mesh.vertices.min(axis=0) + mesh.vertices.max(axis=0)) / 2
        local = (Mesh(mesh.vertices - c, mesh.faces), make_pose(np.eye(3), c))
        mesh._exp2_local = local
    return local


def _with_local_frame(local: Mesh, T_C0_local: np.ndarray) -> Mesh:
    """A ``C_0`` mesh whose renders use ``local`` at ``T_C0_local``."""
    mesh = Mesh(transform(T_C0_local, local.vertices), local.faces)
    mesh._exp2_local = (local, np.asarray(T_C0_local, float))
    return mesh


def _scaled(mesh: Mesh, s: float) -> Mesh:
    """``mesh`` scaled by ``s`` about the ``C_0`` camera centre (the local frame follows)."""
    local, T = _local_frame(mesh)
    return _with_local_frame(Mesh(local.vertices * s, local.faces),
                             make_pose(T[:3, :3], s * T[:3, 3]))


def _render(renderer, mesh: Mesh, T_cam_C0: np.ndarray, K: Intrinsics) -> RenderOutput:
    """Render a ``C_0`` mesh through its local frame; ``obj_xyz``/``normal_obj`` in ``C_0``."""
    local, T = _local_frame(mesh)
    r = renderer.render(local, T_cam_C0 @ T, K)
    r.obj_xyz = transform(T, r.obj_xyz)
    r.normal_obj = r.normal_obj @ T[:3, :3].T
    return r


def _default_depth(clip, model_name: str, t: int) -> DepthResult:
    return cached_depth(clip, model_name, t)


# --- ground truth access -------------------------------------------------------------

def _dense(clip):
    if clip.dense_gt is None:
        raise ValueError(f"{clip.id}: no dense ground truth (novel-view panels only)")
    return clip.dense_gt


def true_pose(clip, t: int) -> np.ndarray:
    """True ``T_cam_obj`` of frame ``t`` without loading the dense maps."""
    dense = _dense(clip)
    poses = getattr(dense, "poses", None)
    if poses is not None:
        return np.asarray(poses[t], float)
    with np.load(dense.root / "gt" / f"{t:06d}.npz") as z:
        return np.asarray(z["T_cam_obj"], float)


def true_object_mesh(clip) -> Mesh:
    """The clip's true mesh in its object frame (synthetic primitive or dataset model)."""
    if clip.id not in _TRUE_MESHES:
        if clip.meta.get("dataset") == "synthetic":
            from ..synthetic.generate import object_mesh
            mesh = object_mesh(clip.meta["config"]["shape"])
        else:
            mesh = getattr(clip.dense_gt, "mesh", None)
            if mesh is None:
                raise ValueError(f"{clip.id}: no true mesh available")
        _TRUE_MESHES[clip.id] = mesh
    return _TRUE_MESHES[clip.id]


def _mask(clip, t: int, mask_source: str) -> np.ndarray:
    return np.asarray(clip.masks[mask_source][t], bool)


def _placement(clip, mask_source: str) -> Placement:
    if clip.dense_gt is not None:
        return clip.dense_gt.placement
    return Placement.from_mask(_mask(clip, 0, mask_source))


# --- geometry options ------------------------------------------------------------------

def _depthpro_Z(clip, K: Intrinsics, depth_fn: DepthFn) -> tuple[np.ndarray, dict]:
    r = depth_fn(clip, "depthpro", 0)
    if r.focal_px is None:
        raise ValueError(f"{clip.id}: Depth Pro result has no focal length to rescale from")
    Z = rescale_depth_to_focal(r.depth, r.focal_px, K.fx)
    return Z, {**r.meta(), "rescaled_to_K": f"×f_run/f_model = {K.fx:g}/{r.focal_px:g}",
               "f_model": r.focal_px, "f_run": K.fx}


def oracle_affine_inverse(d: np.ndarray, Z_true: np.ndarray, mask: np.ndarray):
    """``Z = 1 / (a·d + b)`` with (a, b) the least-squares fit of ``1/Z_true`` on ``mask``.

    The named conversion for relative inverse depth (spec §6.2). It reads the true depth,
    so a geometry built with it is a control.
    """
    d = np.asarray(d, float)
    Zt = np.asarray(Z_true, float)
    with np.errstate(invalid="ignore"):
        ok = np.asarray(mask, bool) & np.isfinite(d) & np.isfinite(Zt) & (Zt > 0)
    if ok.sum() < 3:
        raise ValueError("oracle affine-inverse fit: fewer than 3 pixels with true depth")
    A = np.stack([d[ok], np.ones(int(ok.sum()))], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, 1.0 / Zt[ok], rcond=None)
    inv = a * d + b
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.where(inv > 0, 1.0 / inv, np.nan)
    rel = np.abs(Z[ok] - Zt[ok]) / Zt[ok]
    return Z.astype(np.float32), {
        "conversion": "oracle_affine_inverse: Z = 1 / (a*d + b), (a, b) least squares of "
                      "1/Z_true on the frame-0 mask",
        "a": float(a), "b": float(b), "n_px": int(ok.sum()),
        "rel_err_median": float(np.nanmedian(rel)) if rel.size else float("nan")}


def _fit_mesh(option: str, points: np.ndarray) -> tuple[Mesh, dict]:
    P = np.asarray(points, float)
    if len(P) > FIT_MAX_POINTS:
        P = P[np.random.default_rng(SEED).choice(len(P), FIT_MAX_POINTS, replace=False)]
    info = {"cloud": "Depth Pro mesh vertices", "n_points": len(P)}
    if option == "plane_fit":
        fit = fit_plane(P, seed=SEED)
        info.update(normal=fit.normal, d=fit.d, inlier_frac=float(fit.inliers.mean()))
    elif option == "cylinder_fit":
        fit = fit_cylinder(P, seed=SEED)
        info.update(point=fit.point, axis=fit.axis, radius=fit.radius,
                    inlier_frac=float(fit.inliers.mean()))
    elif option == "ellipsoid_fit":
        fit = fit_ellipsoid(P)
        info.update(center=fit.center, axes=fit.axes, R=fit.R)
    else:
        raise ValueError(f"not a fit option: {option!r}")
    # clip to the whole observed cloud, so the surface spans the object, not one band
    info["clip"] = "extent of all fitted points"
    return fit.to_mesh(P), info


def build_geometry(option: str, clip, K: Intrinsics, *, mask_source: str = "gt",
                   depth_fn: DepthFn | None = None) -> tuple[Mesh, dict]:
    """Geometry ``option`` built from frame 0, in ``C_0`` coordinates, and its log info.

    Raises ValueError when the option cannot be built (a fit fails, no true data, or the
    geometry is empty).
    """
    if option not in GEOMETRY_OPTIONS:
        raise ValueError(f"unknown geometry option {option!r}; expected one of {GEOMETRY_OPTIONS}")
    depth_fn = depth_fn or _default_depth
    mask0 = _mask(clip, 0, mask_source)
    info: dict = {"option": option, "controls_used": list(CONTROLS.get(option, [])),
                  "mask_source": mask_source, "K_source": K.source}
    if option == "gt_mesh":
        mesh = _with_local_frame(true_object_mesh(clip), true_pose(clip, 0))
        info["source"] = "true mesh at the true frame-0 pose (control)"
    elif option in ("depthpro_mesh", "plane_fit", "cylinder_fit", "ellipsoid_fit"):
        Z, info["depth"] = _depthpro_Z(clip, K, depth_fn)
        mesh = mesh_from_depth(Z, mask0, K)
        if option != "depthpro_mesh":
            if len(mesh.vertices) == 0:
                raise ValueError(f"{clip.id}: empty Depth Pro cloud, nothing to fit")
            mesh, info["fit"] = _fit_mesh(option, mesh.vertices)
    elif option == "dav2_metric_mesh":
        r = match_depth_to_K(depth_fn(clip, resolve_depth_model(clip, "dav2_metric"), 0), K)
        info["depth"] = r.meta()
        mesh = mesh_from_depth(r.depth, mask0, K)
    else:  # dav2_rel_oracle_mesh
        r = depth_fn(clip, "dav2_rel_small", 0)
        if r.kind != "relative_inverse":
            raise ValueError(f"dav2_rel_small returned {r.kind!r}, expected relative_inverse")
        Z, conv = oracle_affine_inverse(r.depth, _dense(clip).frame(0).depth, mask0)
        info["depth"] = r.meta()
        info.update(conv)
        mesh = mesh_from_depth(Z, mask0, K)
    if len(mesh.faces) == 0:
        raise ValueError(f"{clip.id}: {option} produced an empty mesh")
    info.update(n_vertices=len(mesh.vertices), n_faces=len(mesh.faces))
    return mesh, info


# --- evaluation ------------------------------------------------------------------------

def _triplanar_frame(points: np.ndarray, repeats: int) -> tuple[np.ndarray, float]:
    """Triplanar origin (centroid of ``points``) and ``λ = L / repeats``, ``L`` = bbox diagonal."""
    P = np.asarray(points, float).reshape(-1, 3)
    if len(P) == 0:
        return np.full(3, np.nan), float("nan")
    return P.mean(axis=0), float(np.linalg.norm(np.ptp(P, axis=0))) / repeats


def _frame0_visible_uv(K: Intrinsics, placement: Placement, P: np.ndarray, valid: np.ndarray,
                       r0: RenderOutput, mask0: np.ndarray):
    """Projection-mapping uv (float32) and the validity after the frame-0 visibility rule."""
    depth0 = np.where(r0.hit & mask0, r0.depth, np.nan)
    _, _, ok = depth_test(K, P[valid], depth0, rel_tol=REL_TOL)
    out_valid = np.zeros_like(valid)
    out_valid[valid] = ok
    uv = np.full(valid.shape + (2,), np.nan)
    uv[out_valid] = placement.uv_from_points(K, P[out_valid])
    return uv.astype(np.float32), out_valid


def _layer(tex: np.ndarray, mapping: str, coord: np.ndarray, normals: np.ndarray | None,
           valid: np.ndarray) -> np.ndarray:
    if mapping == "projection":
        return lookup(tex, np.where(valid[..., None], coord, np.nan))
    n = np.where(valid[..., None], np.nan_to_num(normals), 0.0)
    return triplanar(tex, np.where(valid[..., None], coord, np.nan), n)


def _true_triplanar(clip, k: int, renderer) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """True ``q`` (tiles), normals (``C_0``), defined-mask and ``λ`` for frame ``k``."""
    dense = _dense(clip)
    obj = true_object_mesh(clip)
    T0, Tk = true_pose(clip, 0), true_pose(clip, k)
    gt0, gtk = dense.frame(0), dense.frame(k)
    o, lam = _triplanar_frame(transform(T0, gt0.obj_xyz[gt0.visible]), dense.placement.repeats)
    rt = renderer.render(obj, Tk, clip.K)  # exactly as the dense ground truth was rendered
    defined = gtk.visible & rt.hit & np.isfinite(rt.normal_obj).all(-1)
    q = np.where(defined[..., None], (transform(T0, rt.obj_xyz) - o) / lam, np.nan)
    n = np.where(defined[..., None], rt.normal_obj @ T0[:3, :3].T, np.nan)
    return q, n, defined, lam


def _image_error(img: np.ndarray, ref: np.ndarray, region: np.ndarray):
    """Mean L1, MSE and PSNR (dB, MSE floored at 1e-10) of ``img`` vs ``ref`` on ``region``."""
    if not region.any():
        return float("nan"), float("nan"), float("nan")
    diff = img[region].astype(float) - ref[region].astype(float)
    mse = float((diff ** 2).mean())
    return float(np.abs(diff).mean()), mse, 10 * math.log10(1.0 / max(mse, 1e-10))


def evaluate_view(mesh: Mesh, clip, K: Intrinsics, k: int, mapping: str, scale_aligned: bool,
                  *, mask_source: str = "gt", texture: np.ndarray | None = None,
                  renderer=None) -> dict:
    """Score ``mesh`` (``C_0`` coordinates) under ``mapping`` at frame ``k``'s true pose.

    Returns scalar metrics plus ``maps`` (numpy arrays: ``valid``, ``coord``, ``normals``,
    ``true``, ``true_normals``, ``true_defined``, ``uv_err`` and ``distortion_raw``).
    """
    if mapping not in MAPPINGS:
        raise ValueError(f"unknown mapping {mapping!r}; expected one of {MAPPINGS}")
    renderer = renderer or _RENDERER
    tex = load_replacement(REPLACEMENT) if texture is None else texture
    dense = _dense(clip)
    placement = dense.placement
    mask0 = _mask(clip, 0, mask_source)
    gt0, gtk = dense.frame(0), dense.frame(k)
    T0, Tk = gt0.T_cam_obj, gtk.T_cam_obj

    t0 = time.perf_counter()
    r0 = _render(renderer, mesh, np.eye(4), K)
    s = 1.0
    if scale_aligned:
        s = depth_scale(gt0.depth, r0.depth, mask0)
        if not math.isfinite(s):
            raise ValueError(f"{clip.id}: geometry does not overlap the true frame-0 depth; "
                             "no scale alignment")
        if s != 1.0:
            mesh = _scaled(mesh, s)
            r0 = _render(renderer, mesh, np.eye(4), K)
    dT = Tk @ invert_pose(T0)
    rk = _render(renderer, mesh, dT, K)
    render_ms = (time.perf_counter() - t0) * 1e3

    vis_k = gtk.visible
    valid = rk.hit & vis_k
    P = rk.obj_xyz
    normals = true_normals = None
    lam = float("nan")
    if mapping == "projection":
        coord, valid = _frame0_visible_uv(K, placement, P, valid, r0, mask0)
        true = gtk.uv_ref
        true_def = vis_k & np.isfinite(true).all(-1)
    else:
        o, lam = _triplanar_frame(r0.obj_xyz[r0.hit & mask0], placement.repeats)
        valid = valid & np.isfinite(rk.normal_obj).all(-1)
        coord = np.where(valid[..., None], (P - o) / lam, np.nan)
        normals = rk.normal_obj
        true, true_normals, true_def, _ = _true_triplanar(clip, k, renderer)

    scored = valid & true_def
    err = np.linalg.norm(coord[scored].astype(float) - true[scored].astype(float), axis=-1)
    _, cov_gt = coverage_frame(valid, vis_k, true_def)
    cov, _ = coverage_frame(valid, vis_k)
    dist_raw = dist = None
    if mapping == "projection":
        dist_raw = distortion_frame(coord, true, scored)
        dist = distortion_summary([dist_raw])

    frame = clip.frame(k)
    shade_mask = _mask(clip, k, mask_source)
    img_m = shade(_layer(tex, mapping, coord, normals, valid), frame, shade_mask)
    img_t = shade(_layer(tex, mapping, true, true_normals, true_def), frame, shade_mask)
    n = int(scored.sum())
    l1, mse, psnr = _image_error(img_m, img_t, scored)
    # what the composite shows: the method's replacement where valid, else the frame
    shown = np.where(valid[..., None], img_m, frame.astype(np.float32) / 255.0)
    n_full = int(true_def.sum())
    l1_full, mse_full, psnr_full = _image_error(shown, img_t, true_def)

    return {
        "frame": int(k), "mapping": mapping, "scale_aligned": bool(scale_aligned), "scale": s,
        "rot_deg": rotation_angle_deg(dT[:3, :3]),
        "obj_shift_m": float(np.linalg.norm(Tk[:3, 3] - T0[:3, 3])),
        "n_scored": n,
        "uv_err_median": float(np.median(err)) if n else float("nan"),
        "uv_err_p95": float(np.percentile(err, 95)) if n else float("nan"),
        "distortion": dist,
        "coverage": cov, "coverage_gt": cov_gt,
        "excluded_px": int((vis_k & ~true_def).sum()),
        "replacement_l1_covered": l1, "replacement_mse_covered": mse,
        "replacement_psnr_covered": psnr,
        "n_full": n_full, "replacement_l1_full": l1_full, "replacement_mse_full": mse_full,
        "replacement_psnr_full": psnr_full,
        "tile_m": lam if mapping == "triplanar" else None,
        "render_ms": render_ms,
        "maps": {"valid": valid, "coord": coord, "normals": normals, "true": true,
                 "true_normals": true_normals, "true_defined": true_def, "uv_err": err,
                 "distortion_raw": dist_raw},
    }


# --- evaluation frames -----------------------------------------------------------------

def select_eval_frames(clip) -> list[int]:
    """Frames at true rotations closest to 5°, 15°, 30° and 45° (each target the clip
    reaches to within 2.5°), plus two translation frames (object-origin shift closest to
    half and all of its maximum) when the shift exceeds 5% of the object diameter."""
    dense = _dense(clip)
    n = dense.n_frames
    T0 = true_pose(clip, 0)
    poses = [true_pose(clip, t) for t in range(n)]
    rot = np.array([rotation_angle_deg(T[:3, :3] @ T0[:3, :3].T) for T in poses])
    shift = np.array([np.linalg.norm(T[:3, 3] - T0[:3, 3]) for T in poses])
    rot[0] = shift[0] = np.nan  # never pick frame 0
    picks: set[int] = set()
    max_rot = np.nanmax(rot) if n > 1 else 0.0
    for target in ROTATION_TARGETS_DEG:
        if max_rot >= target - ROTATION_SLACK_DEG:
            picks.add(int(np.nanargmin(np.abs(rot - target))))
    max_shift = np.nanmax(shift) if n > 1 else 0.0
    if max_shift > TRANSLATION_MIN_FRAC * dense.diameter:
        for frac in (0.5, 1.0):
            picks.add(int(np.nanargmin(np.abs(shift - frac * max_shift))))
    return sorted(picks)


# --- panels ----------------------------------------------------------------------------

def _cell(img: np.ndarray, text: str) -> np.ndarray:
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    h, w = img.shape[:2]
    out = cv2.resize(img, (max(1, int(w * PANEL_SCALE)), max(1, int(h * PANEL_SCALE))),
                     interpolation=cv2.INTER_AREA)
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                cv2.LINE_AA)
    return out


def _sheet(rows: list[list[np.ndarray]]) -> np.ndarray:
    h, w = rows[0][0].shape[:2]
    width = max(len(r) for r in rows)
    pad = np.zeros((h, w, 3), np.uint8)
    return np.vstack([np.hstack(r + [pad] * (width - len(r))) for r in rows])


def _write_jpg(path: Path, rgb: np.ndarray) -> None:
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                       [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"failed to write {path}")


def _grid_composite(frame: np.ndarray, layer: np.ndarray, valid: np.ndarray,
                    shade_mask: np.ndarray) -> np.ndarray:
    shaded = shade(layer, frame, shade_mask)
    out = frame.copy()
    out[valid] = (shaded[valid] * 255).astype(np.uint8)
    return out


# --- runs ------------------------------------------------------------------------------

def run_intrinsics(clip):
    """Dataset ``K`` when the clip has one, else the Depth Pro estimate (logged)."""
    from ..intrinsics import resolve_intrinsics

    mode = "dataset" if clip.K is not None else "estimated"
    return resolve_intrinsics(clip, mode), mode


def _pooled(results: list[dict], which: str, count: str) -> dict:
    """Pixel-weighted pooled replacement L1 / MSE / PSNR over frames."""
    tot = sum(r[count] for r in results)
    if not tot:
        return {f"{m}_{which}": float("nan") for m in ("l1", "mse", "psnr")}
    l1 = sum(r[f"replacement_l1_{which}"] * r[count] for r in results if r[count]) / tot
    mse = sum(r[f"replacement_mse_{which}"] * r[count] for r in results if r[count]) / tot
    return {f"l1_{which}": float(l1), f"mse_{which}": float(mse),
            f"psnr_{which}": 10 * math.log10(1.0 / max(mse, 1e-10))}


def _summarize(results: list[dict]) -> dict:
    n = np.array([r["n_scored"] for r in results], float)
    errs = [r["maps"]["uv_err"] for r in results if r["maps"]["uv_err"].size]
    err = np.concatenate(errs) if errs else np.zeros(0)
    tot = n.sum()
    dist_raw = [r["maps"]["distortion_raw"] for r in results if r["maps"]["distortion_raw"]]
    cov_gt = [r["coverage_gt"] for r in results if r["coverage_gt"] is not None]
    return {
        "uv_err": {"median": float(np.median(err)) if err.size else float("nan"),
                   "p95": float(np.percentile(err, 95)) if err.size else float("nan")},
        "distortion": distortion_summary(dist_raw) if dist_raw else None,
        "coverage": {"mean": float(np.mean([r["coverage"] for r in results]))},
        "coverage_gt": {"mean": float(np.mean(cov_gt)) if cov_gt else float("nan")},
        "replacement": {**_pooled(results, "covered", "n_scored"),
                        **_pooled(results, "full", "n_full")},
        "excluded_px": int(sum(r["excluded_px"] for r in results)),
        "n_scored": int(tot),
        "scale": results[0]["scale"] if results else float("nan"),
        "per_frame": [{k: v for k, v in r.items() if k != "maps"} for r in results],
    }


def _base_log(clip, K, K_mode, mask_source) -> dict:
    return {"experiment": EXPERIMENT, "clip_id": clip.id, "dataset": clip.meta.get("dataset"),
            **git_info(), "versions": package_versions(), "K": K, "K_source": K.source,
            "intrinsics_mode": K_mode, "mask_source": mask_source, "seed": SEED,
            "render_device": "cpu (Open3D ray casting)"}


def run_exp2(clip, eval_frames: list[int], out_root, *, options=GEOMETRY_OPTIONS,
             mappings=MAPPINGS, scale_modes=SCALE_MODES, mask_source: str = "gt",
             depth_fn: DepthFn | None = None, panels: bool = True) -> list[Path]:
    """Every (option, mapping, scale mode) run for ``clip`` at ``eval_frames``.

    Writes ``<out_root>/exp2/<clip>/<option>__<mapping>__<aligned|raw>/<run_id>/`` with
    ``run.json`` and ``metrics.json`` (and ``panel.jpg``), plus per-clip numbered-grid
    contact sheets ``contact_<mapping>_<mode>.jpg``. A clip without dense ground truth
    (DAVIS) gets novel-view panels only. Returns the run directories.
    """
    K, K_mode = run_intrinsics(clip)
    clip_dir = Path(out_root) / EXPERIMENT / clip.id.replace("/", "__")
    if clip.dense_gt is None:
        novel_view_panels(clip, options, out_dir=clip_dir, K=K, K_mode=K_mode,
                          mask_source=mask_source, depth_fn=depth_fn)
        return []

    geoms: dict[str, tuple[Mesh | None, dict]] = {}
    for option in options:
        try:
            geoms[option] = build_geometry(option, clip, K, mask_source=mask_source,
                                           depth_fn=depth_fn)
        except ValueError as e:
            log.warning("%s: %s failed: %s", clip.id, option, e)
            geoms[option] = (None, {"option": option, "error": f"{type(e).__name__}: {e}",
                                    "controls_used": list(CONTROLS.get(option, []))})

    tex = load_replacement(REPLACEMENT)
    grid = numbered_grid()
    frames = {k: clip.frame(k) for k in eval_frames}
    shade_masks = {k: _mask(clip, k, mask_source) for k in eval_frames}
    run_dirs = []
    for mapping in mappings:
        for mode in scale_modes:
            sheet_rows: list[list[np.ndarray]] = []
            truth_row = None
            for option in options:
                mesh, info = geoms[option]
                name = f"{option}__{mapping}__{mode}"
                run_dir = make_run_dir(out_root, EXPERIMENT, clip.id, name)
                run_dirs.append(run_dir)
                controls = info["controls_used"]
                run = {"run_id": run_dir.name, "status": "running",
                       **_base_log(clip, K, K_mode, mask_source),
                       "method": name, "option": option, "mapping": mapping, "scale_mode": mode,
                       "config": {"label": mask_source, "texture": REPLACEMENT},
                       "landmark_source": "dense_gt", "landmark_strength": "exact",
                       "controls_used": controls, "control": bool(controls),
                       "device": (info.get("depth") or {}).get("device"),
                       "scale_alignment": {
                           "applied": mode == "aligned",
                           "source": "median true/geometry depth ratio on the initial mask, "
                                     "frame 0 (harness, plan §Experiment 2)"},
                       "eval_frames": list(eval_frames), "geometry": info}
                write_json(run_dir / "run.json", run)
                if mesh is None:
                    run["status"] = "failed"
                    run["error"] = info["error"]
                    write_json(run_dir / "run.json", run)
                    continue
                try:
                    results = [evaluate_view(mesh, clip, K, k, mapping, mode == "aligned",
                                             mask_source=mask_source, texture=tex)
                               for k in eval_frames]
                except ValueError as e:
                    run.update(status="failed", error=f"{type(e).__name__}: {e}")
                    write_json(run_dir / "run.json", run)
                    continue
                metrics = _summarize(results)
                write_json(run_dir / "metrics.json", metrics)
                run["scale_alignment"]["s"] = metrics["scale"]
                run["status"] = "complete"
                write_json(run_dir / "run.json", run)
                if panels:
                    cells = []
                    for r in results:
                        k, m = r["frame"], r["maps"]
                        layer = _layer(grid, mapping, m["coord"], m["normals"], m["valid"])
                        cells.append(_cell(_grid_composite(frames[k], layer, m["valid"],
                                                           shade_masks[k]),
                                           f"{option} k={k} {r['rot_deg']:.0f}deg"))
                    _write_jpg(run_dir / "panel.jpg", _sheet([cells]))
                    sheet_rows.append(cells)
                    if truth_row is None:
                        truth_row = []
                        for r in results:
                            k, m = r["frame"], r["maps"]
                            layer = _layer(grid, mapping, m["true"], m["true_normals"],
                                           m["true_defined"])
                            truth_row.append(_cell(_grid_composite(
                                frames[k], layer, m["true_defined"], shade_masks[k]),
                                f"truth k={k} {r['rot_deg']:.0f}deg"))
            if panels and sheet_rows:
                _write_jpg(clip_dir / f"contact_{mapping}_{mode}.jpg",
                           _sheet([truth_row] + sheet_rows))
    return run_dirs


def novel_view_panels(clip, options, angles=NOVEL_ANGLES, out_dir=None, *, K=None,
                      K_mode: str | None = None, mask_source: str = "gt",
                      depth_fn: DepthFn | None = None, renderer=None) -> Path:
    """Numbered-grid panels of each geometry rotated about its centroid's vertical camera
    axis (the camera y axis through the centroid of its frame-0 cloud), for clips without
    true pose (DAVIS). One contact sheet per mapping (rows: options; columns: frame 0, then
    ``angles``) and ``novel_views.json`` with the geometry logs. Options that need ground
    truth are skipped and logged. Returns ``out_dir``.
    """
    if out_dir is None:
        raise ValueError("novel_view_panels needs out_dir")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if K is None:
        K, K_mode = run_intrinsics(clip)
    renderer = renderer or _RENDERER
    mask0 = _mask(clip, 0, mask_source)
    placement = _placement(clip, mask_source)
    frame0 = clip.frame(0)
    grid = numbered_grid()
    background = np.full(frame0.shape, 128, np.uint8)
    rows: dict[str, list[list[np.ndarray]]] = {m: [] for m in MAPPINGS}
    logs = {}
    for option in options:
        try:
            mesh, info = build_geometry(option, clip, K, mask_source=mask_source,
                                        depth_fn=depth_fn)
        except ValueError as e:
            logs[option] = {"skipped": f"{type(e).__name__}: {e}",
                            "controls_used": list(CONTROLS.get(option, []))}
            continue
        r0 = _render(renderer, mesh, np.eye(4), K)
        cloud = r0.obj_xyz[r0.hit & mask0]
        o, lam = _triplanar_frame(cloud, placement.repeats)
        centroid = o if len(cloud) else mesh.vertices.mean(axis=0)
        info.update(centroid=centroid, tile_m=lam)
        logs[option] = info
        for mapping in MAPPINGS:
            cells = [_cell(frame0, f"{option} frame 0")]
            for a in angles:
                R = rot_y(a)
                r = _render(renderer, mesh, make_pose(R, centroid - R @ centroid), K)
                valid = r.hit & np.isfinite(r.normal_cam).all(-1)
                if mapping == "projection":
                    coord, valid = _frame0_visible_uv(K, placement, r.obj_xyz, valid, r0, mask0)
                    layer = lookup(grid, np.where(valid[..., None], coord, np.nan))
                else:
                    coord = np.where(valid[..., None], (r.obj_xyz - centroid) / lam, np.nan)
                    layer = triplanar(grid, coord, np.where(valid[..., None],
                                                            np.nan_to_num(r.normal_obj), 0.0))
                lambert = 0.3 + 0.7 * np.abs(np.nan_to_num(r.normal_cam[..., 2]))
                img = background.copy()
                img[valid] = (np.clip(layer[valid] * lambert[valid, None], 0, 1) * 255
                              ).astype(np.uint8)
                cells.append(_cell(img, f"{option} {a:+d}deg"))
            rows[mapping].append(cells)
    for mapping, mrows in rows.items():
        if mrows:
            _write_jpg(out_dir / f"novel_{mapping}.jpg", _sheet(mrows))
    write_json(out_dir / "novel_views.json",
               {**_base_log(clip, K, K_mode, mask_source), "angles_deg": list(angles),
                "rotation": "about the camera y axis through the geometry's frame-0 centroid",
                "geometries": logs})
    return out_dir
