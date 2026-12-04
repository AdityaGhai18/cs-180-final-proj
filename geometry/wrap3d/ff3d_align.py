"""Camera poses from an Experiment 9 pre-pass cache, in the frame-0 camera's world (ruling Q10).

The feed-forward 3D pre-passes (``scripts/ff3d/``) run in isolated environments and store raw
model outputs. Anything that combines outputs across frames runs here, in the main environment:

- ``load_cam2world(cache)``: each available frame's 4x4 camera-to-world pose in the world of the
  model's frame-0 camera (OpenCV axes, the model's own length unit).
- ``alignment_info(cache)``: how those poses were obtained (per-chunk fitted scale, residual and
  conditioning for VGGT), JSON-serialisable, for the run log.

**CUT3R** (``ff3d/cut3r``) streams the whole clip with one state, so its stored ``cam2world`` is
already in the frame-0 camera's world: it is returned unchanged.

**VGGT** (``ff3d/vggt``) runs in overlapping chunks (``meta.chunking``: size 24, overlap 4). Each
chunk's poses are in that chunk's own world (its first frame's camera) and its own scale. A frame
npz stores every chunk that contains the frame (``VGGT_KEYS``). Chunk ``c`` is chained onto chunk
``c - 1`` by a similarity ``x_prev = s R x_c + t`` fitted on the overlap frames' camera centres
(Umeyama, with scale), and so onto chunk 0, whose world is the frame-0 camera. A frame takes its
pose from the earliest chunk that contains it. Camera centres over four consecutive frames are
often nearly collinear (smooth motion), or move by little more than their noise, or coincide (a
static camera), and then Umeyama's rotation, or everything, is undetermined. Such a pair is
fitted by ``pose_rotation`` instead: the rotation from the overlap frames' own camera rotations
(both chunks predict them), the scale by least squares on the centres given that rotation, or,
when the centres spread over less than ``MIN_BASELINE_REL`` of the depth or Umeyama was rejected,
from the ratio of the frames' median depths (``fit_chunk_similarity``). Each fallback records its
``reason``.

Frames missing from the cache, or in a chunk that cannot be chained (no usable overlap with an
aligned chunk, or no way to determine its scale: reason "scale undetermined", never a guessed 1),
are absent from the result, and so is every later chunk. Nothing is interpolated.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .prepass import PrepassCache
from .registration import umeyama

CUT3R = "ff3d/cut3r"
VGGT = "ff3d/vggt"
# Per-frame npz keys written by scripts/ff3d/prepass_vggt.py (K = chunks containing the frame).
VGGT_KEYS = {
    "chunk_ids": "(K,) int32, ascending: the chunks whose window contains this frame",
    "cam2world_in_chunk": "(K, 4, 4) float32: the frame's camera-to-world in each chunk's world",
    "depth_median_in_chunk": "(K,) float32: median depth over the frame's more confident half "
                             "of pixels, in each chunk's units",
}
# Umeyama on camera centres is used only when the overlap centres span a plane well enough to fix
# the rotation (smallest/largest of the two leading singular values) and the camera moved enough
# relative to the scene depth to fix the scale.
MIN_PLANARITY = 0.25
# Camera centres fix the scale only when they spread over 5% of the median depth or more; below
# that the scale is the overlap frames' median-depth ratio. On real VGGT output (one-clip check,
# Task G2) four overlap centres spread over 0.02-0.5% of the depth, and their scale came out
# 0.5-3.0 where the depth ratio said 0.95-1.08.
MIN_BASELINE_REL = 0.05
# ... and only when its rotation agrees with the one the overlap frames' own rotations imply: on
# real VGGT output (one-clip check, Task G2) a planar-enough four-centre fit still came out 83 deg
# off, because the centres moved by little more than their noise.
MAX_UMEYAMA_ROT_DISAGREE_DEG = 5.0


# --- similarity helpers ----------------------------------------------------------------------

def similarity_matrix(scale: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """4x4 ``[s R | t]``."""
    S = np.eye(4)
    S[:3, :3] = float(scale) * np.asarray(R, float)
    S[:3, 3] = np.asarray(t, float)
    return S


def split_similarity(S: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Inverse of ``similarity_matrix``: ``(s, R, t)``."""
    S = np.asarray(S, float)
    s = float(np.cbrt(np.linalg.det(S[:3, :3])))
    return s, S[:3, :3] / s, S[:3, 3].copy()


def apply_similarity(S: np.ndarray, cam2world: np.ndarray) -> np.ndarray:
    """A camera-to-world pose moved by the world similarity ``S``, kept rigid: the camera centre
    maps through ``S``, its orientation through ``S``'s rotation."""
    s, R, t = split_similarity(S)
    T = np.asarray(cam2world, float)
    out = np.eye(4)
    out[:3, :3] = R @ T[:3, :3]
    out[:3, 3] = s * (R @ T[:3, 3]) + t
    return out


def _project_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
    return U @ D @ Vt


def _angle_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def _planarity(points: np.ndarray) -> float:
    """Second over first singular value of the centred points (0 when collinear or < 3 points)."""
    if len(points) < 3:
        return 0.0
    sv = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return float(sv[1] / sv[0]) if sv[0] > 0 else 0.0


def _rms(points: np.ndarray) -> float:
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))


def fit_chunk_similarity(prev: list[np.ndarray], nxt: list[np.ndarray],
                         prev_depth: list[float] | None = None,
                         next_depth: list[float] | None = None,
                         min_planarity: float = MIN_PLANARITY,
                         min_baseline_rel: float = MIN_BASELINE_REL,
                         max_rot_disagree_deg: float = MAX_UMEYAMA_ROT_DISAGREE_DEG) -> dict:
    """Similarity ``S`` mapping the next chunk's world into the previous chunk's world.

    ``prev[k]`` and ``nxt[k]`` are the same overlap frame's camera-to-world pose in each chunk,
    ``prev_depth[k]`` / ``next_depth[k]`` its median depth there (optional). The fit is Umeyama
    with scale on the camera centres when they are well conditioned (at least 3, planarity >=
    ``min_planarity``, spread >= ``min_baseline_rel`` x the median depth) and its rotation is
    within ``max_rot_disagree_deg`` of the one the overlap frames' rotations imply; otherwise
    ``pose_rotation`` (see the module docstring). ``umeyama_tried`` / ``umeyama_rejected`` say
    whether Umeyama was attempted and turned down for that disagreement; a rejected fit's centres
    are not used for the scale either (the depth ratio is). Every fallback sets ``reason``. When no
    scale can be determined, nothing is guessed: ``S`` and ``scale`` are None, ``scale_from`` is
    "undetermined" and ``reason`` starts "scale undetermined". Returns ``S`` and diagnostics:
    ``residual_rms`` (centre residual, previous chunk's units), ``residual_rel_spread``,
    ``residual_rel_depth``, ``rot_disagreement_deg_max`` (how far the fitted rotation is from
    the one each overlap frame's own rotations imply), ``scale_depth_ratio``.
    """
    if len(prev) != len(nxt) or not len(prev):
        raise ValueError("need matching, nonempty overlap poses")
    P = np.stack([np.asarray(T, float) for T in prev])
    N = np.stack([np.asarray(T, float) for T in nxt])
    dst, src = P[:, :3, 3], N[:, :3, 3]
    n = len(P)
    depth_ratio = None
    depth_ref = None
    if prev_depth is not None and next_depth is not None:
        pd, nd = np.asarray(prev_depth, float), np.asarray(next_depth, float)
        ok = np.isfinite(pd) & np.isfinite(nd) & (pd > 0) & (nd > 0)
        if ok.any():
            depth_ratio = float(np.median(pd[ok] / nd[ok]))
            depth_ref = float(np.median(pd[ok]))
    spread_dst, spread_src = _rms(dst), _rms(src)
    planarity = min(_planarity(dst), _planarity(src))
    scale_ref = depth_ref if depth_ref is not None else max(float(np.linalg.norm(dst.mean(0))), 1.0)
    baseline_rel = min(spread_dst / scale_ref,
                       spread_src / (scale_ref / depth_ratio if depth_ratio else scale_ref))
    baseline_ok = n >= 2 and spread_src > 0 and baseline_rel >= min_baseline_rel
    # Rotation implied by each overlap frame's own orientation: R_prev = R R_next.
    R_pose = _project_so3(sum(P[k, :3, :3] @ N[k, :3, :3].T for k in range(n)))
    reason = None
    tried = n >= 3 and planarity >= min_planarity and baseline_ok
    ume = None
    if tried:
        s_u, R_u, t_u = umeyama(src, dst, with_scale=True)
        ume = {"scale": float(s_u), "rot_vs_poses_deg": _angle_deg(R_pose.T @ R_u)}
    rejected = ume is not None and ume["rot_vs_poses_deg"] > max_rot_disagree_deg
    reasons: list[str] = []
    s = None
    if ume is not None and not rejected:
        fit, scale_from = "umeyama", "centres"
        s, R, t = s_u, R_u, t_u
    else:
        fit, R = "pose_rotation", R_pose
        spread = f"camera centres spread over {baseline_rel:.2%} of the depth"
        if rejected:
            # The guard distrusts these centres: their scale is not used either.
            reasons.append(f"umeyama rotation {ume['rot_vs_poses_deg']:.1f} deg from the overlap "
                           "poses' rotation: rejected, rotation from the poses")
            if depth_ratio is not None:
                s, scale_from = depth_ratio, "depth_ratio"
                reasons.append("scale from the median-depth ratio, not the rejected centres")
            else:
                scale_from = "undetermined"
                reasons.append("no depth to replace the rejected centres' scale")
        else:
            reasons.append("centres too few, collinear or static for umeyama "
                           f"(n={n}, planarity {planarity:.3f}): rotation from the poses")
            if baseline_ok:
                p, q = src - src.mean(0), dst - dst.mean(0)
                s_c = float(np.einsum("ij,ij->", (R @ p.T).T, q) / np.einsum("ij,ij->", p, p))
                if np.isfinite(s_c) and s_c > 0:
                    s, scale_from = s_c, "centres"
                    reasons.append("scale by least squares on the centres")
                elif depth_ratio is not None:
                    s, scale_from = depth_ratio, "depth_ratio"
                    reasons.append(f"centre scale {s_c:.3g} not positive: scale from the "
                                   "median-depth ratio")
                else:
                    scale_from = "undetermined"
                    reasons.append(f"centre scale {s_c:.3g} not positive and no depth")
            elif depth_ratio is not None:
                s, scale_from = depth_ratio, "depth_ratio"
                reasons.append(f"{spread} (< {min_baseline_rel:.0%}): scale from the "
                               "median-depth ratio")
            else:
                scale_from = "undetermined"
                reasons.append(f"{spread} (< {min_baseline_rel:.0%}) and no depth")
        if s is not None:
            t = (dst - s * (R @ src.T).T).mean(axis=0)
    if s is None:
        # Never guessed: the caller marks the chunk unaligned, which breaks the chain there.
        reason = "scale undetermined: " + "; ".join(reasons)
        S = residual = disagree = None
    else:
        reason = "; ".join(reasons) or None
        S = similarity_matrix(s, R, t)
        resid = dst - (s * (R @ src.T).T + t)
        residual = float(np.sqrt((resid ** 2).sum(axis=1).mean()))
        disagree = float(max(_angle_deg(P[k, :3, :3].T @ R @ N[k, :3, :3]) for k in range(n)))
    return {
        "S": S, "fit": fit, "scale": None if s is None else float(s), "scale_from": scale_from,
        "n_overlap": n, "planarity": planarity, "baseline_rel": float(baseline_rel),
        "spread_prev": spread_dst, "spread_next": spread_src,
        "residual_rms": residual,
        "residual_rel_spread": residual / spread_dst if residual is not None and spread_dst > 0
        else None,
        "residual_rel_depth": residual / depth_ref if residual is not None and depth_ref else None,
        "rot_disagreement_deg_max": disagree,
        "umeyama_tried": bool(tried), "umeyama_rejected": bool(rejected),
        "umeyama_scale": None if ume is None else ume["scale"],
        "rot_umeyama_vs_poses_deg": None if ume is None else ume["rot_vs_poses_deg"],
        "scale_depth_ratio": depth_ratio, "reason": reason,
    }


# --- reading caches --------------------------------------------------------------------------

def _frame_indices(cache: PrepassCache) -> list[int]:
    frames = cache.dir / "frames"
    if not frames.is_dir():
        return []
    return sorted(int(p.stem) for p in frames.glob("*.npz") if p.stem.isdigit())


def _model(cache: PrepassCache) -> str:
    model = cache.meta.get("model", cache.model)
    if model not in (CUT3R, VGGT):
        raise ValueError(f"{cache.dir}: no pose alignment for model {model!r}")
    return model


def _vggt_chunks(cache: PrepassCache) -> tuple[dict[int, dict[int, tuple]], dict[int, dict]]:
    """Per chunk: ``{t: (cam2world, median depth)}``, and the chunk windows from ``meta``."""
    data: dict[int, dict[int, tuple]] = {}
    for t in _frame_indices(cache):
        z = cache.load(t)
        ids = np.asarray(z["chunk_ids"]).reshape(-1)
        poses = np.asarray(z["cam2world_in_chunk"]).reshape(-1, 4, 4)
        depth = np.asarray(z.get("depth_median_in_chunk", np.full(len(ids), np.nan))).reshape(-1)
        for k, c in enumerate(ids):
            data.setdefault(int(c), {})[t] = (poses[k].astype(float), float(depth[k]))
    windows = {int(c["index"]): c for c in cache.meta.get("chunks", [])}
    return data, windows


def _align_vggt(cache: PrepassCache) -> tuple[dict[int, np.ndarray], dict]:
    data, windows = _vggt_chunks(cache)
    chunks = sorted(set(data) | set(windows))
    G: dict[int, np.ndarray] = {}
    rows = []
    for c in chunks:
        frames = data.get(c, {})
        row = {"chunk": c, "start": windows.get(c, {}).get("start"),
               "end": windows.get(c, {}).get("end"), "n_frames_present": len(frames),
               "aligned": False, "fit": None, "scale": None, "cum_scale": None,
               "residual_rms": None, "reason": None}
        if c == 0 or not G:
            if c == 0 and frames:
                G[c] = np.eye(4)
                row.update(aligned=True, fit="reference", scale=1.0, cum_scale=1.0,
                           residual_rms=0.0)
            else:
                row["reason"] = "no frames" if not frames else "chunk 0 missing: no reference"
            rows.append(row)
            continue
        prev = c - 1
        if not frames:
            row["reason"] = "no frames"
            rows.append(row)
            continue
        if prev not in G:
            row["reason"] = f"chunk {prev} not aligned"
            rows.append(row)
            continue
        shared = sorted(set(data.get(prev, {})) & set(frames))
        if not shared:
            row["reason"] = f"no overlap frames shared with chunk {prev}"
            rows.append(row)
            continue
        fitd = fit_chunk_similarity([data[prev][t][0] for t in shared],
                                    [frames[t][0] for t in shared],
                                    [data[prev][t][1] for t in shared],
                                    [frames[t][1] for t in shared])
        S = fitd.pop("S")
        row.update(fitd, overlap_frames=shared)
        if S is None:                       # scale undetermined: not guessed, the chain stops
            row["aligned"] = False
            rows.append(row)
            continue
        G[c] = G[prev] @ S
        row.update(aligned=True, cum_scale=split_similarity(G[c])[0])
        rows.append(row)
    poses: dict[int, np.ndarray] = {}
    source: dict[int, int] = {}
    for c in sorted(G):
        for t, (T, _) in sorted(data.get(c, {}).items()):
            if t not in poses:
                poses[t] = apply_similarity(G[c], T)
                source[t] = c
    present = _frame_indices(cache)
    info = {"model": VGGT, "method": "chunk_similarity", "chunking": cache.meta.get("chunking"),
            "frame0_world": "chunk 0's world: VGGT's frame-0 camera (not forced to identity)",
            "chunks": rows, "frame_chunk": {int(t): int(c) for t, c in sorted(source.items())},
            "n_frames_aligned": len(poses),
            "unaligned_frames": [t for t in present if t not in poses],
            "fits": {f: sum(r["fit"] == f for r in rows) for f in ("umeyama", "pose_rotation")}}
    return dict(sorted(poses.items())), info


def load_cam2world(cache: PrepassCache) -> dict[int, np.ndarray]:
    """Each available frame's 4x4 camera-to-world (float64) in the frame-0 camera's world.

    CUT3R: the stored poses, unchanged. VGGT: chunk poses chained by overlap similarities (module
    docstring). Absent frames are absent from the dict.
    """
    if _model(cache) == CUT3R:
        return {t: np.asarray(cache.load(t)["cam2world"], float) for t in _frame_indices(cache)}
    return _align_vggt(cache)[0]


def alignment_info(cache: PrepassCache) -> dict:
    """How ``load_cam2world`` built its poses: plain JSON types, for ``run.json``.

    VGGT: ``chunks`` (per chunk: ``fit`` = reference / umeyama / pose_rotation, ``scale`` relative to
    the previous chunk, ``cum_scale`` relative to chunk 0, ``residual_rms``, ``planarity``,
    ``baseline_rel``, ``rot_disagreement_deg_max``, ``reason`` when not aligned), ``frame_chunk``
    (the chunk each frame's pose came from) and ``unaligned_frames``.
    """
    if _model(cache) == CUT3R:
        present = _frame_indices(cache)
        return {"model": CUT3R, "method": "stored", "n_frames_aligned": len(present),
                "unaligned_frames": [], "chunks": None}
    return _json_safe(_align_vggt(cache)[1])


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj
