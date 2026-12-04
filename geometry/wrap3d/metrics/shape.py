"""Exp 10 shape metrics: predicted-vs-true surface distance and per-triangle mesh stretch."""
from __future__ import annotations

import numpy as np
import open3d as o3d

from ..camera import Intrinsics, transform
from ..groundtruth.mesh_projection import depth_test
from ..mesh import Mesh, reference_diagonal
from .distortion import det_aniso_2x2

DEGENERATE_REL = 1e-10  # |e1 x e2| below this fraction of (|e1|^2 + |e2|^2): degenerate


def sample_surface(vertices: np.ndarray, faces: np.ndarray, n: int,
                   rng: np.random.Generator) -> np.ndarray:
    """``n`` area-weighted uniform samples on a triangle mesh."""
    tri = np.asarray(vertices, float)[np.asarray(faces)]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError("cannot sample a mesh with zero or non-finite area")
    f = rng.choice(len(tri), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w0, w1, w2 = 1 - s, s * (1 - r2), s * r2
    return w0[:, None] * tri[f, 0] + w1[:, None] * tri[f, 1] + w2[:, None] * tri[f, 2]


def _distances(vertices: np.ndarray, faces: np.ndarray, query: np.ndarray) -> np.ndarray:
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(faces, np.uint32)))
    q = o3d.core.Tensor(np.ascontiguousarray(query, np.float32))
    return scene.compute_distance(q).numpy().astype(float)


def _stats(v: np.ndarray) -> dict:
    if v.size == 0:
        return {"median": float("nan"), "p95": float("nan"), "n": 0}
    return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "n": int(v.size)}


def shape_error(pred: Mesh, true_c0: Mesh, S: np.ndarray | None, K: Intrinsics,
                depth0_true: np.ndarray, n_samples: int = 20_000, seed: int = 0) -> dict:
    """Surface distance between a predicted mesh and the true mesh, both in C0.

    ``S`` (4×4, method units → true C0, e.g. ``metrics["hidden_side"]["similarity"]["matrix"]``)
    is applied to ``pred`` first. ``n_samples`` area-weighted samples are drawn on each
    surface. True→predicted distances are split by each true sample's frame-0 visibility
    (``depth_test`` against ``depth0_true``, NaN = no surface); the predicted→true median is
    overall. All distances are fractions of the true mesh's bounding-box diagonal.
    ``S is None`` (a failed run with no similarity) raises ``ValueError``.
    """
    if S is None:
        raise ValueError("shape_error needs the similarity S; skip runs whose fit failed")
    S = np.asarray(S, float)
    if S.shape != (4, 4) or not np.isfinite(S).all():
        raise ValueError(f"S must be a finite 4x4 matrix, got shape {S.shape}")
    rng = np.random.default_rng(seed)
    pred_v = transform(S, pred.vertices)
    true_v = np.asarray(true_c0.vertices, float)
    diagonal = float(reference_diagonal(true_c0))
    true_s = sample_surface(true_v, true_c0.faces, n_samples, rng)
    pred_s = sample_surface(pred_v, pred.faces, n_samples, rng)
    t2p = _distances(pred_v, pred.faces, true_s) / diagonal
    p2t = _distances(true_v, true_c0.faces, pred_s) / diagonal
    _, _, vis = depth_test(K, true_s, np.asarray(depth0_true, float))
    return {"visible0": _stats(t2p[vis]), "hidden0": _stats(t2p[~vis]),
            "pred_to_true_median": float(np.median(p2t)), "diagonal": diagonal,
            "n_samples": int(n_samples), "unit": "fraction of the true mesh bbox diagonal"}


def _plane_coords(tri: np.ndarray):
    """Edges of each triangle in its own in-plane orthonormal frame, and its unit normal.

    Returns ``(A, normal, ok)``: ``A`` (F,2,2) with columns e1, e2 in the frame
    (u = e1/|e1|, w = n × u); ``ok`` False for degenerate triangles.
    """
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cr = np.cross(e1, e2)
    area2 = np.linalg.norm(cr, axis=1)
    scale = np.einsum("ij,ij->i", e1, e1) + np.einsum("ij,ij->i", e2, e2)
    ok = np.isfinite(area2) & (area2 > DEGENERATE_REL * scale) & (scale > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = cr / area2[:, None]
        u = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    w = np.cross(n, u)
    A = np.stack([np.stack([np.einsum("ij,ij->i", e1, u), np.einsum("ij,ij->i", e2, u)], -1),
                  np.stack([np.einsum("ij,ij->i", e1, w), np.einsum("ij,ij->i", e2, w)], -1)],
                 axis=1)
    return A, n, ok


def mesh_stretch(ref_vertices: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Per-triangle stretch of ``vertices`` relative to ``ref_vertices`` (same faces).

    Each face's 2×2 map from the reference triangle to the current one, each expressed in
    its own plane, goes through the distortion closed form (``det_aniso_2x2``):
    ``log(area ratio) = log det`` and anisotropy ``sigma1/sigma2``. Faces whose reference
    triangle is degenerate are excluded (``n_degenerate``); faces collapsed in the current
    mesh are excluded from the statistics too (``n_collapsed``). ``n_flipped``: faces whose
    current normal points against the reference normal (dot < 0), compared in the shared
    coordinate frame of both vertex sets (e.g. startup vs nudged vertices, both in C0). Unlike
    log-area and anisotropy it is NOT invariant to a rigid motion of ``vertices``: a 180°
    rotation of an unchanged mesh counts every face.
    """
    faces = np.asarray(faces, int)
    ref = np.asarray(ref_vertices, float)[faces]
    cur = np.asarray(vertices, float)[faces]
    A, n_ref, ok_ref = _plane_coords(ref)
    B, n_cur, ok_cur = _plane_coords(cur)
    use = ok_ref & ok_cur
    nan = float("nan")
    out = {"logarea_abs_median": nan, "logarea_abs_p95": nan, "aniso_median": nan,
           "aniso_p95": nan,
           "n_flipped": int((np.einsum("ij,ij->i", n_ref[use], n_cur[use]) < 0).sum()),
           "n_degenerate": int((~ok_ref).sum()), "n_collapsed": int((ok_ref & ~ok_cur).sum()),
           "n_faces": len(faces)}
    if use.any():
        M = B[use] @ np.linalg.inv(A[use])
        det, aniso = det_aniso_2x2(M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1])
        la = np.abs(np.log(det))
        out.update(logarea_abs_median=float(np.median(la)),
                   logarea_abs_p95=float(np.percentile(la, 95)),
                   aniso_median=float(np.median(aniso)), aniso_p95=float(np.percentile(aniso, 95)))
    return out
