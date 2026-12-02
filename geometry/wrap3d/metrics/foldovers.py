"""Foldovers (plan, Metric definitions, "Further metrics"; Experiment 7)."""
from __future__ import annotations

import numpy as np

from ..methods.raster2d import signed_areas

# ``WrapOutput.aux`` keys a mesh method sets so the runner can count foldovers.
AUX_MESH_VERTS = "mesh_verts_2d"   # (V, 2) image-plane vertex positions this frame
AUX_MESH_FACES = "mesh_faces"      # (F, 3) int; the same faces every frame


def foldover_count(verts_t: np.ndarray, verts_0: np.ndarray, faces: np.ndarray) -> int:
    """Triangles whose image orientation has flipped relative to the first frame.

    A face counts when its signed area at ``t`` and at frame 0 are both finite,
    non-zero and of opposite sign. Degenerate (zero-area) or non-finite faces are
    not orientation evidence, so they are never counted.
    """
    faces = np.asarray(faces, int)
    if len(faces) == 0:
        return 0
    a_t, a_0 = signed_areas(verts_t, faces), signed_areas(verts_0, faces)
    ok = np.isfinite(a_t) & np.isfinite(a_0) & (a_t != 0) & (a_0 != 0)
    return int(np.count_nonzero(ok & (np.sign(a_t) != np.sign(a_0))))


def foldover_summary(counts: list[int], n_faces: int) -> dict:
    """Per-frame foldover counts (frames that had a mesh) as run-level numbers."""
    c = np.asarray(counts, float)
    return {"max_per_frame": int(c.max()), "mean_per_frame": float(c.mean()),
            "frac_frames_with_foldover": float(np.mean(c > 0)),
            "n_frames": len(counts), "n_faces": int(n_faces)}
