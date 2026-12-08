"""Pattern-distortion metrics: local Jacobian of the texture-coordinate map."""
from __future__ import annotations

import numpy as np


def _jacobian(uv: np.ndarray):
    """Central-difference Jacobian entries on the interior (H-2, W-2) grid.

    J = [[du/dx, du/dy], [dv/dx, dv/dy]] with x the column axis, y the row axis.
    """
    dx = (uv[1:-1, 2:] - uv[1:-1, :-2]) / 2.0
    dy = (uv[2:, 1:-1] - uv[:-2, 1:-1]) / 2.0
    return dx[..., 0], dy[..., 0], dx[..., 1], dy[..., 1]  # a, b, c, d


def _det_aniso(uv: np.ndarray):
    return det_aniso_2x2(*_jacobian(uv))


def det_aniso_2x2(a, b, c, d):
    """Determinant and singular-value ratio sigma1/sigma2 of [[a, b], [c, d]] (elementwise)."""
    det = a * d - b * c
    e = a * a + b * b + c * c + d * d
    with np.errstate(invalid="ignore", divide="ignore"):
        hi = np.sqrt(np.maximum(e + 2 * np.abs(det), 0))
        lo = np.sqrt(np.maximum(e - 2 * np.abs(det), 0))
        # sigma1 = (hi + lo) / 2, sigma2 = (hi - lo) / 2 (closed form for 2x2)
        ratio = (hi + lo) / (hi - lo)
    return det, ratio


def distortion_frame(uv_m: np.ndarray, uv_gt: np.ndarray, mask: np.ndarray) -> dict:
    """Per-pixel distortion of the method's uv map relative to ground truth.

    Evaluated at in-mask pixels whose four 4-neighbours are finite in both maps
    (and which are finite themselves). Returns 1-D arrays over those pixels:
      logdet: signed log(det J_m / det J_gt)
      aniso:  (sigma1/sigma2)_m / (sigma1/sigma2)_gt
    Pixels where either determinant is <= 0 or non-finite (foldover, degenerate)
    cannot take a log; they are excluded and counted in ``n_excluded``.
    """
    uv_m = np.asarray(uv_m, float)
    uv_gt = np.asarray(uv_gt, float)
    both = np.isfinite(uv_m).all(-1) & np.isfinite(uv_gt).all(-1)
    centre = both[1:-1, 1:-1]
    stencil = centre & both[1:-1, 2:] & both[1:-1, :-2] & both[2:, 1:-1] & both[:-2, 1:-1]
    cand = stencil & np.asarray(mask, bool)[1:-1, 1:-1]
    det_m, r_m = _det_aniso(np.where(both[..., None], uv_m, 0.0))
    det_g, r_g = _det_aniso(np.where(both[..., None], uv_gt, 0.0))
    ok = cand & (det_m > 0) & (det_g > 0) & np.isfinite(r_m) & np.isfinite(r_g) & (r_g > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        logdet = np.log(det_m[ok] / det_g[ok])
        aniso = r_m[ok] / r_g[ok]
    return {"logdet": logdet, "aniso": aniso, "n_excluded": int(cand.sum() - ok.sum())}


def distortion_summary(frames: list) -> dict:
    """Median and p95 over all frames of |logdet| and of aniso. NaN if empty."""
    ld = [np.abs(f["logdet"]) for f in frames if f["logdet"].size]
    an = [f["aniso"] for f in frames if f["aniso"].size]
    out = {}
    for name, parts in (("logdet", ld), ("aniso", an)):
        if parts:
            v = np.concatenate(parts)
            out[f"{name}_median"] = float(np.median(v))
            out[f"{name}_p95"] = float(np.percentile(v, 95))
        else:
            out[f"{name}_median"] = out[f"{name}_p95"] = float("nan")
    return out


def depth_scale(Z_gt: np.ndarray, Z_method: np.ndarray, mask: np.ndarray) -> float:
    """Median of Z_gt / Z_method over mask pixels where both are finite and > 0."""
    Zg = np.asarray(Z_gt, float)
    Zm = np.asarray(Z_method, float)
    with np.errstate(invalid="ignore"):
        ok = np.asarray(mask, bool) & np.isfinite(Zg) & np.isfinite(Zm) & (Zg > 0) & (Zm > 0)
    if not ok.any():
        return float("nan")
    return float(np.median(Zg[ok] / Zm[ok]))
