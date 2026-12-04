"""Hidden-side placement (Exp 10): where each shown object point lands, split by frame-0 visibility.

A method in object mode shows texture coordinate ``obj_xyz`` (frame-0 camera frame C0, the
method's own units, e.g. Depth Pro's). The truth for that pixel is the true object point
mapped into C0 by the first true pose, ``p_true = T_gt0 · gt.obj_xyz``. The method's units
differ from the truth by a similarity, fitted once at frame 0 (Umeyama with scale) on
``valid ∩ mask ∩ gt.visible`` pixels; with fewer than ``MIN_FIT_PX`` pixels, a lost frame 0
or a degenerate fit, the similarity is ``None`` and every error is NaN.

Each true point is ``visible0`` if ``depth_test`` against frame 0's true depth (NaN outside
``gt0.visible``) passes, else ``hidden0``. Per pixel the error is
``|S(obj_xyz) − p_true| / tile_true`` with ``tile_true = dense.diameter / 4``.

Coverage per class: covered pixels over that class's pixels in ``mask ∩ gt.visible``, summed
over frames. A pixel is covered (and scored) when it is ``valid`` with finite ``obj_xyz`` on a
frame that is not ``lost``: a lost frame covers 0 and scores nothing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..camera import Intrinsics, transform
from ..groundtruth.mesh_projection import depth_test
from ..registration import umeyama

HIDDEN_GRID_STRIDE = 4
MIN_FIT_PX = 30
CLASSES = {"visible0": 1, "hidden0": 2}
NPZ_NAME = "hidden_side.npz"


def similarity_to_json(sim: tuple[float, np.ndarray, np.ndarray] | None) -> dict | None:
    if sim is None:
        return None
    s, R, t = sim
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = t
    return {"s": float(s), "R": R.tolist(), "t": t.tolist(), "matrix": M.tolist()}


def _stats(v: np.ndarray) -> tuple[float, float]:
    if v.size == 0:
        return float("nan"), float("nan")
    return float(np.median(v)), float(np.percentile(v, 95))


class HiddenSideScorer:
    """Accumulates per-frame hidden-side errors and coverage; call ``add_frame`` from t = 0."""

    def __init__(self, K: Intrinsics, dense, stride: int = HIDDEN_GRID_STRIDE):
        self.K = K
        self.dense = dense
        self.stride = stride
        self.tile_true = float(dense.diameter) / 4.0
        gt0 = dense.frame(0)
        self._T0 = np.asarray(gt0.T_cam_obj, float)
        self._depth0 = np.where(np.asarray(gt0.visible, bool), gt0.depth, np.nan)
        self._started = False
        self.similarity: tuple[float, np.ndarray, np.ndarray] | None = None
        self.n_fit_px = 0
        self._errs = {c: [] for c in CLASSES}
        self._n_class = dict.fromkeys(CLASSES, 0)
        self._n_cov = dict.fromkeys(CLASSES, 0)
        self._err_grid: list[np.ndarray] = []
        self._cls_grid: list[np.ndarray] = []

    def add_frame(self, t: int, out, mask: np.ndarray, gt=None) -> None:
        """Score frame ``t``; ``gt`` is ``dense.frame(t)`` if the caller already loaded it."""
        if not self._started and t != 0:
            raise ValueError("HiddenSideScorer: the first frame added must be t = 0")
        if gt is None:
            gt = self.dense.frame(t)
        mask = np.asarray(mask, bool)
        H, W = mask.shape
        region = mask & np.asarray(gt.visible, bool) & np.isfinite(gt.obj_xyz).all(-1)
        p_true = np.full((H, W, 3), np.nan)
        p_true[region] = transform(self._T0, gt.obj_xyz[region])
        cls = np.zeros((H, W), np.uint8)
        if region.any():
            _, _, vis = depth_test(self.K, p_true[region], self._depth0)
            cls[region] = np.where(vis, CLASSES["visible0"], CLASSES["hidden0"])

        if out.lost or out.obj_xyz is None:
            covered = np.zeros((H, W), bool)
        else:
            covered = (region & np.asarray(out.valid, bool)
                       & np.isfinite(out.obj_xyz).all(-1))

        if t == 0:
            self._started = True
            self.n_fit_px = int(covered.sum())
            if self.n_fit_px >= MIN_FIT_PX:
                try:
                    self.similarity = umeyama(out.obj_xyz[covered], p_true[covered],
                                              with_scale=True)
                except ValueError:  # zero source variance: no defined scale
                    self.similarity = None

        err = np.full((H, W), np.nan)
        if self.similarity is not None and covered.any():
            s, R, tr = self.similarity
            mapped = s * (out.obj_xyz[covered] @ R.T) + tr
            err[covered] = np.linalg.norm(mapped - p_true[covered], axis=1) / self.tile_true

        for name, k in CLASSES.items():
            in_cls = cls == k
            self._n_class[name] += int(in_cls.sum())
            self._n_cov[name] += int((in_cls & covered).sum())
            e = err[in_cls & covered]
            self._errs[name].append(e[np.isfinite(e)].astype(np.float32))
        st = self.stride
        self._err_grid.append(err[::st, ::st].astype(np.float16))
        self._cls_grid.append(cls[::st, ::st])

    def grids(self) -> tuple[np.ndarray, np.ndarray]:
        """``(err float16, cls uint8)``, each ``(T, ceil(H/stride), ceil(W/stride))``."""
        return np.stack(self._err_grid), np.stack(self._cls_grid)

    def save(self, path: Path) -> Path:
        err, cls = self.grids()
        np.savez_compressed(path, err=err, cls=cls, stride=np.int64(self.stride),
                            tile_true=np.float64(self.tile_true))
        return Path(path)

    def summary(self) -> dict:
        out = {"similarity": similarity_to_json(self.similarity), "n_fit_px": self.n_fit_px,
               "tile_true": self.tile_true, "stride": self.stride,
               "n_frames": len(self._err_grid), "unit": "tiles of the true object (diameter / 4)"}
        for name in CLASSES:
            parts = self._errs[name]
            med, p95 = _stats(np.concatenate(parts) if parts else np.zeros(0))
            n = self._n_class[name]
            out[name] = {"err_median": med, "err_p95": p95,
                         "coverage": self._n_cov[name] / n if n else float("nan"),
                         "n_px": n}
        return out


def common_pixel_summary(run_dirs: list[Path]) -> dict:
    """Per run and class, errors on the pixels every run scored (finite ``err`` in all runs).

    All runs must share one ``cls`` grid (same clip). Returns
    ``{str(run_dir): {class: {err_median, err_p95, n_px}}}``; an empty intersection gives
    NaN statistics and ``n_px = 0``. Pass only non-failed runs: one run that scored nothing
    empties the intersection for all.
    """
    run_dirs = [Path(d) for d in run_dirs]
    if not run_dirs:
        raise ValueError("common_pixel_summary needs at least one run")
    errs, cls0 = [], None
    for d in run_dirs:
        with np.load(d / NPZ_NAME) as z:
            err, cls = z["err"].astype(np.float32), z["cls"]
        if cls0 is None:
            cls0 = cls
        elif cls.shape != cls0.shape or err.shape != cls0.shape:
            raise ValueError(f"{d}: hidden_side grid shape {cls.shape} != {cls0.shape}")
        elif not np.array_equal(cls, cls0):
            raise ValueError(f"{d}: hidden_side classes differ from {run_dirs[0]} (not the same clip?)")
        if err.shape != cls.shape:
            raise ValueError(f"{d}: err shape {err.shape} != cls shape {cls.shape}")
        errs.append(err)
    common = np.logical_and.reduce([np.isfinite(e) for e in errs])
    out = {}
    for d, err in zip(run_dirs, errs):
        out[str(d)] = {}
        for name, k in CLASSES.items():
            sel = common & (cls0 == k)
            med, p95 = _stats(err[sel].astype(float))
            out[str(d)][name] = {"err_median": med, "err_p95": p95, "n_px": int(sel.sum())}
    return out
