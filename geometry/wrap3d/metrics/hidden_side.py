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

Scoring follows the runner's rule: errors are scored on every ``valid`` pixel with finite
``obj_xyz`` in ``mask ∩ gt.visible``, lost frames included (they still show texture).
Coverage per class: covered pixels over that class's pixels in ``mask ∩ gt.visible``, summed
over frames, where a lost frame covers 0.

Memory: nothing grows with the clip in RAM, so the runner's measured peak is unaffected.
Medians and p95 come from a fixed log-spaced histogram per class (``ERR_BIN_EDGES``: one bin
[0, 1e-4) then bins 0.5% wide in ratio up to 1e4 tiles, plus an overflow bin capped by the
running maximum), interpolated linearly inside the bin: accurate to 0.5% relative above
1e-4 tiles and to 1e-4 tiles absolute below. The stride-4 grids for ``hidden_side.npz`` are
appended to a spool file on disk (``spool_path``) and only read back by ``grids``/``save``.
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
ERR_BIN_MIN, ERR_BIN_MAX, ERR_BIN_RATIO = 1e-4, 1e4, 1.005
_N_LOG = int(np.ceil(np.log(ERR_BIN_MAX / ERR_BIN_MIN) / np.log(ERR_BIN_RATIO)))
ERR_BIN_EDGES = np.concatenate([[0.0], np.geomspace(ERR_BIN_MIN, ERR_BIN_MAX, _N_LOG + 1)])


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


class _ErrHistogram:
    """Fixed log-spaced histogram of non-negative errors; the last bin is overflow."""

    def __init__(self):
        self.counts = np.zeros(len(ERR_BIN_EDGES), np.int64)  # len(edges) - 1 bins + overflow
        self.max = 0.0

    def add(self, v: np.ndarray) -> None:
        if v.size == 0:
            return
        idx = np.searchsorted(ERR_BIN_EDGES, v, side="right") - 1
        self.counts += np.bincount(idx, minlength=len(self.counts))
        self.max = max(self.max, float(v.max()))

    @property
    def n(self) -> int:
        return int(self.counts.sum())

    def quantile(self, q: float) -> float:
        n = self.n
        if n == 0:
            return float("nan")
        cum = np.cumsum(self.counts)
        rank = q * n
        i = int(np.searchsorted(cum, rank, side="left"))
        i = min(i, len(self.counts) - 1)
        before = cum[i - 1] if i > 0 else 0
        lo = ERR_BIN_EDGES[i]
        hi = ERR_BIN_EDGES[i + 1] if i + 1 < len(ERR_BIN_EDGES) else self.max
        hi = min(hi, self.max) if self.max >= lo else hi
        frac = (rank - before) / self.counts[i] if self.counts[i] else 0.0
        return float(lo + np.clip(frac, 0.0, 1.0) * (hi - lo))


class HiddenSideScorer:
    """Accumulates per-frame hidden-side errors and coverage; call ``add_frame`` from t = 0.

    ``spool_path``: file the stride-4 grids are appended to (removed by ``save``). Without
    one the grids are kept in memory (tests, small clips).
    """

    def __init__(self, K: Intrinsics, dense, stride: int = HIDDEN_GRID_STRIDE,
                 spool_path: Path | None = None):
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
        self._hist = {c: _ErrHistogram() for c in CLASSES}
        self._n_class = dict.fromkeys(CLASSES, 0)
        self._n_cov = dict.fromkeys(CLASSES, 0)
        self._spool = Path(spool_path) if spool_path is not None else None
        if self._spool is not None:
            self._spool.write_bytes(b"")
        self._grid_shape: tuple[int, int] | None = None
        self._n_frames = 0
        self._mem_grids: list[tuple[np.ndarray, np.ndarray]] = []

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

        if out.obj_xyz is None:
            scored = np.zeros((H, W), bool)
        else:
            scored = region & np.asarray(out.valid, bool) & np.isfinite(out.obj_xyz).all(-1)
        covered = scored if not out.lost else np.zeros((H, W), bool)

        if t == 0:
            self._started = True
            self.n_fit_px = int(covered.sum())  # a lost frame 0 fits nothing (failed method)
            if self.n_fit_px >= MIN_FIT_PX:
                try:
                    self.similarity = umeyama(out.obj_xyz[covered], p_true[covered],
                                              with_scale=True)
                except ValueError:  # zero source variance: no defined scale
                    self.similarity = None

        err = np.full((H, W), np.nan)
        if self.similarity is not None and scored.any():
            s, R, tr = self.similarity
            mapped = s * (out.obj_xyz[scored] @ R.T) + tr
            err[scored] = np.linalg.norm(mapped - p_true[scored], axis=1) / self.tile_true

        for name, k in CLASSES.items():
            in_cls = cls == k
            self._n_class[name] += int(in_cls.sum())
            self._n_cov[name] += int((in_cls & covered).sum())
            e = err[in_cls & scored]
            self._hist[name].add(e[np.isfinite(e)])
        st = self.stride
        err_g, cls_g = err[::st, ::st].astype(np.float16), cls[::st, ::st]
        self._grid_shape = err_g.shape
        self._n_frames += 1
        if self._spool is None:
            self._mem_grids.append((err_g, cls_g))
        else:
            with open(self._spool, "ab") as f:
                f.write(err_g.tobytes())
                f.write(cls_g.tobytes())

    def grids(self) -> tuple[np.ndarray, np.ndarray]:
        """``(err float16, cls uint8)``, each ``(T, ceil(H/stride), ceil(W/stride))``."""
        if self._spool is None:
            return (np.stack([g[0] for g in self._mem_grids]),
                    np.stack([g[1] for g in self._mem_grids]))
        h, w = self._grid_shape
        rec = np.dtype([("err", np.float16, (h, w)), ("cls", np.uint8, (h, w))])
        data = np.fromfile(self._spool, dtype=rec, count=self._n_frames)
        return data["err"].copy(), data["cls"].copy()

    def save(self, path: Path) -> Path:
        err, cls = self.grids()
        np.savez_compressed(path, err=err, cls=cls, stride=np.int64(self.stride),
                            tile_true=np.float64(self.tile_true))
        if self._spool is not None:
            self._spool.unlink(missing_ok=True)
        return Path(path)

    def summary(self) -> dict:
        out = {"similarity": similarity_to_json(self.similarity), "n_fit_px": self.n_fit_px,
               "tile_true": self.tile_true, "stride": self.stride,
               "n_frames": self._n_frames, "unit": "tiles of the true object (diameter / 4)",
               "err_quantile": "log-binned histogram, 0.5% relative (1e-4 tiles absolute below 1e-4)"}
        for name in CLASSES:
            h = self._hist[name]
            n = self._n_class[name]
            out[name] = {"err_median": h.quantile(0.5), "err_p95": h.quantile(0.95),
                         "n_scored": h.n,
                         "coverage": self._n_cov[name] / n if n else float("nan"),
                         "n_px": n}
        return out


def common_pixel_summary(run_dirs: list[Path]) -> dict:
    """Per run and class, errors on the pixels every run scored (finite ``err`` in all runs).

    All runs must share one ``cls`` grid: the same clip AND the same mask source (``cls`` is
    built inside the runner's input mask, so runs with a mask policy or maskless methods
    falling back to their own ``valid``/silhouette will differ). A mismatch raises
    ``ValueError``. Returns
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
