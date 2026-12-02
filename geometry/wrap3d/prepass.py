"""Pre-pass cache format, input export and recorded-time replay (Plan 2 A11, spec 6.8/8.9).

Models that cannot run in the main environment (DensePose, CUT3R, VGGT) run in isolated
environments that cannot import ``wrap3d``. They exchange plain files with it:

- inputs: ``export_inputs`` writes PNGs and a JSON manifest per (windowed) clip id;
- results: ``<CACHE_ROOT>/<model>/<clip id "/" -> "__">/<variant>/`` holding
  ``meta.json`` (model, commit or weights, python_version, device, input_mode,
  ``n_frames_expected``), ``frames/{t:06d}.npz`` (keys per model) and ``timing.json``
  (``ms``: per-frame list, ``null`` where not run; ``peak_mem_mb``).

``model`` is a relative path: ``ff3d/<model>`` (variant = input mode) or ``densepose``
(variant ``default``). ``t`` is the source clip index. A missing or partial cache is
reported, never repaired: a method reading it reports ``lost`` for absent frames and the
run records ``prepass_incomplete`` (see ``runner.offline.prepass_provenance``).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import cv2
import numpy as np

from .data.clip import Clip
from .methods.base import WrapMethod
from .runner.offline import RunConfig
from .runner.replay import run_replay
from .runner.runlog import RUNS_DIR

CACHE_ROOT = Path(__file__).resolve().parents[1] / "data" / "cache"
LABEL = "pre-pass timing, no contention"
MODES = ("full", "masked", "masked_blur")
GRAY = 128
BLUR_SIGMA = 15
ERODE_PX = 5          # same erosion as the shared feature tracker (features.py)


def cache_dir(model: str, clip_id: str, variant: str, root: Path = CACHE_ROOT) -> Path:
    return Path(root) / model / clip_id.replace("/", "__") / variant


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


class PrepassCache:
    """Read side of a pre-pass cache. A missing directory is an empty, incomplete cache."""

    def __init__(self, model: str, clip_id: str, variant: str, root: Path = CACHE_ROOT):
        self.model, self.clip_id, self.variant = model, clip_id, variant
        self.dir = cache_dir(model, clip_id, variant, root)
        self.meta: dict = _read_json(self.dir / "meta.json") or {}
        timing = _read_json(self.dir / "timing.json") or {}
        self._ms = list(timing.get("ms", []))
        self.peak_mem_mb: float | None = timing.get("peak_mem_mb")

    @property
    def n_expected(self) -> int | None:
        n = self.meta.get("n_frames_expected")
        return int(n) if n is not None else None

    def _path(self, t: int) -> Path:
        return self.dir / "frames" / f"{t:06d}.npz"

    def has(self, t: int) -> bool:
        return t >= 0 and self._path(t).is_file()

    def load(self, t: int) -> dict:
        if not self.has(t):
            raise KeyError(f"{self.model}/{self.clip_id}/{self.variant}: no cached frame {t}")
        with np.load(self._path(t)) as z:
            return {k: z[k] for k in z.files}

    def ms(self, t: int) -> float:
        if 0 <= t < len(self._ms) and self._ms[t] is not None:
            return float(self._ms[t])
        raise KeyError(f"{self.model}/{self.clip_id}/{self.variant}: no recorded ms for frame {t}")

    def recorded_ms(self) -> list[float]:
        return [float(m) for m in self._ms if m is not None]

    def missing(self) -> list[int] | None:
        """Frames absent from the cache, or None when the expected count is unknown."""
        n = self.n_expected
        return None if n is None else [t for t in range(n) if not self.has(t)]

    @property
    def complete(self) -> bool:
        miss = self.missing()
        return miss is not None and not miss

    def provenance(self) -> dict:
        miss = self.missing()
        n = self.n_expected
        return {**self.meta, "model": self.model, "variant": self.variant, "dir": str(self.dir),
                "n_expected": n, "n_present": None if n is None else n - len(miss),
                "peak_mem_mb": self.peak_mem_mb}


class PrepassWriter:
    """Write side, for the main environment (tests, conversions). Isolated environments write
    the same files by hand (scripts/envs/README.md); timing.json is flushed per frame so a
    crash leaves a usable partial cache."""

    def __init__(self, model: str, clip_id: str, variant: str, meta: dict, root: Path = CACHE_ROOT):
        self.dir = cache_dir(model, clip_id, variant, root)
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self._ms: list[float | None] = []
        self._peak: float | None = None
        (self.dir / "meta.json").write_text(json.dumps({"model": model, **meta}, indent=2))

    def _flush(self) -> None:
        (self.dir / "timing.json").write_text(
            json.dumps({"ms": self._ms, "peak_mem_mb": self._peak}))

    def write_frame(self, t: int, ms: float, **arrays: np.ndarray) -> None:
        np.savez_compressed(self.dir / "frames" / f"{t:06d}.npz", **arrays)
        self._ms.extend([None] * (t + 1 - len(self._ms)))
        self._ms[t] = float(ms)
        self._flush()

    def finish(self, peak_mem_mb: float) -> None:
        self._peak = float(peak_mem_mb)
        self._flush()


def run_replay_recorded(clip: Clip, method: WrapMethod, cfg: RunConfig, cache: PrepassCache,
                        out_root: Path = RUNS_DIR, repeats: int = 1) -> Path:
    """Layer-1 replay clock driven by the cache's recorded per-frame ms (``run_replay``'s code).

    The method still runs on every scheduled frame (it reads the cache); only the step time is
    replaced. Frames with no recorded ms take the median recorded ms and the count is logged
    (``missing_ms_imputed_median``); with none recorded there is nothing to replay.
    """
    recorded = cache.recorded_ms()
    if not recorded:
        raise ValueError(f"{cache.dir}: no recorded timing to replay")
    fill = float(statistics.median(recorded))

    def ms(k: int) -> float:
        try:
            return cache.ms(k)
        except KeyError:
            return fill

    n_untimed = sum(1 for t in range(clip.n_frames) if t >= len(cache._ms) or cache._ms[t] is None)
    extra = {"timing_source": "recorded", "prepass": cache.provenance(),
             "prepass_incomplete": not cache.complete,
             "missing_ms_imputed_median": fill if n_untimed else None,
             "n_frames_untimed": n_untimed}
    return run_replay(clip, method, cfg, repeats, out_root, recorded_ms=ms, label=LABEL, extra=extra)


def _write_png(path: Path, rgb: np.ndarray) -> None:
    if not cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)):
        raise OSError(f"cannot write {path}")


def export_inputs(clip: Clip, out_root: Path, mask_source: str, modes=MODES,
                  erode_px: int = ERODE_PX) -> Path:
    """Write ``clip``'s model inputs as plain PNG/JSON for an isolated environment.

    ``<out_root>/<clip id "/" -> "__">/``: ``full/``, ``masked/`` (background gray 128 outside
    the mask eroded by ``erode_px``), ``masked_blur/`` (background Gaussian sigma 15), ``mask/``
    (the eroded mask, 0/255) and ``manifest.json``. Files are ``{t:06d}.png`` by source index.
    """
    bad = [m for m in modes if m not in MODES]
    if bad:
        raise ValueError(f"unknown input modes {bad}; expected {MODES}")
    needs_mask = any(m != "full" for m in modes)
    masks = clip.input_masks(mask_source) if needs_mask else None
    out = Path(out_root) / clip.id.replace("/", "__")
    for sub in (*modes, *(["mask"] if needs_mask else [])):
        (out / sub).mkdir(parents=True, exist_ok=True)
    kernel = np.ones((3, 3), np.uint8)
    for t in range(clip.n_frames):
        frame = np.asarray(clip.frame(t))
        name = f"{t:06d}.png"
        if "full" in modes:
            _write_png(out / "full" / name, frame)
        if not needs_mask:
            continue
        if masks[t] is None:
            raise ValueError(f"{clip.id}: no mask at frame {t} for masked input modes")
        m = cv2.erode(np.asarray(masks[t], bool).astype(np.uint8), kernel,
                      iterations=erode_px).astype(bool)
        cv2.imwrite(str(out / "mask" / name), m.astype(np.uint8) * 255)
        if "masked" in modes:
            _write_png(out / "masked" / name, np.where(m[..., None], frame, np.uint8(GRAY)))
        if "masked_blur" in modes:
            blur = cv2.GaussianBlur(frame, (0, 0), BLUR_SIGMA)
            _write_png(out / "masked_blur" / name, np.where(m[..., None], frame, blur))
    h, w = np.asarray(clip.frame(0)).shape[:2]
    K = clip.K
    manifest = {
        "clip_id": clip.id, "n_frames": clip.n_frames, "height": h, "width": w,
        "timestamps": [float(x) for x in clip.timestamps], "modes": list(modes),
        "mask_source": mask_source if needs_mask else None, "erode_px": erode_px,
        "gray": GRAY, "blur_sigma": BLUR_SIGMA,
        "K": None if K is None else {"fx": K.fx, "fy": K.fy, "cx": K.cx, "cy": K.cy,
                                      "width": K.width, "height": K.height, "source": K.source},
        "files": {**{m: f"{m}/{{t:06d}}.png" for m in modes},
                  **({"mask": "mask/{t:06d}.png"} if needs_mask else {})},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out
