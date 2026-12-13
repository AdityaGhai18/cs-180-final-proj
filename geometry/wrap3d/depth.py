"""Monocular depth models: Depth Pro, Depth Pro 2 (S, B) and Depth Anything V2 (relative +
metric Small).

Every prediction is a ``DepthResult`` with a type tag:

- ``metric_Z``: metres along the optical axis. Depth Pro, and the two DA-V2
  Metric Small checkpoints (their head is ``sigmoid * max_depth`` with
  ``depth_estimation_type == "metric"`` in the checkpoint config, checked at load;
  ``max_depth`` is 20 m indoor, 80 m outdoor).
- ``relative_inverse``: DA-V2 Small relative output, an affine-invariant inverse
  depth (disparity-like, larger = nearer). Never use it as ``Z`` without an
  explicitly named conversion (e.g. an oracle scale/shift fit to true depth).

Focal consistency (plan §Camera intrinsics): a metric model's depth assumes a
focal length ``f_model``. Depth Pro predicts it (``focal_px``) and its
post-processing gives ``Z = f / (width * inv)``, linear in ``f``
(``test_depthpro_depth_proportional_to_focal``), so a run whose ``K`` has a
different focal rescales by ``f_run / f_model`` (``match_depth_to_K``). The DA-V2
metric checkpoints output no focal (they assume their training cameras' focal,
which is not given per image), so ``focal_px`` is None and they are *not*
rescaled; ``match_depth_to_K`` says so in the result's ``note``.

Device: MPS in fp16 when available, else CPU fp32. Any MPS failure (load or
inference, or an all-non-finite output) falls back to CPU fp32 with a warning.

Downloads: checkpoints load from the local Hugging Face cache only
(``local_files_only=True``). A missing checkpoint raises; downloading needs the
user's approval and then an explicit opt-in, ``DepthModel.load(...,
allow_download=True)`` or ``WRAP3D_ALLOW_DOWNLOAD=1`` in the environment.

Per-frame depth (spec §8.4, Experiment 4): ``frame_depth`` gives a fast model's depth
for any frame in frame-0 Depth Pro units, rescaled to the run's ``K``. The alignment
is fitted once, on frame 0, and cached; ``FrameDepthProvider`` is how the runner hands
it to methods (``InitData.frame_depth``). Video Depth Anything streaming is deferred
(ruling Q20).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import hashlib
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from .camera import Intrinsics
from .depth_align import apply_inverse_affine, fit_inverse_affine, fit_scale

log = logging.getLogger("wrap3d.depth")

ModelName = Literal["depthpro", "dav2_rel_small", "dav2_metric_indoor_small",
                    "dav2_metric_outdoor_small", "depthpro2_s", "depthpro2_b"]
DepthKind = Literal["metric_Z", "relative_inverse"]

MODEL_IDS: dict[str, str] = {
    "depthpro": "apple/DepthPro-hf",
    "dav2_rel_small": "depth-anything/Depth-Anything-V2-Small-hf",
    "dav2_metric_indoor_small": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "dav2_metric_outdoor_small": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    # Depth Pro 2 (apple/ml-depth-pro-2 package, not transformers); metric Z + focal length
    "depthpro2_s": "apple/DepthPro2-S",
    "depthpro2_b": "apple/DepthPro2-B",
}
DEPTHPRO2_FOCAL_REPO = "apple/DepthPro2-focal"
DEPTH_KINDS: dict[str, DepthKind] = {
    "depthpro": "metric_Z",
    "dav2_rel_small": "relative_inverse",
    "dav2_metric_indoor_small": "metric_Z",
    "dav2_metric_outdoor_small": "metric_Z",
    "depthpro2_s": "metric_Z",
    "depthpro2_b": "metric_Z",
}
DEPTH_SOURCES = ("depthpro", "dav2_metric", "dav2_rel_small")
DEPTH_CACHE = Path(__file__).parents[1] / "data" / "cache" / "depth"
DEPTH_ALIGN_CACHE = Path(__file__).parents[1] / "data" / "cache" / "depth_align"
ALLOW_DOWNLOAD_ENV = "WRAP3D_ALLOW_DOWNLOAD"


@dataclass
class DepthResult:
    depth: np.ndarray                 # (H, W) float32, at the input frame's resolution
    kind: DepthKind
    model_id: str
    focal_px: float | None            # focal the depth assumes (Depth Pro); None for DA-V2
    device: str
    ms: float
    fov_deg: float | None = None      # Depth Pro's predicted horizontal field of view
    dtype: str | None = None          # inference dtype, e.g. "float16"
    note: str = ""
    cache_hit: bool | None = None     # transient call provenance; never persisted in cache meta

    def meta(self) -> dict:
        d = asdict(self)
        d.pop("depth")
        d.pop("cache_hit")
        return d


def rescale_depth_to_focal(depth: np.ndarray, f_model: float, f_run: float) -> np.ndarray:
    """``depth * f_run / f_model`` (metric depth that scales linearly with focal)."""
    for name, f in (("f_model", f_model), ("f_run", f_run)):
        if not (math.isfinite(f) and f > 0):
            raise ValueError(f"{name} must be finite and > 0, got {f!r}")
    d = np.asarray(depth)
    return (d * (f_run / f_model)).astype(d.dtype if d.dtype.kind == "f" else np.float32)


def match_depth_to_K(result: DepthResult, K: Intrinsics) -> DepthResult:
    """Copy of ``result`` whose depth assumes ``K.fx`` (when that is possible).

    Rescales only ``metric_Z`` depth with a known ``focal_px``; otherwise the depth
    is returned unchanged and ``note`` says why it was not rescaled.
    """
    prefix = result.note + "; " if result.note else ""
    if result.kind != "metric_Z":
        return replace(result, note=prefix + f"not rescaled: {result.kind} is not metric Z")
    if result.focal_px is None:
        return replace(result, note=prefix + "not rescaled: model gives no focal length")
    depth = rescale_depth_to_focal(result.depth, result.focal_px, K.fx)
    return replace(result, depth=depth, focal_px=float(K.fx),
                   note=prefix + f"rescaled ×f_run/f_model = {K.fx:g}/{result.focal_px:g} "
                                 f"(K source {K.source})")


def resolve_depth_model(clip, source: str) -> ModelName:
    """Checkpoint name for a run's ``depth_source``; ``dav2_metric`` picks by scene type."""
    if source not in DEPTH_SOURCES:
        raise ValueError(f"unknown depth source {source!r}; expected one of {DEPTH_SOURCES}")
    if source != "dav2_metric":
        return source  # type: ignore[return-value]
    scene = clip.meta.get("scene_type")
    if scene not in ("indoor", "outdoor"):
        raise ValueError(f"{clip.id}: dav2_metric needs meta['scene_type'] 'indoor' or "
                         f"'outdoor', got {scene!r}")
    return f"dav2_metric_{scene}_small"  # type: ignore[return-value]


# --- models ---------------------------------------------------------------------

def _default_device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"   # exp11: Linux GPU host


class DepthModel:
    """A loaded depth checkpoint. ``load`` picks MPS fp16 when available."""

    def __init__(self, name: ModelName, model, processor, device: str, dtype):
        self.name, self.model, self.processor = name, model, processor
        self.device, self.dtype = device, dtype
        self.model_id = MODEL_IDS[name]
        self.kind = DEPTH_KINDS[name]

    @classmethod
    def load(cls, name: ModelName, device: str | None = None,
             allow_download: bool | None = None) -> "DepthModel":
        """Load from the local HF cache; ``allow_download`` (default: the
        ``WRAP3D_ALLOW_DOWNLOAD=1`` env var) permits fetching a missing checkpoint."""
        if name not in MODEL_IDS:
            raise ValueError(f"unknown depth model {name!r}; expected one of {list(MODEL_IDS)}")
        import torch
        from transformers import AutoImageProcessor

        device = device or _default_device()
        model_id = MODEL_IDS[name]
        if allow_download is None:
            allow_download = os.environ.get(ALLOW_DOWNLOAD_ENV) == "1"
        local_only = not allow_download
        if name.startswith("depthpro2"):
            return cls._load_depthpro2(name, device, local_only)
        try:
            processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=local_only)
            model = cls._from_pretrained(name, local_only)
        except OSError as e:
            if not local_only:
                raise
            raise RuntimeError(
                f"{model_id} is not in the local Hugging Face cache and downloads are off. "
                f"Downloading it needs the user's approval; then pass allow_download=True or "
                f"set {ALLOW_DOWNLOAD_ENV}=1 once.") from e
        if allow_download:
            log.warning("%s: downloads allowed (fetched if missing from the HF cache)", model_id)
        dtype = torch.float16 if device == "mps" else torch.float32
        try:
            model = model.to(device=device, dtype=dtype)
        except Exception as e:  # noqa: BLE001 - any device failure falls back, logged
            if device == "cpu":
                raise
            log.warning("%s: cannot move to %s/%s (%s: %s); falling back to cpu/float32",
                        model_id, device, dtype, type(e).__name__, e)
            device, dtype = "cpu", torch.float32
            model = model.to(device=device, dtype=dtype)
        model.eval()
        log.info("loaded %s on device=%s dtype=%s", model_id, device, str(dtype).split(".")[-1])
        return cls(name, model, processor, device, dtype)

    @classmethod
    def _load_depthpro2(cls, name: ModelName, device: str, local_only: bool) -> "DepthModel":
        """Depth Pro 2 (S or B) plus its shared focal-length head, from the local HF cache.

        Runs in bfloat16 (as trained; float16 gives NaNs on MPS). Two compatibility shims:
        the package imports PyAV for video I/O at module level, whose bundled FFmpeg clashes
        with OpenCV's (duplicate libavdevice classes), so a stub ``av`` is used when PyAV is
        absent (we never decode video through it); and the focal head's antialiased resize has
        no MPS kernel in torch 2.6, so that one resize runs on the CPU.
        """
        import sys
        import types
        import torch
        try:
            import av  # noqa: F401
        except ImportError:
            sys.modules.setdefault("av", types.ModuleType("av"))
        try:
            from depth_pro_2 import DepthPro2
            from depth_pro_2.network.fov import FOVEstimator
        except ImportError as e:
            raise RuntimeError("Depth Pro 2 needs the ml-depth-pro-2 package: pip install --no-deps "
                               "git+https://github.com/apple-aiml-research/ml-depth-pro-2") from e
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        if not getattr(FOVEstimator, "_wrap3d_cpu_resize", False):
            orig = FOVEstimator.resize

            def resize(self, x):
                if x.device.type == "mps":
                    return orig(self, x.float().cpu()).to(x.device, x.dtype)
                return orig(self, x)
            FOVEstimator.resize = resize
            FOVEstimator._wrap3d_cpu_resize = True

        precision = torch.float32 if device == "cpu" else torch.bfloat16
        try:
            model = DepthPro2.from_pretrained(MODEL_IDS[name], precision=precision,
                                              local_files_only=local_only)
            fov_path = hf_hub_download(DEPTHPRO2_FOCAL_REPO, "model.safetensors",
                                       local_files_only=local_only)
        except Exception as e:  # noqa: BLE001 - missing cache files raise various errors
            if not local_only:
                raise
            raise RuntimeError(
                f"{MODEL_IDS[name]} or {DEPTHPRO2_FOCAL_REPO} is not in the local Hugging Face "
                f"cache and downloads are off ({type(e).__name__}: {e}). Downloading needs the "
                f"user's approval; then set {ALLOW_DOWNLOAD_ENV}=1 once.") from e
        model.fov = FOVEstimator(precision)
        model.fov.load_state_dict(load_file(fov_path))
        model = model.to(device).eval()
        log.info("loaded %s on device=%s dtype=%s", MODEL_IDS[name], device,
                 str(precision).split(".")[-1])
        return cls(name, model, None, device, precision)

    @staticmethod
    def _from_pretrained(name: str, local_only: bool):
        model_id = MODEL_IDS[name]
        if name == "depthpro":
            from transformers import DepthProForDepthEstimation
            model, info = DepthProForDepthEstimation.from_pretrained(
                model_id, use_fov_model=True, output_loading_info=True,
                local_files_only=local_only)
            missing = [k for k in info.get("missing_keys", []) if k.startswith("fov_model")]
            if model.fov_model is None or missing:
                raise RuntimeError(f"{model_id}: FOV head not loaded (missing {missing[:3]}...); "
                                   "focal_length would be unavailable or random")
            return model
        from transformers import AutoModelForDepthEstimation
        model = AutoModelForDepthEstimation.from_pretrained(model_id,
                                                            local_files_only=local_only)
        expected = "relative" if DEPTH_KINDS[name] == "relative_inverse" else "metric"
        got = getattr(model.config, "depth_estimation_type", None)
        if got != expected:
            raise RuntimeError(f"{model_id}: config depth_estimation_type={got!r}, expected "
                               f"{expected!r}; refusing to tag its output {DEPTH_KINDS[name]}")
        return model

    def _to_cpu(self, reason: str) -> None:
        import torch
        log.warning("%s: %s on %s/%s; falling back to cpu/float32", self.model_id, reason,
                    self.device, str(self.dtype).split(".")[-1])
        self.model = self.model.to(device="cpu", dtype=torch.float32)
        if self.name.startswith("depthpro2"):
            self.model.precision = torch.float32
            if self.model.fov is not None:
                self.model.fov.precision = torch.float32
        self.device, self.dtype = "cpu", torch.float32

    def predict(self, rgb: np.ndarray) -> DepthResult:
        """Depth for one RGB uint8 (H, W, 3) frame, at (H, W)."""
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected an (H, W, 3) RGB frame, got shape {rgb.shape}")
        if self.device != "cpu":
            try:
                r = self._predict(rgb)
            except Exception as e:  # noqa: BLE001 - any MPS failure falls back, logged
                self._to_cpu(f"inference failed ({type(e).__name__}: {e})")
            else:
                focal_ok = r.focal_px is None or math.isfinite(r.focal_px)
                if np.isfinite(r.depth).any() and focal_ok:
                    return r
                self._to_cpu("non-finite output")
        return self._predict(rgb)

    def _predict(self, rgb: np.ndarray) -> DepthResult:
        if self.name.startswith("depthpro2"):
            return self._predict_depthpro2(rgb)
        import torch
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        inputs = self.processor(images=rgb, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            out = self.model(pixel_values=pixel_values)
        # post-process in float32 on the CPU (fov -> focal involves tan in fp16 otherwise)
        out.predicted_depth = out.predicted_depth.float().cpu()
        fov = getattr(out, "field_of_view", None)
        if fov is not None:
            out.field_of_view = fov.float().cpu()
        post = self.processor.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
        depth = post["predicted_depth"].float().numpy().astype(np.float32)
        ms = (time.perf_counter() - t0) * 1e3
        focal = post.get("focal_length")
        fov_v = post.get("field_of_view")
        return DepthResult(
            depth=depth, kind=self.kind, model_id=self.model_id,
            focal_px=float(focal) if focal is not None else None, device=self.device, ms=ms,
            fov_deg=float(fov_v) if fov_v is not None else None,
            dtype=str(self.dtype).split(".")[-1])


    def _predict_depthpro2(self, rgb: np.ndarray) -> DepthResult:
        import torch
        from depth_pro_2.model import to_normalized_tensor
        t0 = time.perf_counter()
        dev = torch.device(self.device)
        with torch.inference_mode():
            out = self.model.infer(to_normalized_tensor(np.ascontiguousarray(rgb, np.uint8), dev))
            depth = out["depth"].float().cpu().numpy().astype(np.float32)
            focal = float(out["focallength_px"])
        depth[~np.isfinite(depth)] = np.nan          # sky / infinitely far
        ms = (time.perf_counter() - t0) * 1e3
        h, w = rgb.shape[:2]
        fov = math.degrees(2 * math.atan(w / (2 * focal))) if focal > 0 else None
        return DepthResult(depth=depth, kind=self.kind, model_id=self.model_id, focal_px=focal,
                           device=self.device, ms=ms, fov_deg=fov,
                           dtype=str(self.dtype).split(".")[-1])


_LOADED: dict[str, DepthModel] = {}


def get_model(name: ModelName) -> DepthModel:
    """Process-wide loaded model (one load per name)."""
    if name not in _LOADED:
        _LOADED[name] = DepthModel.load(name)
    return _LOADED[name]


# --- per-clip, per-frame cache ----------------------------------------------------

def _frame_sha(frame: np.ndarray) -> str:
    f = np.ascontiguousarray(frame)
    return hashlib.sha256(repr((f.shape, str(f.dtype))).encode() + f.tobytes()).hexdigest()


def depth_cache_path(clip_id: str, model_name: str, t: int,
                     cache_root: Path | None = None) -> Path:
    root = Path(cache_root) if cache_root is not None else DEPTH_CACHE
    return root / clip_id.replace("/", "__") / model_name / f"{t}.npz"


def cached_depth(clip, model_name: ModelName, t: int = 0, cache_root: Path | None = None,
                 model=None) -> DepthResult:
    """Model ``model_name``'s depth for ``clip`` frame ``t``, cached on disk.

    Cache: ``<cache_root>/<clip id, "/"→"__">/<model>/<t>.npz`` (default root
    ``data/cache/depth``). The key is clip + model + frame only: Depth Pro's depth
    is linear in focal, so other focals are handled by ``match_depth_to_K``. The
    frame's sha256 is stored; a cached entry for a different frame is recomputed
    (with a warning). ``model`` (anything with ``.name`` and ``.predict``)
    overrides the process-wide loaded model.
    """
    if model is not None and model.name != model_name:
        raise ValueError(f"model {model.name!r} passed for model_name {model_name!r}")
    frame = clip.frame(t)
    sha = _frame_sha(frame)
    path = depth_cache_path(clip.id, model_name, t, cache_root)
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("frame_sha256") == sha:
                meta.pop("frame_sha256")
                result = DepthResult(depth=z["depth"].astype(np.float32), **meta)
                result.cache_hit = True
                return result
        log.warning("%s frame %d changed since %s was cached; recomputing", clip.id, t, path)
    r = (model or get_model(model_name)).predict(frame)
    r.cache_hit = False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, depth=r.depth.astype(np.float32),
                        meta=json.dumps({**r.meta(), "frame_sha256": sha}))
    tmp.replace(path)
    log.info("%s frame %d: %s depth (%s) on %s in %.0f ms -> %s", clip.id, t, r.model_id,
             r.kind, r.device, r.ms, path)
    return r


# --- per-frame depth in frame-0 Depth Pro units (spec §8.4) ------------------------

FRAME_DEPTH_SOURCES = ("dav2_rel_small", "dav2_metric")
DEFERRED_FRAME_DEPTH_SOURCES = ("vda_stream_rel", "vda_stream_metric")
ALIGN_REF_MODEL: ModelName = "depthpro"
ALIGN_ERODE_PX = 5    # as masked_cloud's default and the pre-pass exports


def align_cache_path(clip_id: str, source: str, align_root: Path | None = None) -> Path:
    """``<align_root>/<clip id, "/"→"__">/<source>.json`` (default ``data/cache/depth_align``)."""
    root = Path(align_root) if align_root is not None else DEPTH_ALIGN_CACHE
    return root / clip_id.replace("/", "__") / f"{source}.json"


def _check_frame_source(source: str) -> None:
    if source in DEFERRED_FRAME_DEPTH_SOURCES:
        raise NotImplementedError(
            f"per-frame depth source {source!r} (Video Depth Anything streaming) is deferred "
            "(ruling Q20): spec §8.4 compares it only if depth jitter limits performance, "
            "decided from Experiment 4's depth-source rows")
    if source not in FRAME_DEPTH_SOURCES:
        raise ValueError(f"unknown per-frame depth source {source!r}; expected one of "
                         f"{FRAME_DEPTH_SOURCES} (Depth Pro is the frame-0 reference only)")


def _eroded(mask: np.ndarray, px: int) -> np.ndarray:
    import cv2
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.erode(np.asarray(mask, np.uint8), k).astype(bool)


def _fit_alignment(clip, source: str, model_name: str, mask0: np.ndarray,
                   cache_root: Path | None) -> dict:
    """Fit ``model_name``'s frame-0 depth to frame-0 Depth Pro (raw, its own focal)."""
    ref = cached_depth(clip, ALIGN_REF_MODEL, 0, cache_root)
    fast = cached_depth(clip, model_name, 0, cache_root)
    if ref.focal_px is None:
        raise ValueError(f"{clip.id}: frame-0 {ALIGN_REF_MODEL} depth has no focal length")
    m = _eroded(mask0, ALIGN_ERODE_PX)
    n = int((m & np.isfinite(fast.depth) & np.isfinite(ref.depth) & (ref.depth > 0)).sum())
    try:
        if fast.kind == "relative_inverse":
            a, b = fit_inverse_affine(fast.depth, ref.depth, m)
            fit = {"method": "inverse_affine", "a": a, "b": b, "scale_only": b == 0.0}
        else:
            fit = {"method": "scale", "a": fit_scale(fast.depth, ref.depth, m), "b": 0.0,
                   "scale_only": True}
    except ValueError as e:
        raise ValueError(f"{clip.id}: {source} frame-0 alignment to {ALIGN_REF_MODEL} failed on "
                         f"the mask eroded {ALIGN_ERODE_PX} px ({n} valid pixels): {e}") from e
    if not (math.isfinite(fit["a"]) and math.isfinite(fit["b"])):
        raise ValueError(f"{clip.id}: {source} frame-0 alignment gave non-finite {fit}")
    log.info("%s %s frame-0 alignment to %s: %s a=%.6g b=%.6g%s on %d px", clip.id, source,
             ALIGN_REF_MODEL, fit["method"], fit["a"], fit["b"],
             " (scale-only fallback)" if fit["method"] == "inverse_affine" and fit["scale_only"]
             else "", n)
    return {**fit, "n_pixels": n, "erode_px": ALIGN_ERODE_PX,
            "ref_focal_px": float(ref.focal_px), "ref_model_id": ref.model_id,
            "model_id": fast.model_id}


def frame_alignment(clip, source: str, mask0: np.ndarray, cache_root: Path | None = None,
                    align_root: Path | None = None) -> dict:
    """The frame-0 fit for ``source`` on ``mask0`` (cached; fitted on first use).

    The file holds one entry per frame-0 mask (keyed by its sha256), so runs with
    different mask sources share it; an entry for a changed frame 0 is refitted.
    """
    _check_frame_source(source)
    model_name = resolve_depth_model(clip, source)
    mask0 = np.asarray(mask0, bool)
    frame0_sha = _frame_sha(clip.frame(0))
    mask_sha = hashlib.sha256(repr(mask0.shape).encode() + np.packbits(mask0).tobytes()).hexdigest()
    path = align_cache_path(clip.id, source, align_root)
    saved = json.loads(path.read_text()) if path.exists() else {}
    fits = saved.get("fits", {}) if saved.get("model") == model_name else {}
    entry = fits.get(mask_sha)
    if entry is not None and entry.get("frame_sha256") == frame0_sha:
        return entry
    if entry is not None:
        log.warning("%s frame 0 changed since %s was fitted; refitting", clip.id, path)
    entry = {**_fit_alignment(clip, source, model_name, mask0, cache_root),
             "frame_sha256": frame0_sha}
    fits[mask_sha] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps({"clip_id": clip.id, "source": source, "model": model_name,
                               "ref_model": ALIGN_REF_MODEL, "fits": fits}, indent=2))
    tmp.replace(path)
    return entry


def frame_depth(clip, source: str, t: int, K: Intrinsics, *, mask0: np.ndarray,
                cache_root: Path | None = None, align_root: Path | None = None) -> DepthResult:
    """``source``'s depth for frame ``t`` in frame-0 Depth Pro units, rescaled to ``K``.

    ``source`` is ``dav2_rel_small`` (``fit_inverse_affine``, then
    ``apply_inverse_affine``) or ``dav2_metric`` (``fit_scale``; indoor or outdoor
    checkpoint by scene type). The fit is made once, against ``cached_depth(clip,
    "depthpro", 0)`` on ``mask0`` (the run's frame-0 input mask) eroded
    ``ALIGN_ERODE_PX``, and cached (``frame_alignment``). The aligned depth assumes
    Depth Pro's frame-0 focal and is rescaled by ``K.fx / f_depthpro``. Per-frame model
    output goes through ``cached_depth``. Pixels without a finite positive depth are
    NaN. ``ms`` is the model's inference time for frame ``t``. The Video Depth Anything
    sources raise ``NotImplementedError`` (deferred, ruling Q20).
    """
    _check_frame_inputs(clip, source, K, mask0)
    fit = frame_alignment(clip, source, mask0, cache_root, align_root)
    return _aligned_depth(clip, source, t, K, fit, cache_root)


def _check_frame_inputs(clip, source: str, K: Intrinsics, mask0: np.ndarray) -> None:
    _check_frame_source(source)
    h, w = clip.frame(0).shape[:2]
    if (K.height, K.width) != (h, w):
        raise ValueError(f"{clip.id}: K is {K.width}x{K.height} but frames are {w}x{h}")
    if np.shape(mask0) != (h, w):
        raise ValueError(f"{clip.id}: frame-0 mask is {np.shape(mask0)} but frames are {(h, w)}")


def _aligned_depth(clip, source: str, t: int, K: Intrinsics, fit: dict,
                   cache_root: Path | None) -> DepthResult:
    """Frame ``t``'s model depth mapped by an already-loaded frame-0 ``fit`` (no frame-0 access)."""
    r = cached_depth(clip, resolve_depth_model(clip, source), t, cache_root)
    with np.errstate(invalid="ignore", over="ignore"):
        if fit["method"] == "inverse_affine":
            z = apply_inverse_affine(r.depth, fit["a"], fit["b"])
        else:
            z = np.asarray(r.depth, float) * fit["a"]
        z = np.where(np.isfinite(z) & (z > 0), z, np.nan)
    depth = rescale_depth_to_focal(z.astype(np.float32), fit["ref_focal_px"], K.fx)
    how = (f"inverse_affine a={fit['a']:.6g} b={fit['b']:.6g}"
           + (" (scale-only fallback)" if fit["scale_only"] else "")
           if fit["method"] == "inverse_affine" else f"scale a={fit['a']:.6g}")
    note = (f"{source} aligned to frame-0 {ALIGN_REF_MODEL} units by {how} on the frame-0 mask "
            f"eroded {fit['erode_px']} px; rescaled ×f_run/f_model = "
            f"{K.fx:g}/{fit['ref_focal_px']:g} (K source {K.source})")
    return DepthResult(depth=depth, kind="metric_Z", model_id=r.model_id, focal_px=float(K.fx),
                       device=r.device, ms=r.ms, dtype=r.dtype, note=note,
                       cache_hit=r.cache_hit)


@dataclass(frozen=True)
class _FramesView:
    """What per-frame depth needs from a clip: its id, frames and scene type. No ground truth."""
    id: str
    frames: object
    meta: dict

    def frame(self, t: int) -> np.ndarray:
        return self.frames[t]


class FrameDepthProvider:
    """Non-privileged per-frame depth for one run: ``provider(source, t) -> DepthResult``.

    The runner builds it (``InitData.frame_depth``) from the clip's frames, the run's
    frame-0 input mask and ``K``; it keeps no reference to the clip, so ground truth
    (depth, mesh, pose, landmarks, scoring masks) is not reachable through it. Per-frame
    ground-truth depth stays a control (``controls["gt_depth_frames"]``).

    The first call for a source does what ``frame_depth`` does (size checks, then the
    frame-0 fit loaded or made by ``frame_alignment``) and memoises the fit; later calls
    for that source skip frame 0 and the JSON, so per-frame timing covers frame ``t`` only.
    """

    def __init__(self, clip, mask0: np.ndarray, K: Intrinsics,
                 cache_root: Path | None = None, align_root: Path | None = None):
        self._clip = _FramesView(clip.id, clip.frames,
                                 {"scene_type": clip.meta.get("scene_type")})
        self._mask0 = np.array(mask0, bool)
        self.K = K
        self._cache_root, self._align_root = cache_root, align_root
        self._fits: dict[str, dict] = {}

    def __call__(self, source: str, t: int) -> DepthResult:
        fit = self._fits.get(source)
        if fit is None:
            _check_frame_inputs(self._clip, source, self.K, self._mask0)
            fit = frame_alignment(self._clip, source, self._mask0, self._cache_root,
                                  self._align_root)
            self._fits[source] = fit
        return _aligned_depth(self._clip, source, t, self.K, fit, self._cache_root)
