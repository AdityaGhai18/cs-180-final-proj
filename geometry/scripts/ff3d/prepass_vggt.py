"""VGGT chunked pre-pass for Experiment 9 (spec 8.9, Task G2). Runs in the VGGT environment.

This script runs under ``geometry/data/envs/vggt/.venv`` (Python 3.11, torch 2.3.1) and never
imports ``wrap3d``. Its inputs come from ``scripts/ff3d/export_exp9.py`` (main environment); its
output is the pre-pass cache format of ``wrap3d/prepass.py`` (scripts/envs/README.md). The jobs
file, cache writing, error records and cache-currency check are G1's
(``scripts/ff3d/prepass_cut3r.py``, imported from this directory: standard library and NumPy only
at module level). Usage from ``geometry/``::

    PY=data/envs/vggt/.venv/bin/python
    $PY scripts/ff3d/prepass_vggt.py --exp9                # full + masked@<source> (ruling Q51)
    $PY scripts/ff3d/prepass_vggt.py --exp9 --clips kubric/movi_e_2343 --modes full
    $PY scripts/ff3d/prepass_vggt.py --smoke --clips asymmetric_turntable_seed1 \\
        --modes full --max-frames 10 --cache-root /tmp/vggt_smoke

VGGT (``facebook/VGGT-1B``, CC BY-NC 4.0) is an offline model: it sees a whole chunk of frames
at once. A clip is cut into windows of ``--chunk-size`` frames (24) overlapping by ``--overlap``
(4); each chunk's poses are in that chunk's own world (its first frame's camera) and scale. This
script stores each chunk's raw outputs per frame, for every chunk containing the frame; chaining
the chunks into the frame-0 camera's world happens in the main environment
(``wrap3d.ff3d_align.load_cam2world``, ruling Q10).

Precision: MPS float16. torch 2.3.1 has no MPS autocast, so the aggregator is cast to float16
and the camera and depth heads stay float32 on float32 tokens: by hand, the repository's CUDA
recipe (aggregator under autocast, heads under ``autocast(enabled=False)``). Global attention
over 24 frames is ~25-33k tokens; the full attention matrix (16 heads) would need 20-35 GB, so
attention is computed in query blocks (exact: softmax is per query row) unless ``--attention
sdpa``. VGGT is "not runnable" only if the model load or the device check (one synthetic chunk
at the largest input, 518x518, at size 24 and, on out-of-memory, 12) fails: that goes to
``<root>/ff3d/vggt/_runnable.json``. A job that runs out of memory at its chunk size is rebuilt
once at 12. Any other error fails only its job, as in G1.

Cache: ``<cache root>/ff3d/vggt/<clip id "/" -> "__">/<variant>/``: ``meta.json`` (``label``
"offline reference", ``chunking`` {size, overlap} actually used, ``chunking_requested``,
``chunks`` [{index, start, end, ms, n_new, peak_mem_mb}]), ``frames/{t:06d}.npz`` and
``timing.json``, flushed after every chunk's frames. Keys per frame (K = chunks containing it,
ascending): ``chunk_ids`` (K,), ``cam2world_in_chunk`` (K,4,4), ``intrinsic_in_chunk`` (K,3,3)
at the model input size, ``depth_median_in_chunk`` (K,). Frame 0 also ``depth`` and ``conf``
(H,W) at the original frame size (NaN outside the model's view) and ``depth_model``,
``conf_model`` at the model input size. A frame's ``ms`` is its first chunk's time divided by that
chunk's new frames (frames not in the previous chunk), so the per-frame times sum to the compute.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Read before anything imports torch (see prepass_cut3r.py); never set here.
MPS_FALLBACK_ENV = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
MPS_FALLBACK_ENABLED = MPS_FALLBACK_ENV == "1"
TORCH_IMPORTED_BEFORE_SCRIPT = "torch" in sys.modules

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepass_cut3r as g1  # noqa: E402  (G1's cache/jobs helpers; stdlib + NumPy at import)

GEOMETRY = Path(__file__).resolve().parents[2]
ENV_DIR = GEOMETRY / "data" / "envs" / "vggt"
REPO_DIR = ENV_DIR / "src"
EXPECTED_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"
WEIGHTS_REPO = "facebook/VGGT-1B"
WEIGHTS_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"
WEIGHTS_FILE = "model.safetensors"
WEIGHTS_LICENSE = "CC BY-NC 4.0 (non-commercial)"
CACHE_ROOT = GEOMETRY / "data" / "cache"
JOBS_FILE = GEOMETRY / "data" / "exports" / "ff3d_exp9_jobs.json"
MODEL_KEY = "ff3d/vggt"
LABEL = "offline reference"
MODES = ("full", "masked", "masked_blur")
DEFAULT_MODES = ("full", "masked")       # ruling Q51: masked_blur skipped for speed
TARGET = 518                             # load_and_preprocess_images: width -> 518
PATCH = 14
CHUNK_SIZE, OVERLAP, FALLBACK_CHUNK = 24, 4, 12
ATTN_BLOCK_ELEMS = 2 ** 29               # query-block budget: B x heads x block x keys elements
FORMAT_VERSION = 1
RUNNABLE_NAME, ERROR_NAME = g1.RUNNABLE_NAME, g1.ERROR_NAME
RUNTIME_PATCHES = [
    "weights loaded from the local Hugging Face cache only (HF_HUB_OFFLINE=1, revision pinned) "
    "into vggt.models.vggt.VGGT() with load_state_dict(strict=True) instead of from_pretrained; "
    "the point and track heads are then deleted (unused: world points and tracks are not stored)",
    "forward reimplemented as VGGT.forward without the point and track heads: aggregator, then "
    "camera_head and depth_head. torch 2.3.1 has no MPS autocast, so for --dtype float16 the "
    "aggregator is cast to float16 and the heads stay float32 on float32 tokens (the CUDA recipe "
    "of the repository: aggregator under autocast, heads under autocast(enabled=False))",
    "--attention chunked: vggt.layers.attention.F is replaced by a proxy whose "
    "scaled_dot_product_attention splits the queries into blocks when the attention matrix would "
    "exceed the budget (exact: softmax is per query row); bounds memory for global attention",
    "DinoVisionTransformer.interpolate_pos_encoding runs on the CPU (float32, as the original "
    "computes it) for MPS inputs and is cached per input shape: torch 2.3.1 has no MPS kernel for "
    "the antialiased bicubic upsample it uses for a non-square patch grid "
    "('aten::_upsample_bicubic2d_aa.out' not implemented); PYTORCH_ENABLE_MPS_FALLBACK stays off",
]


# --- chunk plan and input geometry (pure; tested from the main environment) --------------------

def chunk_windows(n: int, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[tuple[int, int]]:
    """``[start, end)`` windows of ``size`` frames, each starting ``overlap`` frames before the
    previous one ends; the last may be shorter (it still holds ``overlap`` + 1 frames or more)."""
    if n < 1:
        raise ValueError("no frames")
    if not 0 <= overlap < size:
        raise ValueError(f"need 0 <= overlap < size, got overlap {overlap}, size {size}")
    out, s = [], 0
    while True:
        e = min(s + size, n)
        out.append((s, e))
        if e == n:
            return out
        s = e - overlap


def input_geometry(width: int, height: int) -> dict:
    """VGGT's ``load_and_preprocess_images(mode="crop")`` for a ``width`` x ``height`` frame.

    Width -> 518, height -> ``round(height * 518 / width / 14) * 14`` (an anisotropic resize by at
    most half a patch), then a centre crop to 518 rows if taller. 640x480 -> 518x392, 854x480 ->
    518x294, 256x256 -> 518x518: the model sees the whole landscape or square frame. The dict has
    the keys G1's ``resample_to_original`` / ``view_mask`` read (``orig_size``, ``model_size``,
    ``scale_xy``, ``offset_xy``).
    """
    new_w = TARGET
    new_h = round(height * (new_w / width) / PATCH) * PATCH
    crop_y = (new_h - TARGET) // 2 if new_h > TARGET else 0
    return {"orig_size": [int(width), int(height)], "resized_size": [new_w, new_h],
            "model_size": [new_w, min(new_h, TARGET)], "crop_y_resized": crop_y,
            "scale_xy": [new_w / width, new_h / height], "offset_xy": [0.0, float(crop_y)],
            "preprocess": "vggt.utils.load_fn.load_and_preprocess_images(mode='crop')"}


def frame_geometry(path: Path) -> dict:
    import PIL.Image
    with PIL.Image.open(path) as im:
        return input_geometry(*im.size)


def depth_median_confident(depth: np.ndarray, conf: np.ndarray) -> float:
    """Median depth over the pixels whose confidence is at least the frame's median confidence."""
    d, c = np.asarray(depth, np.float64).ravel(), np.asarray(conf, np.float64).ravel()
    ok = np.isfinite(d) & np.isfinite(c)
    if not ok.any():
        return float("nan")
    d, c = d[ok], c[ok]
    return float(np.median(d[c >= np.median(c)]))


def extrinsic_to_cam2world(extrinsic: np.ndarray) -> np.ndarray:
    """VGGT's camera-from-world ``[R | t]`` (S,3,4) -> camera-to-world (S,4,4), float64."""
    E = np.asarray(extrinsic, np.float64)
    out = np.tile(np.eye(4), (len(E), 1, 1))
    R, t = E[:, :3, :3], E[:, :3, 3]
    out[:, :3, :3] = np.transpose(R, (0, 2, 1))
    out[:, :3, 3] = -np.einsum("sji,sj->si", R, t)
    return out


class FrameRecords:
    """Per-frame lists over the chunks containing each frame, in chunk order."""

    KEYS = ("chunk_ids", "cam2world_in_chunk", "intrinsic_in_chunk", "depth_median_in_chunk")

    def __init__(self):
        self.rows: dict[int, dict[str, list]] = {}
        self.extra: dict[int, dict[str, np.ndarray]] = {}

    def add(self, t: int, chunk: int, cam2world, intrinsic, depth_median: float) -> None:
        r = self.rows.setdefault(t, {k: [] for k in self.KEYS})
        if r["chunk_ids"] and r["chunk_ids"][-1] >= chunk:
            raise ValueError(f"frame {t}: chunk {chunk} after {r['chunk_ids'][-1]}")
        r["chunk_ids"].append(chunk)
        r["cam2world_in_chunk"].append(np.asarray(cam2world, np.float32))
        r["intrinsic_in_chunk"].append(np.asarray(intrinsic, np.float32))
        r["depth_median_in_chunk"].append(float(depth_median))

    def arrays(self, t: int) -> dict[str, np.ndarray]:
        r = self.rows[t]
        return {"chunk_ids": np.asarray(r["chunk_ids"], np.int32),
                "cam2world_in_chunk": np.stack(r["cam2world_in_chunk"]),
                "intrinsic_in_chunk": np.stack(r["intrinsic_in_chunk"]),
                "depth_median_in_chunk": np.asarray(r["depth_median_in_chunk"], np.float32),
                **self.extra.get(t, {})}

    def forget_before(self, t: int) -> None:
        for k in [k for k in self.rows if k < t]:
            del self.rows[k]
            self.extra.pop(k, None)


def is_oom(exc: BaseException) -> bool:
    return isinstance(exc, (RuntimeError, MemoryError)) and "out of memory" in str(exc).lower()


class ChunkOOM(RuntimeError):
    """A chunk ran out of memory: the job may be retried with smaller chunks."""


def mps_fallback_state() -> dict:
    return {"mps_fallback_enabled": MPS_FALLBACK_ENABLED,
            "pytorch_enable_mps_fallback_env": MPS_FALLBACK_ENV,
            "torch_imported_before_script": TORCH_IMPORTED_BEFORE_SCRIPT}


# --- attention patch ---------------------------------------------------------------------------

def sdpa_query_blocks(q, k, v, block_elems: int = ATTN_BLOCK_ELEMS, dropout_p: float = 0.0,
                      **kw):
    """``F.scaled_dot_product_attention`` over blocks of queries; one call when it fits."""
    import torch.nn.functional as F
    if dropout_p or kw:
        raise ValueError("query-blocked attention supports inference only (no mask, no dropout)")
    lead = int(np.prod(q.shape[:-2])) if q.dim() > 2 else 1
    n_q, n_k = q.shape[-2], k.shape[-2]
    block = max(1, block_elems // max(1, lead * n_k))
    if block >= n_q:
        return F.scaled_dot_product_attention(q, k, v)
    import torch
    return torch.cat([F.scaled_dot_product_attention(q[..., i:i + block, :], k, v)
                      for i in range(0, n_q, block)], dim=-2)


class _BlockedF:
    """Stands in for ``torch.nn.functional`` inside ``vggt.layers.attention``."""

    def __init__(self, block_elems: int):
        import torch.nn.functional as F
        self._F, self.block_elems = F, block_elems

    def __getattr__(self, name):
        return getattr(self._F, name)

    def scaled_dot_product_attention(self, q, k, v, dropout_p=0.0, **kw):
        return sdpa_query_blocks(q, k, v, self.block_elems, dropout_p, **kw)


def patch_pos_encoding(vt_cls) -> None:
    """RUNTIME_PATCHES[3]: ``interpolate_pos_encoding`` computed on the CPU for MPS inputs."""
    import types

    import torch
    orig = vt_cls.interpolate_pos_encoding
    if getattr(orig, "_g2_cpu", False):
        return

    def interpolate_pos_encoding(self, x, w, h):
        if x.device.type != "mps":
            return orig(self, x, w, h)
        cache = self.__dict__.setdefault("_g2_pos_cache", {})
        key = (int(x.shape[1]), int(x.shape[-1]), int(w), int(h), x.dtype)
        if key not in cache:
            shim = types.SimpleNamespace(
                pos_embed=self.pos_embed.detach().cpu(), patch_size=self.patch_size,
                interpolate_offset=self.interpolate_offset,
                interpolate_antialias=self.interpolate_antialias)
            stub = torch.empty((1, x.shape[1], x.shape[-1]), dtype=x.dtype)
            cache[key] = orig(shim, stub, w, h).to(x.device)
        return cache[key]

    interpolate_pos_encoding._g2_cpu = True
    vt_cls.interpolate_pos_encoding = interpolate_pos_encoding


# --- model -------------------------------------------------------------------------------------

def weights_path() -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILE, revision=WEIGHTS_REVISION,
                                local_files_only=True))


def _sync(device: str) -> None:
    import torch
    if device == "mps":
        torch.mps.synchronize()


def _mps_mb() -> dict:
    import torch
    return {"driver": torch.mps.driver_allocated_memory() / 2 ** 20,
            "current": torch.mps.current_allocated_memory() / 2 ** 20}


def _rss_peak_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 20 if sys.platform == "darwin" else r / 2 ** 10     # bytes vs KiB


class Runner:
    def __init__(self, device: str, dtype: str = "float16", attention: str = "chunked",
                 chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP,
                 block_elems: int = ATTN_BLOCK_ELEMS):
        # Local Hugging Face cache only (read when huggingface_hub is imported, just below):
        # nothing is downloaded. Set here, not at import, so importing this module has no effect.
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from safetensors.torch import load_file
        if str(REPO_DIR) not in sys.path:
            sys.path.insert(0, str(REPO_DIR))
        import vggt.layers.attention as attn_mod
        import vggt.layers.vision_transformer as vt_mod
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        if attention == "chunked":
            attn_mod.F = _BlockedF(block_elems)                  # RUNTIME_PATCHES[2]
        patch_pos_encoding(vt_mod.DinoVisionTransformer)         # RUNTIME_PATCHES[3]
        self.device, self.dtype_name, self.attention = device, dtype, attention
        self.chunk_size, self.overlap = chunk_size, overlap
        self.load_images, self.pose_to_extri = load_and_preprocess_images, pose_encoding_to_extri_intri
        self.agg_dtype = {"float16": torch.float16, "float32": torch.float32}[dtype]
        t0 = time.perf_counter()
        wpath = weights_path()
        model = VGGT()
        state = load_file(str(wpath))
        model.load_state_dict(state, strict=True)                # RUNTIME_PATCHES[0]
        del state
        model.point_head, model.track_head = None, None
        model.aggregator.to(self.agg_dtype)
        self.model = model.to(device).eval()
        self.load_s = time.perf_counter() - t0
        self.warm: set[tuple] = set()
        self.fallback_seen: set[str] = set()
        self.provenance = {
            "commit": g1._git_commit(REPO_DIR), "weights": WEIGHTS_REPO,
            "weights_revision": WEIGHTS_REVISION, "weights_file": WEIGHTS_FILE,
            "weights_bytes": wpath.stat().st_size, "weights_sha256_16": g1._sha256_prefix(wpath),
            "weights_license": WEIGHTS_LICENSE,
            "python_version": platform.python_version(), "torch_version": torch.__version__,
            "numpy_version": np.__version__, "device": device, "dtype": dtype,
            "dtype_detail": ("aggregator float16, camera/depth heads float32" if dtype == "float16"
                             else "float32 throughout"),
            "attention": attention,
            "attention_block_elems": block_elems if attention == "chunked" else None,
            **mps_fallback_state(), "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
            "pytorch_mps_high_watermark_ratio": os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO"),
            "runtime_patches": RUNTIME_PATCHES, "format_version": FORMAT_VERSION,
        }

    # one chunk ------------------------------------------------------------------------------
    def forward(self, images) -> dict:
        """VGGT on (S,3,H,W) float32 images in [0,1] on the device; NumPy outputs."""
        import torch
        m = self.model
        S, _, H, W = images.shape
        with torch.no_grad():
            tokens, psi = m.aggregator(images.to(self.agg_dtype)[None])
            tokens = [None if x is None else x.float() for x in tokens]
            pose_enc = m.camera_head(tokens)[-1]
            depth, conf = m.depth_head(tokens, images=images[None], patch_start_idx=psi)
            extr, intr = self.pose_to_extri(pose_enc, (H, W))
            del tokens
        _sync(self.device)
        out = {"extrinsic": extr[0].float().cpu().numpy(), "intrinsic": intr[0].float().cpu().numpy(),
               "depth": depth[0, ..., 0].float().cpu().numpy(), "conf": conf[0].float().cpu().numpy()}
        if not all(np.isfinite(out[k]).all() for k in ("extrinsic", "intrinsic")):
            raise FloatingPointError("non-finite camera output")
        return out

    def infer_paths(self, paths: list[Path]) -> tuple[dict, float]:
        """Timed: PNG read + VGGT's resize, upload, forward, readback (after synchronize)."""
        t0 = time.perf_counter()
        images = self.load_images([str(p) for p in paths], mode="crop").to(self.device)
        out = self.forward(images)
        return out, (time.perf_counter() - t0) * 1000.0

    def smoke_check(self, sizes=None) -> dict:
        """Device check on synthetic 518x518 chunks (the largest input, Kubric): the first chunk
        size in ``sizes`` that runs is used for every job. Out of memory at all of them, or any
        other error, makes VGGT not runnable (the caller records it)."""
        import torch
        sizes = sizes or sorted({self.chunk_size, min(self.chunk_size, FALLBACK_CHUNK)},
                                reverse=True)
        rng = np.random.default_rng(0)
        tried = []
        for s in sizes:
            imgs = torch.from_numpy(rng.uniform(0, 1, (s, 3, TARGET, TARGET)).astype(np.float32))
            try:
                if self.device == "mps":
                    torch.mps.empty_cache()
                t0 = time.perf_counter()
                self.forward(imgs.to(self.device))
                ms = (time.perf_counter() - t0) * 1000.0
                mem = _mps_mb() if self.device == "mps" else {}
                tried.append({"chunk_size": s, "ok": True, "ms_incl_first_compile": ms,
                              "mps_driver_mb": mem.get("driver")})
                self.chunk_size = s
                self.warm.add((s, TARGET, TARGET))           # same kernels as a Kubric chunk
                return {"device_check": tried, "chunk_size_runnable": s}
            except Exception as e:  # noqa: BLE001
                if not is_oom(e):
                    raise
                tried.append({"chunk_size": s, "ok": False, "error": f"{type(e).__name__}: {e}"})
                if self.device == "mps":
                    torch.mps.empty_cache()
        raise ChunkOOM(f"out of memory at every chunk size {sizes}: {tried}")

    # one job --------------------------------------------------------------------------------
    def run(self, frames: list[Path], out: Path, meta: dict, geom: dict, chunk_size: int,
            log=print) -> dict:
        import torch
        windows = chunk_windows(len(frames), chunk_size, self.overlap)
        writer = g1.CacheWriter(out, {
            **meta, "model": MODEL_KEY, **self.provenance, "runnable": True, "streaming": False,
            "n_frames_expected": len(frames), "label": LABEL,
            "chunking": {"size": chunk_size, "overlap": self.overlap},
            "chunk_windows": [list(w) for w in windows],
            "model_input_size": geom["model_size"], "input_geometry": geom,
            "model_view_box_orig": g1.view_box_original(geom),
            "pose_convention": "cam2world_in_chunk: camera-to-world in that chunk's world (VGGT's "
                               "first-frame camera of the chunk), OpenCV axes, the chunk's own "
                               "scale; chain with wrap3d.ff3d_align.load_cam2world",
            "depth_resample": "frame-0 depth and conf: bilinear from the model input to the "
                              "original size through VGGT's resize (+ crop), pixel centres "
                              "aligned; NaN where the original pixel maps outside the input",
            "timing_scope": "per chunk: PNG read + VGGT's resize/normalise + upload + aggregator + "
                            "camera and depth heads + readback, ending after "
                            "torch.mps.synchronize(); a frame's ms = its first chunk's ms / that "
                            "chunk's new frames. Excludes resampling, medians, npz writes. An "
                            "untimed warm-up runs once per process per chunk shape",
            "host": platform.node(), "platform": platform.platform(),
            "started": datetime.now(timezone.utc).isoformat(), "finished": False})
        records = FrameRecords()
        rows: list[dict] = []
        peak = 0.0
        written: set[int] = set()
        if self.device == "mps":
            torch.mps.empty_cache()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                warnings.filterwarnings("ignore", category=FutureWarning)
                for c, (s, e) in enumerate(windows):
                    paths = frames[s:e]
                    shape = (e - s, *geom["model_size"])
                    warmed = shape in self.warm
                    try:
                        if not warmed:
                            self.infer_paths(paths)              # untimed warm-up, discarded
                            self.warm.add(shape)
                        res, ms = self.infer_paths(paths)
                    except Exception as ex:  # noqa: BLE001
                        if is_oom(ex):
                            raise ChunkOOM(f"chunk {c} ({e - s} frames): {ex}") from ex
                        raise
                    h2, w2 = res["depth"].shape[1:]
                    if [w2, h2] != geom["model_size"]:
                        raise ValueError(f"model input {w2}x{h2} differs from {geom['model_size']}")
                    mem = _mps_mb() if self.device == "mps" else {"driver": _rss_peak_mb()}
                    peak = max(peak, mem["driver"])
                    if self.device == "mps":
                        torch.mps.empty_cache()
                    c2w = extrinsic_to_cam2world(res["extrinsic"])
                    new = [t for t in range(s, e) if t not in written]
                    for i, t in enumerate(range(s, e)):
                        records.add(t, c, c2w[i], res["intrinsic"][i],
                                    depth_median_confident(res["depth"][i], res["conf"][i]))
                        if t == 0:
                            d0, k0 = res["depth"][0], res["conf"][0]
                            records.extra[0] = {
                                "depth": g1.resample_to_original(d0, geom),
                                "conf": g1.resample_to_original(k0, geom),
                                "depth_model": d0.astype(np.float32),
                                "conf_model": k0.astype(np.float32)}
                            writer.update_meta(frame0_pose_deviation=g1.pose_deviation(c2w[0]),
                                               frame0_depth_model_range=[float(d0.min()),
                                                                         float(d0.max())])
                        ms_t = ms / len(new) if t in new else writer.ms[t]
                        writer.write_frame(t, ms_t, peak, **records.arrays(t))
                        written.add(t)
                    if c + 1 < len(windows):
                        records.forget_before(windows[c + 1][0])
                    rows.append({"index": c, "start": s, "end": e, "n_frames": e - s,
                                 "n_new": len(new), "ms": ms, "ms_per_new_frame": ms / len(new),
                                 "warm_before": warmed, "mps_driver_mb": mem["driver"],
                                 "mps_current_mb": mem.get("current")})
                    writer.update_meta(chunks=rows)
                    log(f"  chunk {c} [{s},{e}) {ms:8.0f} ms ({ms / len(new):6.1f} ms/new frame)"
                        f"  driver {mem['driver']:7.0f} MB")
            fallback = sorted({str(w.message) for w in caught if "fallback" in str(w.message).lower()})
            self.fallback_seen.update(fallback)
        except Exception as e:  # noqa: BLE001 - recorded in the cache, the sweep goes on
            writer.update_meta(error=f"{type(e).__name__}: {e}", error_stage="run",
                               traceback=traceback.format_exc(), chunks=rows,
                               out_of_memory=isinstance(e, ChunkOOM))
            raise
        ms = [m for m in writer.ms if m is not None]
        summary = {"n_frames_written": len(ms), "ms_median": float(np.median(ms)),
                   "ms_mean": float(np.mean(ms)), "ms_p95": float(np.percentile(ms, 95)),
                   "ms_total": float(np.sum(ms)), "n_chunks": len(windows),
                   "peak_mem_mb": peak,
                   "peak_mem_kind": "mps_driver_allocated" if self.device == "mps"
                   else "process_rss_lifetime",
                   "peak_rss_mb_process_lifetime": _rss_peak_mb()}
        writer.update_meta(**summary, mps_fallback_warnings=fallback,
                           mps_fallback_warnings_process=sorted(self.fallback_seen),
                           finished=datetime.now(timezone.utc).isoformat())
        return summary


# --- jobs ------------------------------------------------------------------------------------

def cache_dir(clip_id: str, variant: str, root: Path = CACHE_ROOT) -> Path:
    return Path(root) / MODEL_KEY / clip_id.replace("/", "__") / variant


def write_runnable(root: Path, record: dict) -> Path:
    """``<root>/ff3d/vggt/_runnable.json`` (model load + device check), apart from every cache."""
    path = Path(root) / MODEL_KEY / RUNNABLE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    g1.write_json(path, {"model": MODEL_KEY, **record,
                         "checked": datetime.now(timezone.utc).isoformat()})
    return path


def start_runner(args) -> "Runner | None":
    base = {"device": args.device, "weights": WEIGHTS_REPO, "weights_revision": WEIGHTS_REVISION,
            "weights_license": WEIGHTS_LICENSE, "dtype": args.dtype,
            "attention": args.attention, "chunk_size_requested": args.chunk_size,
            **mps_fallback_state()}
    try:
        runner = Runner(args.device, args.dtype, args.attention, args.chunk_size, args.overlap)
        check = runner.smoke_check()
    except Exception as e:  # noqa: BLE001 - this is the "not runnable" result
        path = write_runnable(args.cache_root, {**base, "runnable": False,
                                                "error": f"{type(e).__name__}: {e}",
                                                "out_of_memory": isinstance(e, ChunkOOM),
                                                "traceback": traceback.format_exc()})
        print(f"VGGT not runnable on {args.device}: {type(e).__name__}: {e} ({path})")
        return None
    write_runnable(args.cache_root, {**base, **runner.provenance, **check, "runnable": True,
                                     "load_s": runner.load_s,
                                     "peak_rss_mb_process_lifetime": _rss_peak_mb()})
    print(f"loaded VGGT on {args.device} ({args.dtype}, attention {args.attention}) in "
          f"{runner.load_s:.1f} s; device check: chunk size {check['chunk_size_runnable']} "
          f"({check['device_check']})")
    return runner


def run_job(runner: Runner, frames, out, meta, geom, log=print) -> dict:
    """``runner.run`` at the runner's chunk size; on out-of-memory, rebuilt once at 12."""
    size = runner.chunk_size
    try:
        return runner.run(frames, out, meta, geom, size, log)
    except ChunkOOM as e:
        if size <= FALLBACK_CHUNK:
            raise
        log(f"  out of memory at chunk size {size}; rebuilding at {FALLBACK_CHUNK}")
        import torch
        if runner.device == "mps":
            torch.mps.empty_cache()
        retry = {"from_chunk_size": size, "error": str(e)}
        return runner.run(frames, out, {**meta, "oom_retry": retry}, geom, FALLBACK_CHUNK, log)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="VGGT chunked pre-pass (spec 8.9)")
    ap.add_argument("--exp9", action="store_true", help="run the jobs in the jobs file")
    ap.add_argument("--smoke", action="store_true",
                    help="label caches 'smoke'; refuses the default cache root")
    ap.add_argument("--jobs", type=Path, default=JOBS_FILE)
    ap.add_argument("--clips", nargs="*", default=None, help="clip id substrings")
    ap.add_argument("--modes", nargs="*", default=list(DEFAULT_MODES), choices=MODES)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--device", default="mps", choices=("mps", "cpu"))
    ap.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    ap.add_argument("--attention", default="chunked", choices=("chunked", "sdpa"))
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=OVERLAP)
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--force", action="store_true", help="rebuild current caches too")
    args = ap.parse_args(argv)
    if args.exp9 == args.smoke:
        ap.error("give exactly one of --exp9 or --smoke")
    if args.smoke and args.cache_root.resolve() == CACHE_ROOT.resolve():
        ap.error("--smoke refuses the default cache root; pass --cache-root")
    if args.exp9 and args.max_frames is not None:
        ap.error("--max-frames is for --smoke only (a truncated cache would look complete)")
    if not 0 <= args.overlap < args.chunk_size:
        ap.error("need 0 <= --overlap < --chunk-size")
    warnings.filterwarnings("ignore", category=FutureWarning)

    jobs = g1.select_jobs(g1.load_jobs(args.jobs), args.clips, args.modes)
    if not jobs:
        print("no jobs selected")
        return 1
    commit = g1._git_commit(REPO_DIR)
    if commit != EXPECTED_COMMIT:
        print(f"warning: VGGT repository at {commit}, expected {EXPECTED_COMMIT}")
    base = {"commit": commit, "weights": WEIGHTS_REPO, "weights_revision": WEIGHTS_REVISION,
            "device": args.device, "dtype": args.dtype, "attention": args.attention,
            "chunking_requested": {"size": args.chunk_size, "overlap": args.overlap},
            "format_version": FORMAT_VERSION, "smoke": bool(args.smoke),
            "mps_fallback_enabled": MPS_FALLBACK_ENABLED}

    runner = None
    failed: list[str] = []
    for k, job in enumerate(jobs, 1):
        tag = f"[{k}/{len(jobs)}] {job['clip_id']} {job['variant']}"
        out = cache_dir(job["clip_id"], job["variant"], args.cache_root)
        meta = {**base, "model": MODEL_KEY, "clip_id": job["clip_id"], "variant": job["variant"],
                "input_mode": job["input_mode"], "mask_source": job["mask_source"],
                "n_frames_expected": job["n_frames"]}
        try:
            frames, src = g1.job_frames(job, args.jobs.parent, args.max_frames)
            geom = frame_geometry(frames[0])
            meta.update(src, n_frames_expected=len(frames), **g1.frame0_mask_info(src, geom))
        except Exception as e:  # noqa: BLE001
            failed.append(f"{job['clip_id']} {job['variant']}")
            rec = g1.record_job_error(out, meta, "prepare", e)
            print(f"{tag}: FAILED preparing the job: {type(e).__name__}: {e} "
                  f"(existing cache: {rec['existing_cache']}, kept; see {out / ERROR_NAME})")
            continue
        expect = {**base, "clip_id": job["clip_id"], "input_mode": job["input_mode"],
                  "mask_source": job["mask_source"], "n_frames_expected": len(frames),
                  "export_manifest_sha1": src["export_manifest_sha1"], "input_geometry": geom}
        if not args.force and g1.cache_is_current(out, expect):
            note = " (cleared an earlier failed attempt's error.json)" if g1.clear_job_error(out) else ""
            print(f"{tag}: current, skipped ({out}){note}")
            continue
        print(f"{tag} ({len(frames)} frames, mask in view "
              f"{meta['frame0_mask_fraction_in_view']}) -> {out}")
        if runner is None:
            runner = start_runner(args)
            if runner is None:
                return 2
        try:
            summary = run_job(runner, frames, out, meta, geom)
        except Exception as e:  # noqa: BLE001 - Runner.run already wrote error + traceback
            failed.append(f"{job['clip_id']} {job['variant']}")
            print(f"  FAILED: {type(e).__name__}: {e}")
            meta_p = out / "meta.json"
            if not (meta_p.is_file() and json.loads(meta_p.read_text()).get("error")):
                g1.record_job_error(out, meta, "run", e)
            continue
        print(f"  done: {summary['n_chunks']} chunks, median {summary['ms_median']:.1f} ms/frame, "
              f"total {summary['ms_total'] / 1000:.1f} s, peak {summary['peak_mem_mb']:.0f} MB "
              f"({summary['peak_mem_kind']})")
    if failed:
        print(f"{len(failed)} job(s) failed: {', '.join(failed)}; each has 'error' in its "
              f"meta.json (a failed rebuild) or an {ERROR_NAME} beside a kept cache")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
