"""CUT3R streaming pre-pass for Experiment 9 (spec 8.9, Task G1). Runs in the CUT3R environment.

This script runs under ``geometry/data/envs/cut3r/.venv`` (Python 3.11) and never imports
``wrap3d``. Its inputs come from ``scripts/ff3d/export_exp9.py`` (main environment); its output
is the pre-pass cache format of ``wrap3d/prepass.py`` (scripts/envs/README.md). Usage from
``geometry/``::

    PY=data/envs/cut3r/.venv/bin/python
    $PY scripts/ff3d/prepass_cut3r.py --exp9                      # every job in the jobs file
    $PY scripts/ff3d/prepass_cut3r.py --exp9 --clips kubric/movi_e_2343
    $PY scripts/ff3d/prepass_cut3r.py --smoke --clips asymmetric_turntable_seed1 \\
        --modes full --max-frames 10 --device mps --cache-root /tmp/cut3r_smoke --check-batch

Per (clip, variant) the model streams frame by frame with persistent state (CUT3R's recurrent
state and pose memory), exactly the per-frame body of the repository's ``forward_recurrent`` /
``_forward_impl`` (``model._encode_image`` then ``model._forward_decoder_step``). A frame's
``ms`` covers reading its PNG, CUT3R's own resize/crop/normalise (``load_frame``), the encoder,
the decoder step and heads, and the pose readback, ending after ``torch.mps.synchronize()``.
One untimed warm-up frame with a throw-away state runs first (MPS kernel compilation).

Cache: ``<cache root>/ff3d/cut3r/<clip id "/" -> "__">/<variant>/`` with ``meta.json``,
``frames/{t:06d}.npz`` (``cam2world`` (4,4) float32 as CUT3R returns it; frame 0 also
``depth`` and ``conf`` (H,W) at the original frame size, NaN where the model saw nothing, and
``pts3d_self`` at the model's input resolution) and ``timing.json`` flushed after every frame.
Writes are atomic (temp file + ``os.replace``). A complete cache whose provenance matches is
skipped; anything else is rebuilt from frame 0, because streaming state cannot resume mid-clip.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import threading
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# CUT3R's heads use the deprecated torch.cuda.amp.autocast(enabled=False); harmless, noisy.
warnings.filterwarnings("ignore", category=FutureWarning, message=r".*torch\.cuda\.amp\.autocast")

GEOMETRY = Path(__file__).resolve().parents[2]
ENV_DIR = GEOMETRY / "data" / "envs" / "cut3r"
REPO_DIR = ENV_DIR / "src"
CKPT = ENV_DIR / "checkpoints" / "cut3r_512_dpt_4_64.pth"
EXPECTED_COMMIT = "8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf"
CACHE_ROOT = GEOMETRY / "data" / "cache"
JOBS_FILE = GEOMETRY / "data" / "exports" / "ff3d_exp9_jobs.json"
MODEL_KEY = "ff3d/cut3r"
SIZE = 512                  # the 512 DPT checkpoint's input long edge (demo.py --size 512)
LABEL = "pre-pass timing, no contention"
MODES = ("full", "masked", "masked_blur")
FORMAT_VERSION = 1          # bump when the cache contents change; older caches are rebuilt
RUNTIME_PATCHES = [
    "checkpoint loaded by this script (same steps as dust3r.model.load_model) with "
    "torch.load(weights_only=False): torch>=2.6 defaults to weights_only=True, which cannot "
    "unpickle the checkpoint's omegaconf 'args'",
    "croco models.pos_embed.RoPE2D.forward (the plain-PyTorch fallback used because the CUDA "
    "curope kernel is not built) replaced by _rope2d_forward: the fallback's table lookup fails "
    "on the pose token's position -1 ('index -1 is out of bounds'); the replacement computes "
    "the CUDA kernel's angle pos * F0 / base**(i/Q) directly",
    "--square-policy squash only: dust3r.utils.image.load_images_for_eval(crop=False) is "
    "reimplemented for one frame (_load_squashed) with integer sizes; the repository's version "
    "raises TypeError on square frames (PIL resize gets the float 3*halfw/4)",
]


# --- input geometry (pure; tested from the main environment) -----------------------------------

SQUARE_POLICIES = ("crop", "squash", "square")


def input_geometry(width: int, height: int, size: int = SIZE, square_policy: str = "crop") -> dict:
    """CUT3R's input resize/crop for a ``width`` x ``height`` frame, and how it maps pixels.

    Long edge -> ``size`` (``_resize_pil_image``), then the size is cut to multiples of 16 around
    the centre. A square frame becomes 4:3 (the 512 models were trained on 512x384 ... 256x512, never square):
    ``crop`` = ``load_images`` (demo.py; drops the top and bottom eighths), ``squash`` =
    ``load_images_for_eval(crop=False)`` (whole frame, resized anisotropically to 512x384, as the
    repository's video-depth evaluation does), ``square`` = ``load_images(square_ok=True)``
    (512x512, a shape the model never trained on).

    The returned ``square_policy`` is the one in effect: ``crop`` for a non-square frame.
    Model pixel of an original pixel centre u: ``x_m = (u + 0.5) * scale_x - 0.5 - offset_x``.
    """
    if square_policy not in SQUARE_POLICIES:
        raise ValueError(f"square_policy {square_policy!r}; expected {SQUARE_POLICIES}")
    s = max(width, height)
    wr, hr = (int(round(x * size / s)) for x in (width, height))
    if wr != hr:
        square_policy = "crop"          # the policy only concerns square frames
    cx, cy = wr // 2, hr // 2
    halfw, halfh = ((2 * cx) // 16) * 8, ((2 * cy) // 16) * 8
    if wr == hr and square_policy != "square":
        halfh = 3 * halfw / 4
    box = [int(round(v)) for v in (cx - halfw, cy - halfh, cx + halfw, cy + halfh)]  # PIL crop
    model = [box[2] - box[0], box[3] - box[1]]
    if square_policy == "squash":       # resize the whole frame to the model size, no crop
        scale, offset = [model[0] / width, model[1] / height], [0.0, 0.0]
        box = None
    else:
        scale, offset = [wr / width, hr / height], [float(box[0]), float(box[1])]
    return {"orig_size": [int(width), int(height)], "resized_size": [wr, hr],
            "crop_box_resized": box, "model_size": model, "square_policy": square_policy,
            "scale_xy": scale, "offset_xy": offset}


def model_coords(geom: dict) -> tuple[np.ndarray, np.ndarray]:
    """Model-input pixel coordinates of each original pixel centre, per column and per row.

    PIL resizes with pixel centres aligned (``x_r = (u + 0.5) * W_r / W - 0.5``, and two such
    resizes compose to one); a crop then subtracts the box origin.
    """
    (w, h), (sx, sy), (ox, oy) = geom["orig_size"], geom["scale_xy"], geom["offset_xy"]
    return (np.arange(w) + 0.5) * sx - 0.5 - ox, (np.arange(h) + 0.5) * sy - 0.5 - oy


def resample_to_original(arr: np.ndarray, geom: dict) -> np.ndarray:
    """Bilinearly resample a model-resolution map (H2, W2) to the original frame (H, W).

    An original pixel centre is inside the model's view when it maps into the model pixels'
    area ``[-0.5, W2-0.5] x [-0.5, H2-0.5]``; within the outer half pixel the edge value is
    used. Pixels outside (the part of a square frame that CUT3R crops away) are NaN.
    """
    a = np.asarray(arr, np.float64)
    h2, w2 = a.shape
    if [w2, h2] != list(geom["model_size"]):
        raise ValueError(f"map is {w2}x{h2}, model input was {geom['model_size']}")
    xm, ym = model_coords(geom)
    okx = (xm >= -0.5) & (xm <= w2 - 0.5)
    oky = (ym >= -0.5) & (ym <= h2 - 0.5)
    xm, ym = np.clip(xm, 0, w2 - 1), np.clip(ym, 0, h2 - 1)
    x0 = np.clip(np.floor(xm).astype(int), 0, w2 - 1)
    y0 = np.clip(np.floor(ym).astype(int), 0, h2 - 1)
    x1, y1 = np.minimum(x0 + 1, w2 - 1), np.minimum(y0 + 1, h2 - 1)
    fx = np.clip(xm - x0, 0, 1)[None, :]
    fy = np.clip(ym - y0, 0, 1)[:, None]
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bot = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    out = (top * (1 - fy) + bot * fy).astype(np.float32)
    out[~(oky[:, None] & okx[None, :])] = np.nan
    return out


def view_box_original(geom: dict) -> list[float]:
    """The original-pixel rectangle ``[x0, y0, x1, y1]`` (edges) the model input covers."""
    (sx, sy), (ox, oy), (w2, h2) = geom["scale_xy"], geom["offset_xy"], geom["model_size"]
    return [ox / sx, oy / sy, (ox + w2) / sx, (oy + h2) / sy]


def pose_deviation(c2w: np.ndarray) -> dict:
    """Rotation angle (deg) and translation norm of a 4x4 pose from the identity."""
    r = np.asarray(c2w, np.float64)[:3, :3]
    ang = math.degrees(math.acos(float(np.clip((np.trace(r) - 1) / 2, -1, 1))))
    return {"rot_deg": ang, "trans_norm": float(np.linalg.norm(np.asarray(c2w)[:3, 3]))}


# --- cache writing (mirrors wrap3d.prepass.PrepassWriter, which this env cannot import) ----------

def cache_dir(clip_id: str, variant: str, root: Path = CACHE_ROOT) -> Path:
    return Path(root) / MODEL_KEY / clip_id.replace("/", "__") / variant


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    _atomic_write(path, json.dumps(obj, indent=2).encode())


class CacheWriter:
    """``meta.json`` + ``frames/{t:06d}.npz`` + ``timing.json`` (flushed after every frame)."""

    def __init__(self, d: Path, meta: dict):
        self.dir = Path(d)
        frames = self.dir / "frames"
        if frames.exists():          # an old or partial run of this script: rebuilt from frame 0
            shutil.rmtree(frames)
        for name in ("timing.json", "meta.json"):
            (self.dir / name).unlink(missing_ok=True)
        frames.mkdir(parents=True)
        self.meta = {"model": MODEL_KEY, **meta}
        self.ms: list[float | None] = []
        self.peak: float | None = None
        write_json(self.dir / "meta.json", self.meta)

    def update_meta(self, **kw) -> None:
        self.meta.update(kw)
        write_json(self.dir / "meta.json", self.meta)

    def _flush(self) -> None:
        _atomic_write(self.dir / "timing.json",
                      json.dumps({"ms": self.ms, "peak_mem_mb": self.peak}).encode())

    def write_frame(self, t: int, ms: float, peak_mem_mb: float | None, **arrays) -> None:
        final = self.dir / "frames" / f"{t:06d}.npz"
        tmp = final.with_name(final.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, final)
        self.ms.extend([None] * (t + 1 - len(self.ms)))
        self.ms[t] = float(ms)
        self.peak = None if peak_mem_mb is None else float(peak_mem_mb)
        self._flush()


def cache_is_current(d: Path, expect: dict) -> bool:
    """A finished cache whose provenance keys equal ``expect`` and whose frames are all present."""
    meta_p, timing_p = Path(d) / "meta.json", Path(d) / "timing.json"
    if not (meta_p.is_file() and timing_p.is_file()):
        return False
    meta = json.loads(meta_p.read_text())
    if not meta.get("finished") or meta.get("error") or not meta.get("runnable", False):
        return False
    if any(meta.get(k) != v for k, v in expect.items()):
        return False
    n = meta.get("n_frames_expected")
    ms = json.loads(timing_p.read_text()).get("ms", [])
    return (n is not None and len(ms) == n and all(m is not None for m in ms)
            and all((Path(d) / "frames" / f"{t:06d}.npz").is_file() for t in range(n)))


# --- memory ----------------------------------------------------------------------------------

class MemorySampler:
    """Peak memory over a job: MPS ``driver_allocated_memory`` (sampled after each frame on the
    main thread; it includes the allocator's cached blocks, so a frame's transient peak stays
    visible) when on MPS, else process RSS (psutil, sampled every 20 ms on a thread)."""

    def __init__(self, device: str):
        import psutil
        self.device, self._proc = device, psutil.Process()
        self.kind = "mps_driver_allocated" if device == "mps" else "process_rss"
        self.peak_mps = 0.0
        self.peak_rss = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _rss(self) -> float:
        return self._proc.memory_info().rss / 2**20

    def _run(self) -> None:
        while not self._stop.wait(0.02):
            self.peak_rss = max(self.peak_rss, self._rss())

    def start(self) -> "MemorySampler":
        self.peak_rss = self._rss()
        self._thread.start()
        return self

    def sample(self) -> None:
        self.peak_rss = max(self.peak_rss, self._rss())
        if self.device == "mps":
            import torch
            self.peak_mps = max(self.peak_mps, torch.mps.driver_allocated_memory() / 2**20)

    @property
    def peak(self) -> float:
        return self.peak_mps if self.device == "mps" else self.peak_rss

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


# --- model -----------------------------------------------------------------------------------

def _git_commit(repo: Path) -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def import_cut3r():
    """Put the CUT3R repository on sys.path (as demo.py's ``add_path_to_dust3r`` does) and
    import it. Returns the modules used here and the RoPE implementation that loaded."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    src = str(REPO_DIR / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import dust3r.model as model_mod
    from dust3r.utils.camera import pose_encoding_to_camera
    import models.pos_embed as pos_embed      # croco, put on sys.path by dust3r
    if pos_embed.RoPE2D.__name__ == "cuRoPE2D":
        rope = "cuda_curope"
    else:
        pos_embed.RoPE2D.forward = _rope2d_forward      # RUNTIME_PATCHES[1]
        rope = "pytorch_patched_negative_positions"
    return model_mod, pose_encoding_to_camera, rope


def _rope2d_forward(self, tokens, positions):
    """CroCo's plain-PyTorch ``RoPE2D.forward`` with angles computed from the positions instead
    of looked up in a table, so the pose token's position ``(-1, -1)`` works.

    The repository's fallback indexes a cos/sin table with ``embedding(positions)``, which fails
    on ``-1`` ("index -1 is out of bounds"); the CUDA kernel it stands in for computes
    ``angle = pos * F0 / base**(i/Q)`` directly and accepts any integer position. This is that
    formula: the same rotation of (u, v) quarter pairs as both, identical to the table for
    positions >= 0, and equal to the CUDA kernel for -1.
    """
    import torch
    d = tokens.size(3) // 2
    inv_freq = self.F0 / (self.base ** (torch.arange(0, d, 2, device=tokens.device).float() / d))

    def rot(x, pos1d):                      # x: (B, heads, N, d); pos1d: (B, N)
        f = pos1d.to(inv_freq.dtype)[..., None] * inv_freq
        f = torch.cat((f, f), dim=-1).to(tokens.dtype)[:, None]
        return x * f.cos() + self.rotate_half(x) * f.sin()

    assert positions.ndim == 3 and positions.shape[-1] == 2
    y, x = tokens.chunk(2, dim=-1)
    return torch.cat((rot(y, positions[:, :, 0]), rot(x, positions[:, :, 1])), dim=-1)


def load_model(model_mod, ckpt: Path, device: str):
    """``dust3r.model.load_model`` with ``weights_only=False`` (RUNTIME_PATCHES)."""
    import torch
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    args = ck["args"].model.replace("ManyAR_PatchEmbed", "PatchEmbedDust3R")
    if "landscape_only" not in args:
        args = args[:-2] + ", landscape_only=False))"
    else:
        args = args.replace(" ", "").replace("landscape_only=True", "landscape_only=False")
    assert "landscape_only=False" in args
    net = eval(args, vars(model_mod))  # noqa: S307 - the checkpoint's own constructor string
    missing = net.load_state_dict(ck["model"], strict=False)
    del ck
    return net.to(device).eval(), args, str(missing)


class _AnyIndex:
    """``views[i]`` for ``_forward_decoder_step``, which indexes the view list by frame number."""

    def __init__(self, view):
        self.view = view

    def __getitem__(self, i):
        return self.view


class Cut3rStream:
    """CUT3R online inference: one frame in, state carried to the next (``forward_recurrent``)."""

    def __init__(self, model, device: str):
        self.model, self.device = model, device
        self.i = 0
        self.state = None

    def step(self, view: dict) -> dict:
        import torch
        m = self.model
        with torch.no_grad():
            feat_ls, pos, _ = m._encode_image(view["img"], view["true_shape"])
            feat = feat_ls[-1]
            if self.state is None:
                state_feat, state_pos = m._init_state(feat, pos)
                mem = m.pose_retriever.mem.expand(feat.shape[0], -1, -1)
                self.state = {"init_state_feat": state_feat.clone(), "init_mem": mem.clone(),
                              "state_feat": state_feat, "state_pos": state_pos, "mem": mem}
            s = self.state
            res, (state_feat, mem) = m._forward_decoder_step(
                _AnyIndex(view), self.i, feat_i=feat, pos_i=pos, shape_i=view["true_shape"],
                init_state_feat=s["init_state_feat"], init_mem=s["init_mem"],
                state_feat=s["state_feat"], state_pos=s["state_pos"], mem=s["mem"])
            s["state_feat"], s["mem"] = state_feat, mem
        self.i += 1
        return res


def load_frame(path: Path, square_policy: str):
    """One frame through the repository's loader for ``square_policy`` (``input_geometry``)."""
    from dust3r.utils.image import load_images
    if square_policy == "squash":
        return _load_squashed(path)
    return load_images([str(path)], size=SIZE, square_ok=square_policy == "square",
                       verbose=False)[0]


def _load_squashed(path: Path) -> dict:
    """``load_images_for_eval(crop=False)`` for one frame. The repository's version raises on a
    square frame (``resize`` gets the float height ``3 * halfw / 4``); this is the same steps with
    integer sizes (RUNTIME_PATCHES[2])."""
    import PIL.Image
    from PIL.ImageOps import exif_transpose
    from dust3r.utils.image import ImgNorm, _resize_pil_image
    img = exif_transpose(PIL.Image.open(path)).convert("RGB")
    geom = input_geometry(*img.size, square_policy="squash")
    if geom["square_policy"] != "squash":            # not square: the normal loader
        from dust3r.utils.image import load_images
        return load_images([str(path)], size=SIZE, verbose=False)[0]
    img = _resize_pil_image(img, SIZE).resize(tuple(geom["model_size"]), PIL.Image.LANCZOS)
    return {"img": ImgNorm(img)[None], "true_shape": np.int32([img.size[::-1]])}


def make_view(path: Path, device: str, square_policy: str = "crop") -> dict:
    """One frame as CUT3R's demo ``prepare_input`` builds it (image only, no ray map)."""
    import torch
    im = load_frame(path, square_policy)
    return {"img": im["img"].to(device), "true_shape": torch.from_numpy(im["true_shape"]).to(device),
            "img_mask": torch.tensor([True], device=device),
            "ray_mask": torch.tensor([False], device=device),
            "update": torch.tensor([True], device=device),
            "reset": torch.tensor([False], device=device)}


def frame_geometry(path: Path, square_policy: str) -> dict:
    """``input_geometry`` for the frame at ``path`` (reads only the PNG header)."""
    import PIL.Image
    with PIL.Image.open(path) as im:
        return input_geometry(*im.size, square_policy=square_policy)


def _sync(device: str) -> None:
    import torch
    if device == "mps":
        torch.mps.synchronize()


# --- one job -----------------------------------------------------------------------------------

class Runner:
    def __init__(self, device: str, square_policy: str = "crop", ckpt: Path = CKPT):
        import torch
        self.device = device
        self.square_policy = square_policy
        self.model_mod, self.pose_to_c2w, self.rope = import_cut3r()
        t0 = time.perf_counter()
        self.model, self.model_args, self.load_report = load_model(self.model_mod, ckpt, device)
        self.load_s = time.perf_counter() - t0
        self.ckpt = ckpt
        self.provenance = {
            "commit": _git_commit(REPO_DIR), "weights": ckpt.name,
            "checkpoint_bytes": ckpt.stat().st_size, "checkpoint_sha256_16": _sha256_prefix(ckpt),
            "python_version": platform.python_version(), "torch_version": torch.__version__,
            "numpy_version": np.__version__, "device": device, "dtype": "float32",
            "rope_impl": self.rope, "model_input_long_edge": SIZE,
            "square_policy_requested": self.square_policy,
            "pytorch_enable_mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
            "runtime_patches": RUNTIME_PATCHES, "format_version": FORMAT_VERSION,
        }

    def run(self, frames: list[Path], out: Path, meta: dict, log=print) -> dict:
        """Stream ``frames`` through CUT3R and write the cache at ``out``."""
        import torch
        geom = frame_geometry(frames[0], self.square_policy)
        writer = CacheWriter(out, {
            **meta, **self.provenance, "runnable": True, "streaming": True,
            "n_frames_expected": len(frames), "label": LABEL,
            "model_input_size": geom["model_size"], "input_geometry": geom,
            "model_view_box_orig": view_box_original(geom),
            "depth_resample": "frame-0 depth and conf: bilinear from the model input to the "
                              "original size through CUT3R's resize + centre crop (pixel centres "
                              "aligned, edge value within the outer half model pixel); NaN where the "
                              "original pixel centre maps outside the model input",
            "timing_scope": "per frame: PNG read + CUT3R's loader resize/crop/normalise + "
                            "encoder + decoder step + heads + pose readback, ending after "
                            "torch.mps.synchronize(); excludes the frame-0 depth resampling and "
                            "npz writes; one untimed warm-up frame with a throw-away state first",
            "warmup_frames": 1, "host": platform.node(), "platform": platform.platform(),
            "started": datetime.now(timezone.utc).isoformat(), "finished": False})
        if self.device == "mps":
            torch.mps.empty_cache()
        mem = MemorySampler(self.device).start()
        try:
            # Every warning is recorded (MPS CPU-fallback notices fire once per process, maybe
            # in the warm-up), and the fallback ones are kept in meta.json.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                warnings.filterwarnings("ignore", category=FutureWarning)
                # Warm-up: one untimed frame, fresh state, discarded (MPS kernel compilation).
                Cut3rStream(self.model, self.device).step(
                    make_view(frames[0], self.device, self.square_policy))
                _sync(self.device)
                stream = Cut3rStream(self.model, self.device)
                for t, path in enumerate(frames):
                    t0 = time.perf_counter()
                    view = make_view(path, self.device, self.square_policy)
                    shape_wh = [int(view["true_shape"][0, 1]), int(view["true_shape"][0, 0])]
                    if shape_wh != geom["model_size"]:
                        raise ValueError(f"{path}: model input {shape_wh} differs from "
                                         f"{geom['model_size']}")
                    res = stream.step(view)
                    c2w = self.pose_to_c2w(res["camera_pose"].clone())
                    _sync(self.device)
                    c2w = c2w[0].detach().cpu().numpy().astype(np.float32)
                    ms = (time.perf_counter() - t0) * 1000.0
                    mem.sample()
                    arrays = {"cam2world": c2w}
                    if t == 0:
                        pts = res["pts3d_in_self_view"][0].detach().float().cpu().numpy()
                        conf = res["conf_self"][0].detach().float().cpu().numpy()
                        arrays.update(depth=resample_to_original(pts[..., 2], geom),
                                      conf=resample_to_original(conf, geom),
                                      pts3d_self=pts.astype(np.float32))
                        writer.update_meta(frame0_pose_deviation=pose_deviation(c2w),
                                           frame0_depth_model_range=[float(pts[..., 2].min()),
                                                                     float(pts[..., 2].max())])
                    writer.write_frame(t, ms, mem.peak, **arrays)
                    if t % 25 == 0 or t == len(frames) - 1:
                        log(f"  t={t:4d} {ms:8.1f} ms  peak {mem.peak:8.1f} MB ({mem.kind})")
            fallback_warnings = sorted({str(c.message) for c in caught
                                        if "fallback" in str(c.message).lower()})
        except Exception as e:  # noqa: BLE001 - recorded in the cache, the sweep goes on
            mem.stop()
            writer.update_meta(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(),
                               peak_mem_kind=mem.kind, peak_rss_mb=mem.peak_rss)
            raise
        mem.stop()
        ms = [m for m in writer.ms if m is not None]
        summary = {"n_frames_written": len(ms), "ms_median": float(np.median(ms)),
                   "ms_mean": float(np.mean(ms)), "ms_p95": float(np.percentile(ms, 95)),
                   "peak_mem_mb": mem.peak, "peak_mem_kind": mem.kind,
                   "peak_rss_mb": mem.peak_rss,
                   "peak_mps_driver_mb": mem.peak_mps if self.device == "mps" else None}
        writer.update_meta(**summary, mps_fallback_warnings=fallback_warnings,
                           finished=datetime.now(timezone.utc).isoformat())
        return summary

    def batch_check(self, frames: list[Path], out: Path) -> dict:
        """Compare this script's streaming poses with the repository's own ``inference`` (all
        views at once, ``_forward_impl``) on the same frames: they must agree."""
        import torch
        from dust3r.inference import inference
        views = []
        for i, p in enumerate(frames):
            v = make_view(p, "cpu", self.square_policy)
            v["true_shape"] = v["true_shape"].cpu()
            v["ray_map"] = torch.full((1, v["img"].shape[-2], v["img"].shape[-1], 6), torch.nan)
            v.update(idx=i, instance=str(i),
                     camera_pose=torch.eye(4, dtype=torch.float32)[None])
            views.append(v)
        outputs, _ = inference(views, self.model, self.device, verbose=False)
        batch = np.stack([self.pose_to_c2w(p["camera_pose"].clone())[0].numpy()
                          for p in outputs["pred"]])
        stream = np.stack([np.load(out / "frames" / f"{t:06d}.npz")["cam2world"]
                           for t in range(len(frames))])
        d0 = outputs["pred"][0]["pts3d_in_self_view"][0, ..., 2].numpy()
        with np.load(out / "frames" / "000000.npz") as z:
            s0 = z["pts3d_self"][..., 2]
        return {"max_abs_cam2world_diff": float(np.abs(batch - stream).max()),
                "max_abs_frame0_depth_diff": float(np.abs(d0 - s0).max())}


# --- jobs ------------------------------------------------------------------------------------

def load_jobs(path: Path) -> list[dict]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path}: run scripts/ff3d/export_exp9.py in the main environment")
    return json.loads(Path(path).read_text())["jobs"]


def select_jobs(jobs: list[dict], clips=None, modes=None) -> list[dict]:
    return [j for j in jobs
            if (clips is None or any(c in j["clip_id"] for c in clips))
            and (modes is None or j["input_mode"] in modes)]


def job_frames(job: dict, jobs_root: Path, max_frames: int | None = None) -> tuple[list[Path], dict]:
    """The job's frame PNGs (by source index) and its export manifest."""
    exp = Path(jobs_root) / job["export_dir"]
    man_bytes = (exp / "manifest.json").read_bytes()
    man = json.loads(man_bytes)
    if man["clip_id"] != job["clip_id"] or man["n_frames"] != job["n_frames"]:
        raise ValueError(f"{exp}: manifest does not match job {job['clip_id']}")
    pattern = man["files"][job["input_mode"]]
    n = man["n_frames"] if max_frames is None else min(max_frames, man["n_frames"])
    frames = [exp / pattern.format(t=t) for t in range(n)]
    missing = [p for p in frames if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing input frames, first {missing[0]}")
    return frames, {"export_dir": str(exp), "export_manifest_sha1": hashlib.sha1(man_bytes).hexdigest(),
                    "export_mask_source": man.get("mask_source")}


def write_unrunnable(out: Path, meta: dict, error: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "meta.json", {"model": MODEL_KEY, **meta, "runnable": False, "error": error,
                                   "finished": False})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CUT3R streaming pre-pass (spec 8.9)")
    ap.add_argument("--exp9", action="store_true", help="run the jobs in the jobs file")
    ap.add_argument("--smoke", action="store_true",
                    help="label caches 'smoke'; refuses the default cache root")
    ap.add_argument("--jobs", type=Path, default=JOBS_FILE)
    ap.add_argument("--clips", nargs="*", default=None, help="clip id substrings")
    ap.add_argument("--modes", nargs="*", default=None, choices=MODES)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--device", default="mps", choices=("mps", "cpu"))
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--force", action="store_true", help="rebuild current caches too")
    ap.add_argument("--square-policy", default="crop", choices=SQUARE_POLICIES,
                    help="how a square frame (Kubric) becomes the model's 4:3 input; see "
                         "input_geometry")
    ap.add_argument("--check-batch", action="store_true",
                    help="also compare with the repository's batch inference (small runs only)")
    args = ap.parse_args(argv)
    if args.exp9 == args.smoke:
        ap.error("give exactly one of --exp9 or --smoke")
    if args.smoke and args.cache_root.resolve() == CACHE_ROOT.resolve():
        ap.error("--smoke refuses the default cache root; pass --cache-root")
    if args.exp9 and args.max_frames is not None:
        ap.error("--max-frames is for --smoke only (a truncated cache would look complete)")

    jobs = select_jobs(load_jobs(args.jobs), args.clips, args.modes)
    if not jobs:
        print("no jobs selected")
        return 1
    commit = _git_commit(REPO_DIR)
    if commit != EXPECTED_COMMIT:
        print(f"warning: CUT3R repository at {commit}, expected {EXPECTED_COMMIT}")
    base = {"commit": commit, "weights": CKPT.name, "device": args.device,
            "format_version": FORMAT_VERSION, "smoke": bool(args.smoke)}

    runner = None
    failures = 0
    ran_any = False
    for k, job in enumerate(jobs, 1):
        out = cache_dir(job["clip_id"], job["variant"], args.cache_root)
        try:
            frames, src = job_frames(job, args.jobs.parent, args.max_frames)
        except (OSError, ValueError, KeyError) as e:      # a missing or stale export
            failures += 1
            print(f"[{k}/{len(jobs)}] {job['clip_id']} {job['variant']}: bad export: {e}")
            continue
        meta = {"clip_id": job["clip_id"], "variant": job["variant"],
                "input_mode": job["input_mode"], "mask_source": job["mask_source"], **src,
                "smoke": bool(args.smoke)}
        expect = {**base, "clip_id": job["clip_id"], "input_mode": job["input_mode"],
                  "mask_source": job["mask_source"], "n_frames_expected": len(frames),
                  "export_manifest_sha1": src["export_manifest_sha1"],
                  "input_geometry": frame_geometry(frames[0], args.square_policy)}
        if not args.force and cache_is_current(out, expect):
            print(f"[{k}/{len(jobs)}] current, skipped: {out}")
            continue
        print(f"[{k}/{len(jobs)}] {job['clip_id']} {job['variant']} ({len(frames)} frames) -> {out}")
        if runner is None:
            try:
                runner = Runner(args.device, args.square_policy)
                print(f"loaded CUT3R on {args.device} in {runner.load_s:.1f} s "
                      f"(rope {runner.rope}, sha256 {runner.provenance['checkpoint_sha256_16']})")
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                write_unrunnable(out, {**meta, **base}, err + "\n" + traceback.format_exc())
                print(f"CUT3R not runnable on {args.device}: {err}")
                return 2
        try:
            summary = runner.run(frames, out, meta)
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"  FAILED: {type(e).__name__}: {e}")
            if not ran_any and not any(out.glob("frames/*.npz")):
                # Not one frame has run in this process: the model cannot run on this device.
                _mark_unrunnable(out)
                print(f"CUT3R not runnable on {args.device}; stopping")
                return 2
            continue
        ran_any = True
        print(f"  done: median {summary['ms_median']:.1f} ms/frame, p95 {summary['ms_p95']:.1f}, "
              f"peak {summary['peak_mem_mb']:.0f} MB ({summary['peak_mem_kind']})")
        if args.check_batch:
            chk = runner.batch_check(frames, out)
            meta_p = out / "meta.json"
            m = json.loads(meta_p.read_text())
            m["batch_check"] = chk
            write_json(meta_p, m)
            print(f"  batch check: {chk}")
    return 1 if failures else 0


def _mark_unrunnable(out: Path) -> None:
    meta_p = out / "meta.json"
    m = json.loads(meta_p.read_text()) if meta_p.is_file() else {"model": MODEL_KEY}
    m["runnable"] = False
    write_json(meta_p, m)


if __name__ == "__main__":
    raise SystemExit(main())
