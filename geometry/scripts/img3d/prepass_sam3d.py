"""SAM 3D Objects startup pre-pass for Experiment 10 (Task X1b). Runs in the SAM 3D environment.

Run from ``geometry/`` (exports first, from the main environment, with ``export_exp10.py``)::

    caffeinate -i data/envs/sam3d/.venv/bin/python -u scripts/img3d/prepass_sam3d.py --exp10
    data/envs/sam3d/.venv/bin/python -u scripts/img3d/prepass_sam3d.py \\
        --clips synthetic/asymmetric_turn_return_seed0

``--exp10`` builds every exported (clip, mask source) under ``data/exports/img3d``; ``--clips``
only the named clip ids (all their exported mask sources); ``--force`` rebuilds complete caches.
A complete cache whose inputs (export sha256s) and settings (seed, steps, fork commit) match is
skipped. A failed job writes ``error.json`` (a finished cache is never deleted) and the sweep goes
on; the exit code is 1 if any job failed. One log line per job (time, memory, smoke check).
This script never imports ``wrap3d``; it exchanges plain files with the main environment.

Output, ``data/cache/img3d/sam3d/<clip id "/" -> "__">/<mask source>/`` (read by
``wrap3d/img3d_cache.py``):

- ``mesh.npz``: ``vertices (V,3) float32``, ``faces (F,3) int32`` in SAM 3D's local object frame
  (the decoder frame, z-up, before the fork's GLB y-up rotation). Geometry = the fork's
  high-detail ``mesh.glb`` (``ply2glb.py``): ``slat_decoder_mesh`` in fp32, then
  ``postprocess_mesh`` with the same arguments ``to_glb`` gets there (simplify 0.90, hole filling
  at 512 px / 100 views on MPS, floater removal), then trimesh's vertex merge. Not the game mesh,
  not the splat. Skipped: gaussian decode, UV unwrap and texture baking, the game mesh family.
- ``pose.json``: ``R``, ``t``, ``s`` and ``convention`` (``x_cam = s * R @ x_local + t``, OpenCV
  camera of frame 0, units of ``depth0.npy``).
- ``meta.json`` (``finished_at`` last), ``error.json`` on failure, ``build.log`` (worker output),
  ``stage1_voxels.npy`` (stage-1 sparse-structure voxel centres, same local frame as the mesh).
- ``data/cache/img3d/sam3d/_runnable.json``: ``runnable`` false after an out-of-memory failure.

Pipeline facts this relies on (fork fhijaz/sam3d-objects-mac @ 8c8cf31, read from its code):

- Point map. ``InferencePipelinePointMap.run(image, pointmap=...)`` hands ``pointmap`` straight to
  ``compute_pointmap`` (``sam3d_objects/pipeline/inference_pipeline_pointmap.py``), which uses it
  as is: an (H, W, 3) float tensor (resized nearest to the image if its size differs) in the
  PyTorch3D camera frame, X left, Y up, Z forward, i.e. ``(-x, -y, z)`` of OpenCV camera points.
  That is what the MoGe path produces (``Transform3d().rotate(camera_to_pytorch3d_camera())``
  applied to MoGe's OpenCV points; ``notebook/mesh_alignment.py`` ``extract_target_points`` does
  the same "MoGe -> PyTorch3D" flip of x and y). Units are free: the preprocessor normalises the
  map (``ObjectCentricSSI``: shift = median of the masked points, scale = median over the frame of
  the max-abs centred coordinate) and the pose decoder (``ScaleShiftInvariant``) undoes it, so the
  returned translation and scale are in the point map's units. Invalid points are NaN (or inf):
  ``nanmedian`` skips them and ``PointPatchEmbed`` replaces them with its invalid token. Intrinsics
  are not an input: ``compute_pointmap`` infers them from the map (MoGe's focal/shift recovery);
  they are used only by the layout post-optimisation, which is off (as in the fork's CLI). Here the
  map is Depth Pro Z (``depth0.npy``) back-projected with the export's K at pixel centres.
- The fork's pure-PyTorch ``pytorch3d`` shim (``repo/pytorch3d/renderer.py``) builds
  ``look_at_rotation`` with ``z = eye - at``; PyTorch3D uses ``z = at - eye``. So the shim's
  ``camera_to_pytorch3d_camera`` is diag(1, -1, -1) where PyTorch3D's is diag(-1, -1, 1) (the
  OpenCV -> PyTorch3D flip above). With a point map passed in, it is used only to undo the flip
  before inferring intrinsics; this script patches it to diag(-1, -1, 1). That inference is
  itself broken with the installed moge 1.0.0 (focal and shift swapped, ``_focal_check``), so
  ``meta.json`` ``focal_check`` recovers the focal from the map with MoGe directly and compares
  it with K.
- Layout. ``run`` returns ``rotation`` (1, 4) quaternion, w first (``pytorch3d.transforms``
  ``quaternion_to_matrix``: real part first), ``translation`` (1, 3) and ``scale`` (1, 3, equal
  entries), local -> PyTorch3D camera, applied as in ``SceneVisualizer.object_pointcloud``:
  ``compose_transform(scale, quaternion_to_matrix(q), translation)``, a row-vector Transform3d,
  ``p_cam = (s * p_local) @ R_q + t``. In column form ``p_cam = s R_q^T p_local + t``; OpenCV is
  ``D p_cam`` with D = diag(-1, -1, 1), so ``R = D R_q^T``, ``t = D t_p3d``. The worker builds the
  4x4 with the fork's own ``compose_transform`` and transposes it.
- Quality Low = 10 diffusion steps for both stages (``cli.py`` ``get_steps``: "applied to both
  stages", passed as ``stage1_inference_steps`` and ``stage2_inference_steps``).
- No MoGe: the config's ``depth_model`` is overridden to null before ``instantiate``.
- DINOv2: the ``Dino`` embedders call ``torch.hub.load("facebookresearch/dinov2", ...,
  source="github")`` with pretrained weights. The generator configs are overridden at load to the
  pinned local hub checkout (``source="local"``, ``backbone_kwargs={"pretrained": False}``); the
  DINO weights come from the SAM 3D checkpoints. Every ``load_state_dict`` is checked: any missing
  or unexpected key fails the build, and the condition embedders must load all their backbone keys.
- Network: ``HF_HUB_OFFLINE=1``, ``TRANSFORMERS_OFFLINE=1``, and the workers refuse any non-local
  socket connection or DNS lookup (the attempted host is in the error).

Each job runs in two fresh processes, as the fork does (``run.sh``: ``cli.py`` then
``ply2glb.py``): macOS returns MPS memory only when a process exits. ``generate`` runs the
pipeline (stage 1, pose, stage 2) with ``free_stage_models=True`` and writes the sparse latent;
``mesh`` decodes and cleans the mesh (decode on the CPU: faster and lighter than MPS on this
machine, see ``CPU_DECODE_VOXELS``; if the threshold is raised, an MPS decode that runs out of
memory or stalls is retried once on the CPU from the saved ``slat.pt``). Each worker has a timeout; a job
that times out is killed and recorded (``error.json`` ``cause: "timeout"``). The parent never
imports torch.
"""
from __future__ import annotations

import argparse
import re
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

GEOMETRY = Path(__file__).resolve().parents[2]
ENV_DIR = GEOMETRY / "data" / "envs" / "sam3d"
REPO_DIR = ENV_DIR / "repo"
TORCH_HOME = ENV_DIR / "torch_home"
DINO_HUB_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINO_HUB_DIR = TORCH_HOME / "hub" / f"facebookresearch_dinov2_{DINO_HUB_COMMIT}"
CKPT_DIR = GEOMETRY / "data" / "models" / "sam-3d-objects" / "checkpoints"
CKPT_HASHES = CKPT_DIR.parent / "checkpoints_sha256.json"
EXPORT_ROOT = GEOMETRY / "data" / "exports" / "img3d"
CACHE_ROOT = GEOMETRY / "data" / "cache" / "img3d"
MODEL = "sam3d"
FORK_URL = "https://github.com/fhijaz/sam3d-objects-mac"
SEED = 0
STEPS = 10                     # the fork's "Low" quality, both stages
# Mesh decode on the CPU from this many SLAT voxels (0 = always). The fork's ply2glb.py uses
# 30,000. Measured on the smoke clip (20,111 voxels, fp32 decoder): MPS decode 50-60 s at a 17.4 GB
# MPS peak (~0.87 MB/voxel; about 19 GB is usable on a 24 GB Mac, so MPS would fail from ~22k
# voxels); CPU decode 39 s at an 11.7 GB RSS peak, mesh identical to 3e-5 (median vertex distance,
# object ~1). The CPU is faster and lighter, so it is used always. With a positive threshold, an
# MPS decode that fails (out of memory, killed, or past MESH_MPS_TIMEOUT_S) is retried once on
# the CPU from the saved slat.pt.
CPU_DECODE_VOXELS = 0
GENERATE_TIMEOUT_S = 45 * 60   # smoke: 256 s
MESH_MPS_TIMEOUT_S = 20 * 60   # smoke: 109 s on MPS; a thrashing MPS decode is cut short
MESH_CPU_TIMEOUT_S = 45 * 60
MESH_GLB_ARGS = dict(          # to_glb(...) as ply2glb.py calls it for mesh.glb, on MPS
    simplify=True, simplify_ratio=0.90, fill_holes=True, fill_holes_max_hole_size=0.04,
    fill_holes_max_hole_nbe=int(250 * np.sqrt(1 - 0.90)), fill_holes_resolution=512,
    fill_holes_num_views=100, remove_floaters=True, floater_frac=0.01)
ENV_VARS = {
    "SPARSE_BACKEND": "native",          # fork: pure-PyTorch sparse conv (no spconv)
    "ATTN_BACKEND": "sdpa",
    "SPARSE_ATTN_BACKEND": "sdpa",
    "PYTORCH_ENABLE_MPS_FALLBACK": "1",  # fork: CPU fallback for ops MPS lacks
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0",  # fork run.sh/cli.py: no MPS cap (else killed)
    "LIDRA_SKIP_INIT": "true",           # as notebook/inference.py
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TORCH_HOME": str(TORCH_HOME),
    "PYTHONUNBUFFERED": "1",
}
D_CV = np.diag([-1.0, -1.0, 1.0])         # PyTorch3D camera <-> OpenCV camera
CONVENTION = (
    "x_cam = s * R @ x_local + t. x_local: mesh.npz vertices, SAM 3D local object frame (decoder "
    "frame, z-up; the fork's mesh.glb is x_local @ [[1,0,0],[0,0,-1],[0,1,0]]). x_cam: OpenCV "
    "camera of frame 0 (x right, y down, z forward), units of depth0.npy (Depth Pro at the run's "
    "K). From SAM 3D's layout (quaternion q w-first, translation t3, scale s; PyTorch3D camera, "
    "row-vector compose_transform scale->rotate->translate): R = diag(-1,-1,1) @ "
    "quaternion_to_matrix(q).T, t = diag(-1,-1,1) @ t3.")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def cache_dir(clip_id: str, mask_source: str, root: Path = CACHE_ROOT) -> Path:
    return Path(root) / MODEL / clip_id.replace("/", "__") / mask_source


# --------------------------------------------------------------------------- workers (torch)

def _setup_worker_env() -> None:
    missing = {k: v for k, v in ENV_VARS.items() if os.environ.get(k) != v}
    if missing:
        raise RuntimeError(f"worker started without the required env vars: {sorted(missing)}")


_NET_ATTEMPTS: list[str] = []


def _block_network() -> None:
    """Refuse every non-local connection and DNS lookup; the host goes in the error."""
    import socket
    local = {"localhost", "127.0.0.1", "::1", "", None}

    def _host(address):
        return address[0] if isinstance(address, tuple) else address

    def guard(host, what):
        if isinstance(host, bytes):
            host = host.decode()
        if host in local or (isinstance(host, str) and host.startswith("/")):
            return
        _NET_ATTEMPTS.append(f"{what} {host}")
        raise ConnectionRefusedError(f"prepass_sam3d: network access blocked ({what} {host!r}); "
                                     "everything must already be local")

    orig_getaddrinfo, orig_connect = socket.getaddrinfo, socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def getaddrinfo(host, *a, **k):
        guard(host, "getaddrinfo")
        return orig_getaddrinfo(host, *a, **k)

    def connect(self, address):
        if self.family != getattr(socket, "AF_UNIX", -1):
            guard(_host(address), "connect")
        return orig_connect(self, address)

    def connect_ex(self, address):
        if self.family != getattr(socket, "AF_UNIX", -1):
            guard(_host(address), "connect")
        return orig_connect_ex(self, address)

    socket.getaddrinfo = getaddrinfo
    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex


class MemProbe:
    """MPS driver-allocated memory sampled on the main thread at every pipeline callback."""

    def __init__(self, torch):
        self.torch = torch
        self.peak_mps = 0
        self.events: list[dict] = []
        self.t0 = time.perf_counter()

    def sample(self, label: str | None = None) -> int:
        mps = 0
        if self.torch.backends.mps.is_available():
            mps = int(self.torch.mps.driver_allocated_memory())
        self.peak_mps = max(self.peak_mps, mps)
        if label is not None:
            self.events.append({"label": label, "t_s": round(time.perf_counter() - self.t0, 2),
                                "mps_mb": round(mps / 2**20, 1), "rss_peak_mb": rss_peak_mb()})
        return mps

    def report(self) -> dict:
        return {"mps_driver_allocated_peak_mb": round(self.peak_mps / 2**20, 1),
                "rss_peak_mb": rss_peak_mb(), "events": self.events}


def rss_peak_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # bytes on macOS
    return round(r / 2**20 if sys.platform == "darwin" else r / 1024, 1)


def _versions(torch) -> dict:
    return {"python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "platform": platform.platform()}


def _install_patches(load_reports: list, dino_overrides: dict) -> list[str]:
    """Runtime patches (the fork is unmodified on disk). Returns their descriptions."""
    import torch
    from omegaconf import OmegaConf
    import sam3d_objects.pipeline.inference_pipeline as ip
    import sam3d_objects.pipeline.inference_pipeline_pointmap as ipp
    from sam3d_objects.data.dataset.tdfy.transforms_3d import DecomposedTransform

    # 1. Strict, recorded checkpoint loading.
    orig_load = ip.load_model_from_checkpoint

    def checked_load(model, checkpoint_path, strict=True, **kw):
        report = {"checkpoint": Path(checkpoint_path).name, "model": type(model).__name__}
        orig_lsd = model.load_state_dict

        def lsd(state_dict, strict=True, assign=False):
            res = orig_lsd(state_dict, strict=False, assign=assign)
            keys = set(model.state_dict().keys())
            bb = [k for k in keys if ".backbone." in f".{k}"]
            report.update(n_keys_checkpoint=len(state_dict), n_keys_model=len(keys),
                          n_missing=len(res.missing_keys), n_unexpected=len(res.unexpected_keys),
                          missing=list(res.missing_keys)[:20],
                          unexpected=list(res.unexpected_keys)[:20],
                          n_backbone_keys_model=len(bb),
                          n_backbone_keys_loaded=sum(k in state_dict for k in bb))
            if res.missing_keys or res.unexpected_keys:
                raise RuntimeError(f"{report['checkpoint']} ({report['model']}): "
                                   f"{len(res.missing_keys)} missing keys {list(res.missing_keys)[:5]}, "
                                   f"{len(res.unexpected_keys)} unexpected {list(res.unexpected_keys)[:5]}")
            return res

        model.load_state_dict = lsd
        try:
            return orig_load(model, checkpoint_path, strict=True, **kw)
        finally:
            del model.load_state_dict
            load_reports.append(report)

    ip.load_model_from_checkpoint = checked_load

    # 2. DINOv2 from the pinned local hub checkout, no pretrained download; weights from the ckpt.
    def init_condition_embedder(self, config_path, ckpt_path):
        conf = OmegaConf.load(os.path.join(self.workspace_dir, config_path))
        if "condition_embedder" not in conf["module"]:
            return None
        backbone = conf["module"]["condition_embedder"]["backbone"]
        n = 0
        for entry in backbone.get("embedder_list", []):
            emb = entry[0]
            if str(emb.get("_target_", "")).endswith(".dino.Dino"):
                for k, v in dino_overrides.items():
                    emb[k] = v
                n += 1
        if n == 0:
            raise RuntimeError(f"{config_path}: no Dino embedder found to override")
        model = self.instantiate_and_load_from_pretrained(
            backbone, os.path.join(self.workspace_dir, ckpt_path),
            state_dict_fn=ip.filter_and_remove_prefix_state_dict_fn("_base_models.condition_embedder."),
            device=self.device, store_dtype=self._store_dtype)
        rep = load_reports[-1]
        rep["dino_embedders_overridden"] = n
        if rep.get("n_backbone_keys_model", 0) == 0 or \
                rep["n_backbone_keys_loaded"] != rep["n_backbone_keys_model"]:
            raise RuntimeError(f"{ckpt_path}: DINO backbone not fully loaded from the checkpoint: {rep}")
        return model

    ip.InferencePipeline.init_ss_condition_embedder = init_condition_embedder

    # 3. PyTorch3D's R3 -> PyTorch3D camera rotation (the shim's look_at has the wrong sign).
    def camera_to_pytorch3d_camera(device="cpu"):
        R = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=device))[None]
        return DecomposedTransform(rotation=R, translation=torch.zeros(1, 3, device=device),
                                   scale=torch.tensor(1.0, device=device))

    ipp.camera_to_pytorch3d_camera = camera_to_pytorch3d_camera
    return [
        "load_model_from_checkpoint: strict, every load_state_dict recorded; missing or unexpected "
        "keys fail; condition embedders must load all their backbone keys",
        "init_ss_condition_embedder (also used for slat): Dino entries get " + json.dumps(dino_overrides),
        "camera_to_pytorch3d_camera: diag(-1,-1,1) (PyTorch3D's look_at; the fork's shim gives "
        "diag(1,-1,-1)); used only for intrinsics inference from the given point map",
    ]


def load_inputs(export: Path):
    import cv2
    man = read_json(export / "manifest.json")
    for name, want in man["sha256"].items():
        got = sha256_file(export / name)
        if got != want:
            raise RuntimeError(f"{export / name}: sha256 {got[:12]} != manifest {want[:12]}")
    bgr = cv2.imread(str(export / "frame0.png"), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(export / "mask0.png"), cv2.IMREAD_GRAYSCALE)
    depth = np.load(export / "depth0.npy").astype(np.float32)
    if bgr is None or mask is None:
        raise RuntimeError(f"{export}: unreadable frame0.png or mask0.png")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask = mask > 127
    if rgb.shape[:2] != mask.shape or depth.shape != mask.shape or not mask.any():
        raise RuntimeError(f"{export}: frame {rgb.shape}, mask {mask.shape} ({mask.sum()} px), "
                           f"depth {depth.shape}")
    return man, rgb, mask, depth


def pointmap_p3d(depth: np.ndarray, K: dict) -> np.ndarray:
    """(H, W, 3) float32 PyTorch3D-camera points (-x, -y, z) from OpenCV Z depth; NaN if invalid."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = depth.astype(np.float64)
    z = np.where(np.isfinite(z) & (z > 0), z, np.nan)
    x = (u - K["cx"]) / K["fx"] * z
    y = (v - K["cy"]) / K["fy"] * z
    return np.stack([-x, -y, z], -1).astype(np.float32)


def _focal_check(pmap: np.ndarray, K: dict) -> dict:
    """Focal recovered from the point map by MoGe's ``recover_focal_shift``, against K.

    The pipeline's own ``infer_intrinsics_from_pointmap`` unpacks ``shift, focal =
    recover_focal_shift(...)`` (a workaround for an older MoGe), but the installed moge 1.0.0
    returns ``(focal, shift)``, so its "focal" is the shift. Unused here (the layout
    post-optimisation is off); this check calls MoGe in the right order on the OpenCV points.
    """
    import torch
    from moge.utils.geometry_torch import recover_focal_shift
    pts = torch.from_numpy(pmap * np.array([-1, -1, 1], np.float32))[None]
    valid = torch.isfinite(pts).all(-1)
    focal, shift = recover_focal_shift(torch.nan_to_num(pts), valid)
    h, w = pmap.shape[:2]
    a = w / h
    fx = float(focal[0]) / 2 * (1 + a ** 2) ** 0.5 / a * w
    return {"fx_px_from_pointmap": round(fx, 2), "shift": float(shift[0]), "fx_export": K["fx"],
            "note": "MoGe recover_focal_shift on the given point map (assumes a centred "
                    "principal point); the pipeline's own intrinsics swap focal and shift"}


def worker_generate(export: Path, work: Path, probe: bool = False) -> int:
    _setup_worker_env()
    _block_network()
    t_start = time.perf_counter()
    import torch
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    mem = MemProbe(torch)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")
    import sam3d_objects  # noqa: F401  (kaolin stub; LIDRA_SKIP_INIT)
    from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform
    from pytorch3d.transforms import quaternion_to_matrix

    load_reports: list = []
    dino_overrides = {"repo_or_dir": str(DINO_HUB_DIR), "source": "local",
                      "backbone_kwargs": {"pretrained": False}}
    patches = _install_patches(load_reports, dino_overrides)

    man, rgb, mask, depth = load_inputs(export)
    rgba = np.concatenate([rgb, (mask.astype(np.uint8) * 255)[..., None]], -1)
    pmap = pointmap_p3d(depth, man["K"])
    if not np.isfinite(pmap[mask]).all(-1).any():
        raise RuntimeError("no finite point inside the mask")
    focal_check = _focal_check(pmap, man["K"])

    overrides = {"depth_model": None, "compile_model": False, "rendering_engine": "pytorch3d",
                 "workspace_dir": str(CKPT_DIR), "lazy_load_models": True, "device": "mps",
                 "dtype": "float16", "decode_formats": []}
    config = OmegaConf.load(CKPT_DIR / "pipeline.yaml")
    for k, v in overrides.items():
        config[k] = v
    mem.sample("start")
    t0 = time.perf_counter()
    pipeline = instantiate(config)
    t_construct = time.perf_counter() - t0
    mem.sample("constructed")

    captured: dict = {}
    orig_cp = pipeline.compute_pointmap

    def compute_pointmap(image, pointmap=None):
        out = orig_cp(image, pointmap)
        captured["intrinsics"] = out["intrinsics"].detach().float().cpu().numpy().tolist()
        return out

    pipeline.compute_pointmap = compute_pointmap

    def progress(event, **payload):
        label = payload.get("label")
        if event == "phase":
            mem.sample(f"phase: {label}")
            print(f"[generate] {time.perf_counter() - t_start:7.1f} s  {label}", flush=True)
        else:
            mem.sample()

    t0 = time.perf_counter()
    out = pipeline.run(
        rgba, None, seed=SEED, stage1_only=probe, free_stage_models=True,
        with_mesh_postprocess=False, with_texture_baking=False, with_layout_postprocess=False,
        use_vertex_color=False, stage1_inference_steps=STEPS, stage2_inference_steps=STEPS,
        pointmap=torch.from_numpy(pmap), decode_formats=[], fail_on_nan=True,
        return_pointmap=False, return_latents=False, progress_callback=progress)
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    t_run = time.perf_counter() - t0
    mem.sample("run done")

    q = out["rotation"].detach().float().cpu()
    tr = out["translation"].detach().float().cpu()
    sc = out["scale"].detach().float().cpu()
    R_q = quaternion_to_matrix(q)
    M = compose_transform(scale=sc, rotation=R_q, translation=tr).get_matrix()[0].double().numpy()
    T_p3d = M.T                               # column-vector local -> PyTorch3D camera
    coords = out["coords"].detach().cpu().numpy()
    voxels = (coords[:, 1:] / 64.0 - 0.5).astype(np.float32)
    np.save(work / "voxels.npy", voxels)
    if not probe:
        slat = out["slat"]
        torch.save({"feats": slat.feats.detach().cpu(), "coords": slat.coords.detach().cpu(),
                    "shape": slat.shape}, work / "slat.pt")
        n_slat = int(slat.feats.shape[0])
    else:
        n_slat = None
    info = {
        "stage": "generate", "probe": probe, "seed": SEED, "steps": {"stage1": STEPS, "stage2": STEPS},
        "device": "mps", "dtype": "float16",
        "layout_raw": {"rotation_wxyz": q.numpy().tolist(), "translation_p3d": tr.numpy().tolist(),
                       "scale": sc.numpy().tolist(),
                       "downsample_factor": float(out.get("downsample_factor", 1))},
        "T_local_to_p3d_col": T_p3d.tolist(),
        "n_voxels": int(len(coords)), "n_slat_voxels": n_slat,
        "inferred_intrinsics_normalized": captured.get("intrinsics"),
        "focal_check": focal_check,
        "image_size": list(mask.shape),
        "config_overrides": overrides, "dino_overrides": dino_overrides, "runtime_patches": patches,
        "load_reports": load_reports, "network_attempts": list(_NET_ATTEMPTS),
        "timing_s": {"construct": round(t_construct, 2), "run": round(t_run, 2),
                     "total": round(time.perf_counter() - t_start, 2)},
        "memory": mem.report(), "versions": _versions(torch),
        "env": {k: os.environ.get(k) for k in ENV_VARS},
    }
    write_json(work / "generate.json", info)
    print(f"[generate] done in {info['timing_s']['total']:.0f} s, mps peak "
          f"{info['memory']['mps_driver_allocated_peak_mb']:.0f} MB", flush=True)
    return 0


def worker_mesh(work: Path, device: str) -> int:
    _setup_worker_env()
    _block_network()
    t_start = time.perf_counter()
    import torch
    import trimesh
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    mem = MemProbe(torch)
    import sam3d_objects  # noqa: F401
    from sam3d_objects.model.io import load_model_from_checkpoint
    from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp
    from sam3d_objects.model.backbone.tdfy_dit.utils.postprocessing_utils import postprocess_mesh

    data = torch.load(work / "slat.pt", map_location="cpu", weights_only=False)
    slat = sp.SparseTensor(feats=data["feats"], coords=data["coords"])
    if not bool(torch.isfinite(slat.feats).all()):
        raise FloatingPointError("slat.pt contains NaN/Inf")
    n_vox = int(slat.feats.shape[0])
    if device not in ("cpu", "mps"):
        raise ValueError(f"mesh decode device {device!r}")

    # ply2glb.py load_mesh_decoder: fp32 (fp16 NaNs in the swin attention on MPS), strict load.
    cfg = OmegaConf.merge(OmegaConf.load(CKPT_DIR / "slat_decoder_mesh.yaml"),
                          OmegaConf.create({"device": device, "use_fp16": False}))
    mem.sample("start")
    t0 = time.perf_counter()
    decoder = instantiate(cfg)
    load_model_from_checkpoint(decoder, str(CKPT_DIR / "slat_decoder_mesh.ckpt"), strict=True,
                               device=device, state_dict_key=None)
    decoder = decoder.to(device).eval()
    mem.sample("decoder loaded")
    with torch.no_grad():
        res = decoder(slat.to(device))[0]
    if device == "mps":
        torch.mps.synchronize()
    t_decode = time.perf_counter() - t0
    mem.sample("decoded")
    v_raw = res.vertices.detach().float().cpu().numpy()
    f_raw = res.faces.detach().cpu().numpy()
    del decoder, res, slat
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if len(v_raw) == 0 or len(f_raw) == 0 or not np.isfinite(v_raw).all():
        raise RuntimeError(f"mesh decoder returned {len(v_raw)} vertices / {len(f_raw)} faces "
                           f"(finite: {bool(np.isfinite(v_raw).all())})")
    print(f"[mesh] decoded on {device} in {t_decode:.0f} s: {len(v_raw):,} v / {len(f_raw):,} f",
          flush=True)

    t0 = time.perf_counter()
    v, f = postprocess_mesh(v_raw, f_raw, verbose=True, **MESH_GLB_ARGS)
    m = trimesh.Trimesh(vertices=np.asarray(v, np.float64), faces=np.asarray(f, np.int64))
    v = np.asarray(m.vertices, np.float32)
    f = np.asarray(m.faces, np.int32)
    t_post = time.perf_counter() - t0
    mem.sample("postprocessed")
    if len(f) == 0 or not np.isfinite(v).all():
        raise RuntimeError(f"postprocessed mesh is empty or non-finite ({len(v)} v, {len(f)} f)")
    np.savez(work / "mesh.npz", vertices=v, faces=f)
    info = {"stage": "mesh", "decode_device": device, "n_slat_voxels": n_vox,
            "raw": {"n_vertices": int(len(v_raw)), "n_faces": int(len(f_raw))},
            "final": {"n_vertices": int(len(v)), "n_faces": int(len(f)),
                      "bbox_min": v.min(0).tolist(), "bbox_max": v.max(0).tolist()},
            "postprocess_args": MESH_GLB_ARGS,
            "timing_s": {"decode": round(t_decode, 2), "postprocess": round(t_post, 2),
                         "total": round(time.perf_counter() - t_start, 2)},
            "memory": mem.report(), "network_attempts": list(_NET_ATTEMPTS)}
    write_json(work / "mesh.json", info)
    print(f"[mesh] {len(v):,} v / {len(f):,} f after postprocess ({t_post:.0f} s)", flush=True)
    return 0


# --------------------------------------------------------------------------- smoke check (numpy)

def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def project(points: np.ndarray, K: dict, shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = shape
    z = points[:, 2]
    ok = np.isfinite(points).all(1) & (z > 1e-9)
    u = np.full(len(points), -1, np.int64)
    v = np.full(len(points), -1, np.int64)
    u[ok] = np.round(K["fx"] * points[ok, 0] / z[ok] + K["cx"]).astype(np.int64)
    v[ok] = np.round(K["fy"] * points[ok, 1] / z[ok] + K["cy"]).astype(np.int64)
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, ok


def silhouette_points(points, K, shape, radius: int = 2):
    """Projected-point silhouette dilated by ``radius`` px, and a min-Z buffer (NaN = empty)."""
    import cv2
    u, v, ok = project(points, K, shape)
    sil = np.zeros(shape, np.uint8)
    sil[v[ok], u[ok]] = 1
    zbuf = np.full(shape, np.inf)
    np.minimum.at(zbuf, (v[ok], u[ok]), points[ok, 2])
    if radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        sil = cv2.dilate(sil, k)
    zbuf[~np.isfinite(zbuf)] = np.nan
    return sil.astype(bool), zbuf, int(ok.sum())


def surface_zbuf(points, faces, K, shape, order: int = 4) -> np.ndarray:
    """Front-surface Z per pixel (NaN = empty) from points sampled on every triangle.

    A vertex z-buffer is biased on a coarse mesh: where no front vertex lands on a pixel, a
    back-side vertex fills it. Barycentric samples (``order`` 4: 15 per face) cover the surface.
    """
    b = np.array([(i, j, order - i - j) for i in range(order + 1) for j in range(order + 1 - i)],
                 float) / order
    tri = points[faces]                                       # (F, 3, 3)
    samples = np.einsum("sk,fkd->fsd", b, tri).reshape(-1, 3)
    u, v, ok = project(samples, K, shape)
    zbuf = np.full(shape, np.inf)
    np.minimum.at(zbuf, (v[ok], u[ok]), samples[ok, 2])
    zbuf[~np.isfinite(zbuf)] = np.nan
    return zbuf


def silhouette_faces(points, faces, K, shape):
    import cv2
    h, w = shape
    z = points[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([K["fx"] * points[:, 0] / z + K["cx"],
                       K["fy"] * points[:, 1] / z + K["cy"]], -1)
    tri = faces[(z[faces] > 1e-9).all(1)]
    sil = np.zeros(shape, np.uint8)
    pts = np.round(uv[tri] * 16).astype(np.int32)          # 4 fractional bits
    for p in pts:
        if (p[:, 0] < -16 * w).any() or (p[:, 0] > 32 * w).any() or \
                (p[:, 1] < -16 * h).any() or (p[:, 1] > 32 * h).any():
            continue
        cv2.fillConvexPoly(sil, p, 1, lineType=cv2.LINE_8, shift=4)
    return sil.astype(bool)


def pose_matrix(R, t, s) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = s * np.asarray(R)
    T[:3, 3] = t
    return T


def smoke_check(vertices, faces, voxels, T_p3d_col, R, t, s, K, mask, depth) -> dict:
    """IoU of the posed mesh's projected-vertex silhouette with mask0 and median Z ratio to depth0."""
    T = pose_matrix(R, t, s)
    P = vertices.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
    sil, _, n_in = silhouette_points(P, K, mask.shape, radius=2)
    zbuf = surface_zbuf(P, faces, K, mask.shape)
    sel = mask & np.isfinite(zbuf) & np.isfinite(depth) & (depth > 0)
    ratio = float(np.median(zbuf[sel] / depth[sel])) if sel.any() else None
    out = {"iou_vertices": round(_iou(sil, mask), 4), "vertex_dilate_px": 2,
           "depth_ratio_median": None if ratio is None else round(ratio, 4),
           "depth_ratio_method": "median over mask pixels of posed-mesh front-surface Z "
                                 "(15 barycentric samples per face, min-Z per pixel) / depth0",
           "depth_ratio_pixels": int(sel.sum()), "n_vertices_in_frame": n_in,
           "n_vertices": int(len(vertices)), "mask_px": int(mask.sum())}
    out["iou_faces"] = round(_iou(silhouette_faces(P, faces, K, mask.shape), mask), 4)
    if voxels is not None and len(voxels):
        Pv = voxels.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
        zmed = np.median(Pv[:, 2][Pv[:, 2] > 0]) if (Pv[:, 2] > 0).any() else 1.0
        rad = int(np.ceil(0.5 * K["fx"] * s / 64.0 / zmed)) + 1
        silv, _, _ = silhouette_points(Pv, K, mask.shape, radius=rad)
        out["iou_voxels"] = round(_iou(silv, mask), 4)
        out["voxel_dilate_px"] = rad
    # Diagnostics: the same check under conventions this script rejected.
    A = np.asarray(T_p3d_col)[:3, :3]
    tp = np.asarray(T_p3d_col)[:3, 3]
    rot_yup = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    alts = {
        "no_p3d_to_opencv_flip": (A, tp, vertices),
        "row_vector_R_not_transposed": (D_CV @ A.T, D_CV @ tp, vertices),
        "mesh_in_glb_yup_frame": (D_CV @ A, D_CV @ tp, vertices @ rot_yup),
    }
    out["alternatives_iou_vertices"] = {}
    for name, (Aa, ta, V) in alts.items():
        Pa = V.astype(np.float64) @ Aa.T + ta
        sa, _, _ = silhouette_points(Pa, K, mask.shape, radius=2)
        out["alternatives_iou_vertices"][name] = round(_iou(sa, mask), 4)
    return out


# --------------------------------------------------------------------------- parent (no torch)

def checkpoint_hashes() -> dict:
    """sha256 of every checkpoint file, cached in a sidecar keyed by size and mtime."""
    cached = read_json(CKPT_HASHES) if CKPT_HASHES.is_file() else {}
    out, changed = {}, False
    for p in sorted(CKPT_DIR.iterdir()):
        if not p.is_file():
            continue
        st = p.stat()
        c = cached.get(p.name)
        if c and c.get("size") == st.st_size and c.get("mtime_ns") == st.st_mtime_ns:
            out[p.name] = c
            continue
        t0 = time.perf_counter()
        out[p.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256_file(p)}
        changed = True
        print(f"hashed {p.name} ({st.st_size / 1e9:.2f} GB, {time.perf_counter() - t0:.0f} s)",
              flush=True)
    if changed or set(out) != set(cached):
        write_json(CKPT_HASHES, out)
    return out


def fork_commit() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(REPO_DIR), *a], capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError) as e:
        return {"commit": None, "error": str(e)}


def discover_jobs(export_root: Path, clips: list[str] | None) -> list[Path]:
    dirs = sorted(p.parent for p in Path(export_root).glob("*/*/manifest.json"))
    if clips is None:
        return dirs
    want = {c.replace("/", "__") for c in clips}
    found = [d for d in dirs if d.parent.name in want]
    missing = want - {d.parent.name for d in found}
    if missing:
        raise SystemExit(f"error: no export for {sorted(missing)} under {export_root} "
                         "(run scripts/img3d/export_exp10.py first)")
    return found


def settings_key(fork: dict) -> dict:
    return {"seed": SEED, "steps": {"stage1": STEPS, "stage2": STEPS},
            "fork_commit": fork.get("commit")}


def is_current(out: Path, manifest: dict, fork: dict) -> bool:
    try:
        meta = read_json(out / "meta.json")
    except (OSError, ValueError):
        return False
    if not (out / "mesh.npz").is_file() or not meta.get("finished_at"):
        return False
    if (out / "error.json").is_file():
        try:
            if read_json(out / "error.json").get("at", "") >= meta["finished_at"]:
                return False
        except (OSError, ValueError):
            return False
    return (meta.get("inputs_sha256") == manifest["sha256"]
            and meta.get("settings") == settings_key(fork))


class WorkerFailed(RuntimeError):
    def __init__(self, msg: str, cause: str, rc: int | None):
        super().__init__(msg)
        self.cause, self.rc = cause, rc


def run_worker(args: list[str], log, cwd: Path, timeout_s: float) -> tuple[int | None, bool]:
    """``(returncode, timed_out)``. On timeout the worker is killed (``subprocess.run``)."""
    env = os.environ.copy()
    env.update(ENV_VARS)
    log.write(f"\n===== {now_iso()} {' '.join(args)} (timeout {timeout_s:.0f} s)\n")
    log.flush()
    try:
        p = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), *args],
                           stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(cwd),
                           timeout=timeout_s)
    except subprocess.TimeoutExpired:
        log.write(f"\n===== {now_iso()} worker killed after the {timeout_s:.0f} s timeout\n")
        log.flush()
        return None, True
    return p.returncode, False


def _tail_since_marker(log_path: Path, n: int = 40) -> str:
    """Tail of the latest worker's output only (after the last ``=====`` header)."""
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return ""
    last = text.rfind("\n===== ")
    lines = text[last:].splitlines() if last >= 0 else text.splitlines()
    return "\n".join(lines[-n:])


def classify_failure(rc: int | None, timed_out: bool, tail: str) -> str:
    """``"timeout"``, ``"oom"`` or ``"error"`` for one worker attempt.

    Out of memory: an allocator message in the worker's own output (``OOM_PATTERNS``), or the
    worker killed by SIGKILL (-9, macOS's memory killer; our timeout is reported separately), or
    SIGABRT (-6, "Abort trap: 6") with a Metal/MPS message in the tail.
    """
    if timed_out:
        return "timeout"
    low = tail.lower()
    if any(re.search(pat, low) for pat in OOM_PATTERNS):
        return "oom"
    if rc == -9:
        return "oom"
    if rc == -6 and re.search(r"\bmtl|metal|\bmps\b", low):
        return "oom"
    return "error"


def _log_tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


OOM_PATTERNS = (
    r"mps backend out of memory",                 # torch MPS allocator RuntimeError
    r"\bout of memory\b",                          # torch allocator OutOfMemoryError
    r"can't allocate memory",                     # torch DefaultCPUAllocator
    r"not enough memory: you tried to allocate",  # torch CPU allocator
    r"insufficient memory",                       # Metal command buffer error
    r"outofmemory",                               # kIOGPUCommandBufferCallbackErrorOutOfMemory
)


def build_job(export: Path, cache_root: Path, ckpt: dict, fork: dict, force: bool,
              probe: bool = False) -> dict:
    """Build one cache. Never raises: every failure is written to ``error.json`` and returned.

    The attempt logs to ``_work/build.log``; on success it becomes ``build.log``, on failure
    ``build_failed.log`` (a finished cache's ``build.log`` is never overwritten by a failure).
    """
    # Workers run with cwd = the work dir, so every path they get must be absolute.
    export, cache_root = Path(export).resolve(), Path(cache_root).resolve()
    # From the export path alone, so a broken manifest still gets an error.json.
    clip_id, src = export.parent.name.replace("__", "/"), export.name
    out = Path(cache_root) / MODEL / export.parent.name / export.name
    t0 = time.perf_counter()
    stage, cause = "prepare", "error"
    work = out / "_work"
    log_path = work / "build.log"
    decode = {"device": None, "retry": None}
    try:
        manifest = read_json(export / "manifest.json")
        clip_id, src = manifest["clip_id"], manifest["mask_source"]
        if cache_dir(clip_id, src, cache_root) != out:
            raise RuntimeError(f"manifest says {clip_id} [{src}] but the export is at {export}")
        if not force and not probe and is_current(out, manifest, fork):
            return {"status": "skip", "clip_id": clip_id, "mask_source": src}
        out.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        with open(log_path, "w") as log:
            stage = "generate"
            rc, to = run_worker(["--worker", "generate", "--export", str(export), "--work", str(work)]
                                + (["--probe"] if probe else []), log, work, GENERATE_TIMEOUT_S)
            if rc != 0:
                cause = classify_failure(rc, to, _tail_since_marker(log_path))
                raise WorkerFailed(f"generate worker {'timed out' if to else f'exited with {rc}'}",
                                   cause, rc)
            gen = read_json(work / "generate.json")
            if probe:
                res = _probe_result(export, work, gen, manifest, clip_id, src, t0)
                log.close()
                os.replace(log_path, out / "probe.log")
                return res
            stage = "mesh"
            device = "cpu" if gen["n_slat_voxels"] >= CPU_DECODE_VOXELS else "mps"
            decode["device"] = device
            rc, to = run_worker(["--worker", "mesh", "--work", str(work), "--device", device], log,
                                work, MESH_MPS_TIMEOUT_S if device == "mps" else MESH_CPU_TIMEOUT_S)
            if rc != 0:
                first = classify_failure(rc, to, _tail_since_marker(log_path))
                if device == "mps" and first in ("oom", "timeout"):
                    decode.update(device="cpu", retry={
                        "from": "mps", "cause": first, "returncode": rc,
                        "log_tail": _tail_since_marker(log_path, 15)})
                    log.write(f"\n===== MPS mesh decode failed ({first}); retrying on the CPU "
                              "from the saved slat.pt\n")
                    rc, to = run_worker(["--worker", "mesh", "--work", str(work), "--device", "cpu"],
                                        log, work, MESH_CPU_TIMEOUT_S)
                    if rc != 0:
                        cause = classify_failure(rc, to, _tail_since_marker(log_path))
                        raise WorkerFailed(f"mesh worker failed on MPS ({first}) and on the CPU "
                                           f"({'timed out' if to else f'exit {rc}'})", cause, rc)
                else:
                    cause = first
                    raise WorkerFailed(f"mesh worker on {device} "
                                       f"{'timed out' if to else f'exited with {rc}'}", cause, rc)
        stage = "finalize"
        mesh_info = read_json(work / "mesh.json")
        mesh_info["decode_retry"] = decode["retry"]
        meta, smoke = _finalize(export, work, out, gen, mesh_info, manifest, ckpt, fork, t0)
        os.replace(log_path, out / "build.log")
        shutil.rmtree(work, ignore_errors=True)
        _record_runnable(cache_root, f"{clip_id} [{src}]", built=True)
        return {"status": "ok", "clip_id": clip_id, "mask_source": src,
                "build_ms": meta["build_ms"], "peak_mem_mb": meta["peak_mem_mb"], "smoke": smoke,
                "decode": decode}
    except Exception as e:  # noqa: BLE001 - every failure is recorded, the sweep goes on
        if isinstance(e, WorkerFailed):
            cause = e.cause
        tail = _tail_since_marker(log_path)
        err = {"error": f"{type(e).__name__}: {e}", "cause": cause, "oom": cause == "oom",
               "at": now_iso(), "stage": stage, "clip_id": clip_id, "mask_source": src,
               "decode": decode, "elapsed_s": round(time.perf_counter() - t0, 1),
               "log": None, "log_tail": tail, "traceback": traceback.format_exc()}
        try:
            out.mkdir(parents=True, exist_ok=True)
            if log_path.is_file():
                failed_log = out / ("probe_failed.log" if probe else "build_failed.log")
                os.replace(log_path, failed_log)
                err["log"] = failed_log.name
            if not probe:
                write_json(out / "error.json", err)
                if cause == "oom":
                    _record_runnable(cache_root, f"{clip_id} [{src}]", built=False,
                                     error=err["error"], stage=stage, tail=tail)
        except Exception as e2:  # noqa: BLE001
            err["record_error"] = f"{type(e2).__name__}: {e2}"
        return {"status": "failed", "clip_id": clip_id, "mask_source": src, "error": err["error"],
                "stage": stage, "cause": cause, "oom": cause == "oom",
                "elapsed_s": err["elapsed_s"]}


RUNNABLE_TRIED = [
    "fork's MPS settings: " + json.dumps({k: ENV_VARS[k] for k in (
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_ENABLE_MPS_FALLBACK")}),
    "fp16 storage of backbones (fork default on MPS), lazy model loading",
    "free_stage_models=True (each stage's models freed before the next)",
    "generate and mesh decode in separate processes",
    f"mesh decode on CPU for SLATs >= {CPU_DECODE_VOXELS} voxels; MPS decode out of memory or "
    "stalled -> retried on the CPU",
    f"quality Low ({STEPS} steps)"]


def _record_runnable(cache_root: Path, job: str, built: bool, error: str = "", stage: str = "",
                     tail: str = "") -> dict:
    """Accumulate per-job outcomes in ``_runnable.json``; ``runnable`` is derived, never last-wins.

    ``runnable``: true if any job has ever built; false if none has and at least one ran out of
    memory; null otherwise. ``built`` and ``oom`` keep one entry per job (latest), so a later
    success never erases an out-of-memory record and one job's OOM never hides other builds.
    """
    path = Path(cache_root) / MODEL / "_runnable.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rec: dict = {}
    if path.is_file():
        try:
            rec = read_json(path)
        except (OSError, ValueError):
            rec = {}
    built_l = rec.get("built") if isinstance(rec.get("built"), list) else []
    oom_l = rec.get("oom") if isinstance(rec.get("oom"), list) else []
    if "built" not in rec and rec.get("runnable") is True:     # pre-fix-round-1 record
        built_l = [{"job": str(rec.get("note", "unknown")).removesuffix(" built"),
                    "at": rec.get("at")}]
    if built:
        built_l = [b for b in built_l if b.get("job") != job] + [{"job": job, "at": now_iso()}]
    else:
        oom_l = [o for o in oom_l if o.get("job") != job] + [
            {"job": job, "at": now_iso(), "stage": stage, "error": error, "log_tail": tail}]
    runnable = True if built_l else (False if oom_l else None)
    rec = {"runnable": runnable,
           "rule": "true if any job built; false if none built and at least one ran out of memory",
           "updated_at": now_iso(), "machine": f"{platform.machine()} {platform.mac_ver()[0]}",
           "built": built_l, "oom": oom_l, "tried": RUNNABLE_TRIED}
    write_json(path, rec)
    return rec


def _layout_cv(gen: dict) -> tuple[np.ndarray, np.ndarray, float]:
    T = np.asarray(gen["T_local_to_p3d_col"], np.float64)
    A, t3 = T[:3, :3], T[:3, 3]
    s = float(np.cbrt(np.linalg.det(A)))
    R_p3d = A / s
    R = D_CV @ R_p3d
    t = D_CV @ t3
    if np.abs(R @ R.T - np.eye(3)).max() > 1e-4 or abs(np.linalg.det(R) - 1) > 1e-4:
        raise RuntimeError(f"layout rotation is not a rotation: det {np.linalg.det(R):.5f}")
    return R, t, s


def _load_check_inputs(export: Path, manifest: dict):
    import cv2
    mask = cv2.imread(str(export / "mask0.png"), cv2.IMREAD_GRAYSCALE) > 127
    depth = np.load(export / "depth0.npy").astype(np.float64)
    return mask, depth


def _probe_result(export, work, gen, manifest, clip_id, src, t0) -> dict:
    R, t, s = _layout_cv(gen)
    mask, depth = _load_check_inputs(export, manifest)
    vox = np.load(work / "voxels.npy")
    T = pose_matrix(R, t, s)
    P = vox.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
    zmed = np.median(P[:, 2][P[:, 2] > 0]) if (P[:, 2] > 0).any() else 1.0
    rad = int(np.ceil(0.5 * manifest["K"]["fx"] * s / 64.0 / zmed)) + 1
    sil, zbuf, n_in = silhouette_points(P, manifest["K"], mask.shape, radius=rad)
    sel = mask & np.isfinite(zbuf) & np.isfinite(depth) & (depth > 0)
    res = {"status": "probe", "clip_id": clip_id, "mask_source": src,
           "iou_voxels": round(_iou(sil, mask), 4), "voxel_dilate_px": rad,
           "depth_ratio_median_voxels": round(float(np.median(zbuf[sel] / depth[sel])), 4)
           if sel.any() else None,
           "pose": {"R": R.tolist(), "t": t.tolist(), "s": s},
           "inferred_intrinsics_normalized": gen.get("inferred_intrinsics_normalized"),
           "elapsed_s": round(time.perf_counter() - t0, 1), "generate": gen}
    write_json(work / "probe_result.json", res)
    return res


def _finalize(export, work, out, gen, mesh_info, manifest, ckpt, fork, t0):
    R, t, s = _layout_cv(gen)
    with np.load(work / "mesh.npz") as z:
        vertices, faces = z["vertices"].astype(np.float32), z["faces"].astype(np.int32)
    mask, depth = _load_check_inputs(export, manifest)
    voxels = np.load(work / "voxels.npy")
    smoke = smoke_check(vertices, faces, voxels, gen["T_local_to_p3d_col"], R, t, s,
                        manifest["K"], mask, depth)
    K = manifest["K"]
    intr = gen.get("inferred_intrinsics_normalized")
    inferred = None
    if intr is not None:
        a = np.asarray(intr, float).reshape(-1, 3, 3)[0]
        h, w = manifest["size"]
        inferred = {"normalized": a.tolist(), "fx_px": a[0, 0] * w, "fy_px": a[1, 1] * h,
                    "cx_px": a[0, 2] * w, "cy_px": a[1, 2] * h,
                    "export_K": {k: K[k] for k in ("fx", "fy", "cx", "cy")},
                    "note": "the pipeline's infer_intrinsics_from_pointmap; its focal is MoGe's "
                            "shift (return-order mismatch with moge 1.0.0), see focal_check"}
    build_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    mems = [gen["memory"], mesh_info["memory"]]
    peak = {"mps_driver_allocated": max(m["mps_driver_allocated_peak_mb"] for m in mems),
            "process_rss": max(m["rss_peak_mb"] for m in mems),
            "kind": "max over the generate and mesh processes; MPS = torch.mps."
                    "driver_allocated_memory() sampled at every pipeline callback (each diffusion "
                    "step and phase) and stage boundary; RSS = getrusage ru_maxrss",
            "generate": {k: gen["memory"][k] for k in ("mps_driver_allocated_peak_mb", "rss_peak_mb")},
            "mesh": {k: mesh_info["memory"][k] for k in ("mps_driver_allocated_peak_mb", "rss_peak_mb")}}
    used = ["pipeline.yaml", "ss_generator.yaml", "ss_generator.ckpt", "ss_decoder.yaml",
            "ss_decoder.ckpt", "slat_generator.yaml", "slat_generator.ckpt",
            "slat_decoder_mesh.yaml", "slat_decoder_mesh.ckpt"]
    meta = {
        "model": MODEL, "fork_url": FORK_URL, "fork_commit": fork.get("commit"),
        "fork_dirty": fork.get("dirty"),
        "dinov2_hub_commit": DINO_HUB_COMMIT,
        "checkpoints_dir": str(CKPT_DIR.relative_to(GEOMETRY)),
        "checkpoints_used": {n: ckpt[n]["sha256"] for n in used if n in ckpt},
        "checkpoints_all": {n: {"sha256": c["sha256"], "size": c["size"]} for n, c in ckpt.items()},
        "seed": SEED, "steps": {"stage1": STEPS, "stage2": STEPS}, "quality": "Low",
        "settings": settings_key(fork),
        "device": {"pipeline": "mps", "dtype": "float16 (backbones stored fp16)",
                   "mesh_decode": mesh_info["decode_device"] + " fp32"},
        "decode_device": mesh_info["decode_device"],
        "decode_retry": mesh_info.get("decode_retry"),
        "cpu_decode_voxels": CPU_DECODE_VOXELS,
        "python_version": gen["versions"]["python"], "torch_version": gen["versions"]["torch"],
        "versions": gen["versions"],
        "build_ms": build_ms,
        "stage_s": {"generate": gen["timing_s"], "mesh": mesh_info["timing_s"]},
        "peak_mem_mb": peak,
        "pose_available": True, "pose_convention": CONVENTION,
        "layout_raw": gen["layout_raw"],
        "inputs_sha256": manifest["sha256"], "export_dir": str(export.relative_to(GEOMETRY))
        if export.is_relative_to(GEOMETRY) else str(export),
        "K": K, "image_size": manifest["size"],
        "inferred_intrinsics": inferred, "focal_check": gen.get("focal_check"),
        "mesh": {"source": "slat_decoder_mesh (fp32) + postprocess_mesh as the fork's mesh.glb "
                           "(ply2glb.py -> to_glb), local decoder frame (z-up), no texture",
                 "raw": mesh_info["raw"], "final": mesh_info["final"],
                 "postprocess_args": mesh_info["postprocess_args"],
                 "n_stage1_voxels": gen["n_voxels"], "n_slat_voxels": gen["n_slat_voxels"]},
        "skipped": ["MoGe depth model (Depth Pro point map given)", "rembg (export mask used)",
                    "gaussian decode, splat.ply", "UV unwrap and texture baking",
                    "game mesh (mesh_game.*)", "layout post-optimisation (off in the fork's CLI)",
                    "torch.compile (compile_model false)"],
        "config_overrides": gen["config_overrides"], "dino_overrides": gen["dino_overrides"],
        "runtime_patches": gen["runtime_patches"], "load_reports": gen["load_reports"],
        "network_attempts": gen["network_attempts"] + mesh_info["network_attempts"],
        "env": gen["env"],
        "smoke_check": smoke,
    }
    # Replace the cache: meta.json (the completeness marker) goes first and comes back last.
    for name in ("meta.json", "pose.json"):
        if (out / name).exists():
            (out / name).unlink()
    write_json(out / "pose.json", {"R": R.tolist(), "t": t.tolist(), "s": s, "convention": CONVENTION})
    shutil.copyfile(work / "voxels.npy", out / "stage1_voxels.npy")
    tmp = out / "mesh.tmp.npz"
    np.savez(tmp, vertices=vertices, faces=faces)
    os.replace(tmp, out / "mesh.npz")
    meta["finished_at"] = now_iso()
    write_json(out / "meta.json", meta)
    err = out / "error.json"
    if err.exists():
        err.unlink()
    return meta, smoke


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--exp10", action="store_true", help="every export under data/exports/img3d")
    g.add_argument("--clips", nargs="+", help="clip ids (all their exported mask sources)")
    ap.add_argument("--force", action="store_true", help="rebuild complete caches")
    ap.add_argument("--probe", action="store_true",
                    help="stage 1 only: pose + voxel silhouette check, nothing cached")
    ap.add_argument("--export-root", type=Path, default=EXPORT_ROOT)
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--worker", choices=["generate", "mesh"], help=argparse.SUPPRESS)
    ap.add_argument("--export", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--device", choices=["cpu", "mps"], help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    args.export_root, args.cache_root = args.export_root.resolve(), args.cache_root.resolve()
    if args.worker == "generate":
        return worker_generate(args.export, args.work, probe=args.probe)
    if args.worker == "mesh":
        return worker_mesh(args.work, args.device)
    if not (args.exp10 or args.clips):
        ap.error("one of --exp10 or --clips is required")

    jobs = discover_jobs(args.export_root, None if args.exp10 else args.clips)
    print(f"{now_iso()} sam3d pre-pass: {len(jobs)} job(s); seed {SEED}, {STEPS} steps; "
          f"env {json.dumps({k: ENV_VARS[k] for k in ENV_VARS if k != 'TORCH_HOME'})}", flush=True)
    fork = fork_commit()
    ckpt = checkpoint_hashes()
    n_fail = 0
    for export in jobs:
        try:
            r = build_job(export, args.cache_root, ckpt, fork, args.force, probe=args.probe)
        except Exception as e:  # noqa: BLE001 - build_job records its own failures; belt and braces
            r = {"status": "failed", "clip_id": str(export), "mask_source": "?", "stage": "?",
                 "cause": "error", "oom": False, "elapsed_s": 0.0,
                 "error": f"{type(e).__name__}: {e}"}
        tag = f"{r['clip_id']} [{r['mask_source']}]"
        if r["status"] == "skip":
            print(f"{now_iso()} skip {tag}: current cache", flush=True)
        elif r["status"] == "probe":
            print(f"{now_iso()} probe {tag}: {r['elapsed_s']:.0f} s, voxel IoU {r['iou_voxels']}, "
                  f"voxel depth ratio {r['depth_ratio_median_voxels']}", flush=True)
        elif r["status"] == "ok":
            m, sc = r["peak_mem_mb"], r["smoke"]
            print(f"{now_iso()} ok {tag}: {r['build_ms'] / 1000:.0f} s, MPS peak "
                  f"{m['mps_driver_allocated']:.0f} MB, RSS peak {m['process_rss']:.0f} MB, "
                  f"IoU {sc['iou_vertices']} (faces {sc['iou_faces']}), depth ratio "
                  f"{sc['depth_ratio_median']}, mesh decode {r['decode']['device']}"
                  f"{' (retried after MPS ' + r['decode']['retry']['cause'] + ')' if r['decode']['retry'] else ''}",
                  flush=True)
        else:
            n_fail += 1
            print(f"{now_iso()} FAILED {tag} at {r['stage']} after {r['elapsed_s']:.0f} s: "
                  f"{r['error']} [cause: {r['cause']}]", flush=True)
    print(f"{now_iso()} done: {len(jobs) - n_fail} ok or skipped, {n_fail} failed", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
