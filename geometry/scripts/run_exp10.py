"""Run Experiment 10: a complete image-to-3D mesh built once at startup, tracked with PnP.

Usage from ``geometry/``::

    python scripts/run_exp10.py --tune       # Task X7 Step 2: nudge grid and fit-threshold check
    python scripts/run_exp10.py --all        # timing, then quality (needs the tuning file)
    python scripts/run_exp10.py --timing
    python scripts/run_exp10.py --quality
    python scripts/run_exp10.py --explore-ungated   # exploratory, never a headline row (R20)
    python scripts/report.py --exp exp10

The SAM 3D Objects pre-pass (``scripts/img3d/prepass_sam3d.py``) must have run: it writes one
mesh per (clip, mask source) under ``data/cache/img3d/sam3d/``. A missing or failed build is not
skipped: the method reports ``failed (build)`` on every frame and the row stays in every table.

Conditions per ``EVAL_MATRIX["exp10"]`` clip and mask source:

- ``img3d_sam3d_fixed`` and ``img3d_sam3d_nudge`` (``Img3DMethod``; the nudge's sigma and cap are
  the tuned values from ``data/cache/exp10_tuning.json``, passed to the constructor);
- ``pnp_tri`` (Exp 3's tracker with triplanar coordinates, Depth Pro surface);
- ``memory_keyframes_triggered`` (Exp 5, frozen trigger parameters);
- ``oracle_pnp_tri_gt_mesh``: ``pnp_tri`` on the true mesh (``controls["gt_mesh"]``), only on clips
  with a true mesh, labelled ``oracle`` (and ``control``) in its run label. Never a headline row.

Every quality run has ``hidden_side=True``. After each ``Img3DMethod`` quality run the script calls
``export_meshes`` and writes ``shape.json`` (``shape_error`` of the startup mesh and, for
``nudge``, of the final mesh's first ``n_startup_vertices`` vertices and the faces among them, so
Exp 5 extension faces are not scored) and ``stretch.json`` (``mesh_stretch`` of those vertices
against the startup mesh). Shape uses the run's ``hidden_side.similarity`` to map method units
into the true frame-0 camera frame; the true mesh is read here and inside metrics only.

Stages:

- ``--tune``: on the tuning clip (``synthetic/asymmetric_turn_return_seed0``, mask ``gt``):
  the fit-threshold check (the registration's fitness and silhouette IoU against
  ``FIT_MIN_FITNESS`` / ``FIT_MIN_IOU``, plus a 180-degree flipped start that the gates must
  reject), then the 3x3 nudge grid. The grid point with the lowest ``hidden0`` error median
  wins; within the histogram's 0.5% precision, the lower ``logarea_abs_p95`` wins. The tuning
  file is written only when the fit passes and a grid point is selected, and an existing one is
  never overwritten without ``--force``. It decides the nudge
  constants only; a failing fit check is reported for a ruling (Task X7), never changed here.
  Tuning runs go to ``runs/exp10_tune/`` and use the DeferredWorker's default delay (no timing
  exists yet), unlike quality's measured nominals: the tuning file states this mismatch.
- ``--timing``: ``run_realtime`` (thread worker, 3 repeats) for every non-oracle condition,
  gated once on an idle host (exit 2 if the gate refuses) (Exp 5's R19 gate, which also refuses while a ``prepass`` runs) and
  kept awake with ``caffeinate`` for the batch.
- ``--quality``: ``run_offline`` (DeferredWorker) with the job nominals measured by the timing
  runs. A job-running condition without a timing run is ``skipped`` (run ``--timing`` first).
- ``--all``: timing, then quality. Like ``--timing`` and ``--quality`` it needs the tuning file;
  ``--tune`` is run on its own first, because its fit check is reviewed before anything is frozen.

- ``--explore-ungated`` (ruling R20; exploratory, never in the headline tables): offline quality
  runs of ``img3d_sam3d_fixed_ungated`` and ``img3d_sam3d_nudge_ungated``, ``Img3DMethod`` with
  both registration gates at 0.0, on the (clip, mask) pairs whose img3d rows were
  ``failed (fit)`` in the newest ``--all`` manifest (every non-synthetic clip and mask if there
  is none). Nudge settings from the tuning file. Job nominals as ``--quality`` reads them, from
  the headline img3d timing run; when it completed no job (its fit failed), the same clip and
  mask's ``memory_keyframes_triggered`` nominals, and the choice is recorded
  (``nominal_kind``). Same ``hidden_side``, ``export_meshes``, ``shape.json`` and
  ``stretch.json`` as ``--quality``, plus ``overlay_frame0.png`` (the posed startup mesh over
  ``frame0.png`` with the mask outline; also copied to ``runs/exp10/overlays/``). Its manifest is
  ``manifest_explore_<time>.json`` with mode ``explore_ungated``; its labels and method names end
  ``_ungated``.

Each invocation writes ``runs/exp10/manifest_<mode>_<time>.json`` with one row per (clip, mask,
condition) and its status: ``ok``, ``failed (build)``, ``failed (fit)``, ``skipped`` (with a
reason), ``error`` or ``not run``. Complete runs are reused unless ``--no-skip-done``: same label,
same nominals, and for ``Img3DMethod`` rows the same pre-pass cache (``img3d_cache_stamp.json``).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wrap3d.camera import transform
from wrap3d.depth import ALLOW_DOWNLOAD_ENV
from wrap3d.exp2.harness import true_object_mesh, true_pose
from wrap3d.img3d_cache import CACHE_ROOT_IMG3D, cache_dir
from wrap3d.mesh import Mesh
from wrap3d.methods import FROZEN_TRIGGER_PARAMETERS, Img3DMethod, MemoryMethod, PnPMethod
from wrap3d.metrics import mesh_stretch, shape_error
from wrap3d.metrics.hidden_side import ERR_BIN_RATIO
from wrap3d.runner.matrix import EVAL_MATRIX, ClipSpec, available_mask_sources, load_spec
from wrap3d.runner.offline import RunConfig, run_offline
from wrap3d.runner.realtime import run_realtime
from wrap3d.runner.runlog import RUNS_DIR, git_info, write_json

EXPERIMENT = "exp10"
TUNE_EXPERIMENT = "exp10_tune"
PROTOCOL = "exp10-img3d-v1"
MODEL = "sam3d"
REPEATS = 3
# user decision 2026-12-04: the machine is in use during Exp 10 timing; the process markers still apply
TIMING_MAX_LOAD = 8.0
TUNING_CLIP = "synthetic/asymmetric_turn_return_seed0"
TUNING_MASK = "gt"
NUDGE_SIGMA_GRID = (0.02, 0.05, 0.10)
NUDGE_CAP_GRID = (0.01, 0.02, 0.05)
TUNING_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache" / "exp10_tuning.json"
# Grid points whose hidden0 medians differ by less than the histogram's precision are tied.
TIE_REL = ERR_BIN_RATIO - 1.0
ORACLE = "oracle_pnp_tri_gt_mesh"
NO_TRUE_MESH = "undefined (no true mesh)"
STAMP_NAME = "img3d_cache_stamp.json"
SHAPE_NAME = "shape.json"
STRETCH_NAME = "stretch.json"
STATUS_OK = "ok"
FAILED_STATUSES = ("failed (build)", "failed (fit)")
SELECTION_RULE = (
    "Lowest hidden0 error median (tiles) on the tuning clip; grid points within "
    f"{TIE_REL:.3%} of the best (the hidden-side histogram's precision) are tied, and the tie "
    "goes to the lower logarea_abs_p95 (stretch of the final mesh's startup vertices), then "
    "the smaller sigma, then the smaller cap. Rows that failed or have no finite hidden0 "
    "median are not candidates.")
TUNING_WORKER_TIMING = (
    "mismatch: every grid point is tuned with the DeferredWorker's default delay (no timing "
    "exists before tuning), while quality runs use the nominals measured by the timing runs. "
    "The nudge job's cost depends on sigma (X5 measured about 66, 227 and 794 ms per job at "
    "sigma 0.02, 0.05 and 0.10), so under measured arrival times a different (sigma, cap) "
    "could win. Flagged for the Task X7 ruling; not corrected here.")
EXPLORE_MODE = "explore_ungated"
UNGATED_GATES = {"fit_min_fitness": 0.0, "fit_min_iou": 0.0}
EXPLORE_LABEL_TAIL = "registration gates off (fitness 0, IoU 0) / explore_ungated"
EXPLORE_NOTE = ("Exploratory (ruling R20): Img3DMethod with both registration gates at 0.0 on the "
                "clips whose headline img3d rows were failed (fit). Never a headline row; the "
                "headline result stands. With gates at 0 the model-pose attempt always passes, so "
                "the multistart search never runs when the cache has a pose.")
EXPORT_ROOT = Path(__file__).resolve().parents[1] / "data" / "exports" / "img3d"
OVERLAY_NAME = "overlay_frame0.png"
FLIP_NOTE = ("the accepted fit rotated 180 degrees about the camera y axis through the model "
             "origin, given to register_prediction as the model pose; the gates must reject it "
             "(pose_fit.failed_gates non-empty)")


class TuningMissing(RuntimeError):
    """No usable tuning file for ``--timing``/``--quality``/``--all``, or ``--tune`` would
    overwrite a frozen one without ``--force``."""


# --- conditions -------------------------------------------------------------------------

@dataclass(frozen=True)
class Condition:
    name: str                        # the row's name in the manifest and the report
    kind: str                        # "img3d", "pnp_tri", "memory" or "oracle"
    correction: str | None = None    # img3d only
    ungated: bool = False            # img3d only: registration gates at 0 (R20, exploratory)

    @property
    def headline_name(self) -> str:
        """The gated condition this one explores (itself when not ungated)."""
        return self.name.removesuffix("_ungated") if self.ungated else self.name

    @property
    def is_oracle(self) -> bool:
        return self.kind == "oracle"

    @property
    def is_img3d(self) -> bool:
        return self.kind == "img3d"

    @property
    def jobs(self) -> bool:
        """Submits depth/keyframe jobs, so its quality run needs a measured nominal."""
        return self.kind in ("img3d", "memory")

    @property
    def timed(self) -> bool:
        return not self.is_oracle

    def label(self, mask: str, spec: ClipSpec, intrinsics: str,
              nudge: dict | None = None) -> str:
        depth = "gt_mesh" if self.is_oracle else "depthpro"
        text = (f"{mask} / {spec.landmark_source} / {depth} / K={intrinsics} / "
                f"Experiment 10 / {PROTOCOL}")
        if self.is_oracle:
            text += " / oracle / control"
        if self.correction == "nudge":
            nudge = nudge or {}
            text += (f" / sigma {nudge.get('nudge_sigma_frac'):g} "
                     f"cap {nudge.get('nudge_cap_frac'):g}")
        if self.ungated:
            text += f" / {EXPLORE_LABEL_TAIL}"
        return text

    def method(self, mask: str, cache_root: Path, nudge: dict | None = None):
        if self.is_img3d:
            kwargs = dict(nudge or {}) if self.correction == "nudge" else {}
            if self.ungated:
                kwargs.update(UNGATED_GATES)
            return Img3DMethod(MODEL, self.correction, mask, cache_root=cache_root, **kwargs)
        if self.kind == "memory":
            return MemoryMethod("keyframes", schedule="triggered",
                                trigger_parameters=dict(FROZEN_TRIGGER_PARAMETERS),
                                depth_source="depthpro", seed=0)
        depth = "gt_mesh" if self.is_oracle else "depthpro"
        return PnPMethod(depth_source=depth, mapping="triplanar", seed=0)


CONDITIONS = (
    Condition(f"img3d_{MODEL}_fixed", "img3d", "fixed"),
    Condition(f"img3d_{MODEL}_nudge", "img3d", "nudge"),
    Condition("pnp_tri", "pnp_tri"),
    Condition("memory_keyframes_triggered", "memory"),
    Condition(ORACLE, "oracle"),
)
CONDITION_BY_NAME = {c.name: c for c in CONDITIONS}
# Exploratory only (R20): never in CONDITIONS, so never in a headline manifest row.
EXPLORE_CONDITIONS = (
    Condition(f"img3d_{MODEL}_fixed_ungated", "img3d", "fixed", ungated=True),
    Condition(f"img3d_{MODEL}_nudge_ungated", "img3d", "nudge", ungated=True),
)
EXPLORE_CONDITION_BY_NAME = {c.name: c for c in EXPLORE_CONDITIONS}


def intrinsics_mode(spec: ClipSpec) -> str:
    """As Exps 3, 5 and 9: the dataset K where the clip has one."""
    return "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"


def _config(spec: ClipSpec, mask: str, label: str, intrinsics: str, *,
            experiment: str = EXPERIMENT, nominal_ms: dict | None = None,
            controls: dict | None = None) -> RunConfig:
    return RunConfig(
        experiment=experiment, mask_source=mask, landmark_source=spec.landmark_source,
        seed=0, write_videos=False, label=label, intrinsics_mode=intrinsics,
        depth_source=None if controls else "depthpro", controls=dict(controls or {}),
        nominal_ms=dict(nominal_ms or {}), hidden_side=True)


def has_true_mesh(clip) -> bool:
    """Whether the clip has a true mesh and dense ground truth (oracle row, shape error)."""
    if clip.dense_gt is None:
        return False
    try:
        true_object_mesh(clip)
    except ValueError:
        return False
    return True


def true_mesh_c0(clip) -> Mesh:
    """The true mesh at the true frame-0 pose (the oracle control and the shape metric only)."""
    mesh = true_object_mesh(clip)
    return Mesh(transform(true_pose(clip, 0), mesh.vertices), mesh.faces)


def oracle_controls(clip) -> dict:
    return {"gt_mesh": true_mesh_c0(clip)}


# --- the pre-pass cache stamp ------------------------------------------------------------

def cache_stamp(clip_id: str, mask: str, cache_root: Path) -> dict:
    """What the pre-pass cache held when a run used it: reuse needs the same stamp."""
    folder = cache_dir(MODEL, clip_id, mask, root=cache_root)
    stamp = {"cache_dir": str(folder), "mesh": (folder / "mesh.npz").is_file()}
    for name, keys in (("meta.json", ("finished_at", "build_ms", "peak_mem_mb",
                                      "decode_device")),
                       ("error.json", ("at", "error"))):
        path = folder / name
        doc = None
        if path.is_file():
            try:
                doc = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                doc = {"unreadable": f"{type(exc).__name__}: {exc}"}
        stamp[name.removesuffix(".json")] = (
            None if doc is None else {k: doc.get(k) for k in (*keys, "unreadable") if k in doc})
    return stamp


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _stamp_matches(run_dir: Path, stamp: dict) -> bool:
    return _read_json(Path(run_dir) / STAMP_NAME) == json.loads(json.dumps(stamp))


# --- shape and stretch -------------------------------------------------------------------

def _load_mesh(path: Path) -> Mesh:
    with np.load(path) as z:
        return Mesh(np.asarray(z["vertices"], float), np.asarray(z["faces"], np.int64))


def startup_part(final: Mesh, n_startup: int) -> Mesh:
    """The final mesh's first ``n_startup`` vertices and the faces among them: the predicted
    mesh as nudged, without Exp 5's surface extensions (appended after it)."""
    faces = np.asarray(final.faces)
    keep = (faces < n_startup).all(axis=1)
    return Mesh(np.asarray(final.vertices)[:n_startup], faces[keep])


def write_shape_files(run_dir: Path, clip) -> tuple[dict, dict]:
    """``shape.json`` and ``stretch.json`` for an ``Img3DMethod`` quality run directory.

    Reads ``mesh_status.json`` and the exported meshes (``export_meshes``), ``run.json`` (the
    correction) and ``metrics.json`` (``hidden_side.similarity``). A failed run, a clip without
    a true mesh, or a run without a similarity gets ``undefined`` with the reason.
    """
    run_dir = Path(run_dir)
    status_doc = _read_json(run_dir / "mesh_status.json")
    if status_doc is None:
        raise FileNotFoundError(f"{run_dir}: no mesh_status.json (export_meshes not called)")
    run = _read_json(run_dir / "run.json") or {}
    metrics = _read_json(run_dir / "metrics.json") or {}
    correction = (run.get("method_params") or {}).get("correction")
    status = status_doc.get("status")
    base = {"method": status_doc.get("method"), "status": status, "correction": correction}
    shape, stretch = dict(base), dict(base)
    if status != STATUS_OK:
        shape["undefined"] = stretch["undefined"] = status
    else:
        startup = _load_mesh(run_dir / "mesh_startup.npz")
        final = _load_mesh(run_dir / "mesh_final.npz")
        n0 = int(status_doc["n_startup_vertices"])
        if n0 != len(startup.vertices):
            raise ValueError(f"{run_dir}: n_startup_vertices {n0} != startup mesh "
                             f"{len(startup.vertices)} vertices")
        scope = ("final mesh restricted to its first n_startup_vertices vertices and the faces "
                 "among them (Exp 5 extension faces and vertices excluded)")
        stretch.update(scope=scope, n_startup_vertices=n0,
                       n_final_vertices=len(final.vertices),
                       final=mesh_stretch(startup.vertices, final.vertices[:n0], startup.faces))
        hidden = metrics.get("hidden_side")
        similarity = (hidden or {}).get("similarity")
        if not has_true_mesh(clip):
            shape["undefined"] = NO_TRUE_MESH
        elif similarity is None or similarity.get("matrix") is None:
            shape["undefined"] = ("no hidden-side similarity (frame-0 fit of the method's "
                                  "coordinates to the truth failed)")
        else:
            S = np.asarray(similarity["matrix"], float)
            gt0 = clip.dense_gt.frame(0)
            depth0 = np.where(np.asarray(gt0.visible, bool), gt0.depth, np.nan)
            truth = true_mesh_c0(clip)
            shape.update(similarity=similarity,
                         startup=shape_error(startup, truth, S, clip.K, depth0))
            if correction == "nudge":
                shape.update(final=shape_error(startup_part(final, n0), truth, S, clip.K, depth0),
                             final_scope=scope, n_startup_vertices=n0)
    write_json(run_dir / SHAPE_NAME, shape)
    write_json(run_dir / STRETCH_NAME, stretch)
    return shape, stretch


# --- tuning file ---------------------------------------------------------------------------

def _fit_thresholds() -> dict:
    from wrap3d import img3d_register
    return {"min_fitness": img3d_register.FIT_MIN_FITNESS,
            "min_iou": img3d_register.FIT_MIN_IOU}


def require_tuning(path: Path = TUNING_CACHE) -> dict:
    """The frozen nudge constants as ``Img3DMethod`` keyword arguments; raises
    ``TuningMissing`` if the tuning file is missing, incomplete or stale."""
    path = Path(path)
    if not path.is_file():
        raise TuningMissing(f"no Exp 10 tuning file at {path}: run `run_exp10.py --tune` first "
                            "(Task X7 Step 2)")
    doc = _read_json(path)
    if doc is None:
        raise TuningMissing(f"Exp 10 tuning file {path} is unreadable: re-run --tune")
    selected = doc.get("selected") or {}
    sigma, cap = selected.get("nudge_sigma_frac"), selected.get("nudge_cap_frac")
    if sigma not in NUDGE_SIGMA_GRID or cap not in NUDGE_CAP_GRID:
        raise TuningMissing(f"Exp 10 tuning file {path} has no selected grid point: re-run --tune")
    if not (doc.get("fit_check") or {}).get("passed"):
        raise TuningMissing(f"Exp 10 tuning file {path}: the fit check did not pass")
    if doc.get("fit_thresholds") != _fit_thresholds():
        raise TuningMissing(f"Exp 10 tuning file {path} was made with fit thresholds "
                            f"{doc.get('fit_thresholds')}, now {_fit_thresholds()}: re-run --tune")
    return {"nudge_sigma_frac": float(sigma), "nudge_cap_frac": float(cap)}


def select_nudge(candidates: list[dict]) -> dict | None:
    """The selection rule (``SELECTION_RULE``) over ``{sigma, cap, status, hidden0_err_median,
    logarea_abs_p95}`` rows; None if no row qualifies."""
    def finite(v):
        return v is not None and isinstance(v, (int, float)) and math.isfinite(v)

    ok = [c for c in candidates if c.get("status") == STATUS_OK
          and finite(c.get("hidden0_err_median"))]
    if not ok:
        return None
    best = min(c["hidden0_err_median"] for c in ok)
    tied = [c for c in ok if c["hidden0_err_median"] <= best * (1.0 + TIE_REL)]
    return min(tied, key=lambda c: (c["logarea_abs_p95"] if finite(c.get("logarea_abs_p95"))
                                    else math.inf, c["nudge_sigma_frac"], c["nudge_cap_frac"]))


# --- the R19 gate and the runs folder ----------------------------------------------------------

def _exp5():
    """``run_exp5`` (shared R19 gate with the ``"prepass"`` marker), loaded by path."""
    if "run_exp5" in sys.modules:
        return sys.modules["run_exp5"]
    path = Path(__file__).with_name("run_exp5.py")
    spec = importlib.util.spec_from_file_location("run_exp5", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_exp5"] = module
    spec.loader.exec_module(module)
    return module


def _assert_timing_host_idle() -> None:
    _exp5()._assert_timing_host_idle(max_load=TIMING_MAX_LOAD)


def _caffeinate() -> subprocess.Popen | None:
    """Keep the machine awake while this process lives (macOS ``caffeinate -w``)."""
    exe = shutil.which("caffeinate")
    if exe is None:
        return None
    return subprocess.Popen([exe, "-i", "-w", str(os.getpid())],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _run_folder(root: Path, experiment: str, clip_id: str, method_name: str) -> Path:
    return Path(root) / experiment / clip_id.replace("/", "__") / method_name


def _latest_realtime(root: Path, clip_id: str, method_name: str, label: str,
                     stamp: dict | None) -> Path | None:
    for run_dir in sorted((p for p in _run_folder(root, EXPERIMENT, clip_id, method_name)
                           .glob("*") if p.is_dir()), key=lambda p: p.name, reverse=True):
        doc = _read_json(run_dir / "realtime.json")
        if doc is None:
            continue
        if (doc.get("method") == method_name and doc.get("clip_id") == clip_id
                and doc.get("repeats") == REPEATS and doc.get("worker_kind") == "thread"
                and (doc.get("config") or {}).get("label") == label
                and (stamp is None or _stamp_matches(run_dir, stamp))):
            return run_dir
    return None


def _latest_quality(root: Path, experiment: str, clip_id: str, method_name: str, label: str,
                    nominal_ms: dict, stamp: dict | None) -> Path | None:
    for run_dir in sorted((p for p in _run_folder(root, experiment, clip_id, method_name)
                           .glob("*") if p.is_dir()), key=lambda p: p.name, reverse=True):
        run = _read_json(run_dir / "run.json")
        if run is None or not (run_dir / "metrics.json").is_file():
            continue
        cfg = run.get("config") or {}
        if (run.get("status") == "complete" and run.get("method") == method_name
                and run.get("clip_id") == clip_id and cfg.get("label") == label
                and cfg.get("hidden_side") is True
                and (cfg.get("nominal_ms") or {}) == (nominal_ms or {})
                and (stamp is None or (_stamp_matches(run_dir, stamp)
                                       and (run_dir / "mesh_status.json").is_file()))):
            return run_dir
    return None


def run_status(doc: dict | None, cond: Condition) -> str:
    """``ok``, ``failed (build)`` or ``failed (fit)`` from a run.json / realtime.json."""
    if not cond.is_img3d:
        return STATUS_OK
    status = ((doc or {}).get("method_params") or {}).get("status")
    return status if status in FAILED_STATUSES else (STATUS_OK if status == STATUS_OK
                                                     else f"unknown ({status})")


# --- manifest ----------------------------------------------------------------------------------

def _save_manifest(path: Path, manifest: dict) -> None:
    runs = manifest["runs"]
    manifest["n_complete_timing"] = sum(r.get("timing_status") == "complete" for r in runs)
    manifest["n_complete_quality"] = sum(r.get("quality_status") == "complete" for r in runs)
    manifest["n_status"] = {s: sum(r.get("status") == s for r in runs)
                            for s in sorted({r.get("status") for r in runs})}
    manifest["n_errors"] = len(manifest["errors"])
    write_json(path, manifest)


def _new_manifest(root: Path, specs: list[ClipSpec], mode: str, nudge: dict | None,
                  cache_root: Path, clips_filter: list[str]) -> tuple[Path, dict]:
    started = time.strftime("%Y%m%d-%H%M%S")
    out = Path(root) / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"manifest_{mode}_{started}.json"
    rows = []
    for spec in specs:
        if spec.skip_reason:
            continue
        intrinsics = intrinsics_mode(spec)
        for mask in spec.mask_sources:
            for cond in CONDITIONS:
                rows.append({
                    "clip": spec.clip_id, "mask": mask, "condition": cond.name,
                    "method": None, "label": cond.label(mask, spec, intrinsics, nudge),
                    "is_oracle": cond.is_oracle, "tuning_clip": spec.clip_id == TUNING_CLIP,
                    "status": "not run", "reason": None,
                    "timing_status": "not run" if cond.timed else "not timed (oracle)",
                    "quality_status": "not run"})
    manifest = {
        "experiment": EXPERIMENT, "protocol": PROTOCOL, "mode": mode, "started": started,
        "model": MODEL, "clips_filter": list(clips_filter), "cache_root": str(cache_root),
        "repeats": REPEATS, "tuning_clip": TUNING_CLIP, "nudge": nudge,
        "fit_thresholds": _fit_thresholds(),
        "trigger_parameters": dict(FROZEN_TRIGGER_PARAMETERS), **git_info(),
        "conditions": [c.name for c in CONDITIONS], "runs": rows, "errors": [], "skipped": [],
        "recording_skips": [{"clip": s.clip_id, "reason": s.skip_reason}
                            for s in specs if s.skip_reason],
    }
    _save_manifest(path, manifest)
    return path, manifest


def _rows_for(manifest: dict, clip_id: str, mask: str) -> list[dict]:
    return [r for r in manifest["runs"] if r["clip"] == clip_id and r["mask"] == mask]


def _record_error(manifest: dict, phase: str, row: dict, exc: Exception) -> None:
    message = f"{type(exc).__name__}: {exc}"
    manifest["errors"].append({"phase": phase, "clip": row["clip"], "mask": row["mask"],
                               "condition": row["condition"], "label": row["label"],
                               "error": message, "traceback": traceback.format_exc()})
    row[f"{phase}_status"] = "error"
    row[f"{phase}_error"] = message
    if row.get("status") in ("not run", None):
        row.update(status="error", reason=message)
    print(f"ERROR {phase} {row['clip']} {row['mask']} {row['condition']}: {exc}", flush=True)


def _iter_loaded(specs: list[ClipSpec], manifest: dict):
    """``(clip, spec, masks)`` per loadable spec; rows of what cannot load become ``skipped``."""
    for spec in specs:
        if spec.skip_reason:
            continue
        try:
            clip, problems = load_spec(spec)
        except (FileNotFoundError, ValueError) as exc:
            reason = f"clip not loadable: {type(exc).__name__}: {exc}"
            manifest["skipped"].append({"clip": spec.clip_id, "reason": reason})
            for row in (r for r in manifest["runs"] if r["clip"] == spec.clip_id):
                row.update(status="skipped", reason=reason)
            continue
        for issue in problems:
            manifest["skipped"].append({"clip": spec.clip_id, "reason": issue})
        masks = available_mask_sources(clip, spec)
        for mask in set(spec.mask_sources) - set(masks):
            manifest["skipped"].append({"clip": spec.clip_id, "mask": mask,
                                        "reason": "requested mask source unavailable"})
            for row in _rows_for(manifest, spec.clip_id, mask):
                row.update(status="skipped", reason="requested mask source unavailable")
        if masks:
            yield clip, spec, masks


def _matrix_specs(clips: list[str]) -> list[ClipSpec]:
    specs = list(EVAL_MATRIX[EXPERIMENT])
    if clips:
        specs = [s for s in specs if any(part in s.clip_id for part in clips)]
    return specs


# --- timing ----------------------------------------------------------------------------------

def _run_timing(args, specs, manifest, manifest_path, nudge) -> None:
    root, cache_root = Path(args.root), Path(args.cache_root)
    pending = []
    for row in manifest["runs"]:
        cond = CONDITION_BY_NAME[row["condition"]]
        if not cond.timed or row.get("status") == "skipped":
            continue
        name = cond.method(row["mask"], cache_root, nudge).name
        row["method"] = name
        stamp = cache_stamp(row["clip"], row["mask"], cache_root) if cond.is_img3d else None
        found = (_latest_realtime(root, row["clip"], name, row["label"], stamp)
                 if args.skip_done else None)
        if found is not None:
            doc = _read_json(found / "realtime.json")
            row.update(timing_status="complete", timing_run_dir=str(found), timing_reused=True,
                       nominal_ms=doc.get("nominal_ms", {}), status=run_status(doc, cond))
            continue
        pending.append(row)
    if not pending:
        manifest.update(timing_gate_passed=True,
                        timing_gate_note="all timing runs reused (or none required)")
        _save_manifest(manifest_path, manifest)
        return
    try:
        _assert_timing_host_idle()
    except (RuntimeError, PermissionError) as exc:
        reason = f"not run: R19 idle-host gate: {exc}"
        for row in pending:
            row.update(timing_status="not run", timing_error=reason)
        manifest.update(timing_gate_passed=False, timing_gate_note=reason)
        print(f"SKIP TIMING: {reason}", flush=True)
        _save_manifest(manifest_path, manifest)
        return
    keep_awake = _caffeinate()
    manifest.update(timing_gate_passed=True, timing_gate_note="fresh R19 idle-host check passed",
                    timing_max_load=TIMING_MAX_LOAD, caffeinate=keep_awake is not None)
    _save_manifest(manifest_path, manifest)
    pending_ids = {id(r) for r in pending}
    try:
        for clip, spec, masks in _iter_loaded(specs, manifest):
            intrinsics = intrinsics_mode(spec)
            for mask in masks:
                for row in _rows_for(manifest, clip.id, mask):
                    if id(row) not in pending_ids:
                        continue
                    cond = CONDITION_BY_NAME[row["condition"]]
                    try:
                        method = cond.method(mask, cache_root, nudge)
                        cfg = _config(spec, mask, row["label"], intrinsics)
                        row["load1_at_start"] = round(os.getloadavg()[0], 2)  # 3 repeats follow
                        path = run_realtime(clip, method, cfg, worker_kind="thread",
                                            repeats=REPEATS, out_root=root)
                        if cond.is_img3d:
                            write_json(path / STAMP_NAME,
                                       cache_stamp(clip.id, mask, cache_root))
                        doc = _read_json(path / "realtime.json")
                        row.update(timing_status="complete", timing_run_dir=str(path),
                                   timing_reused=False, nominal_ms=doc.get("nominal_ms", {}),
                                   status=run_status(doc, cond))
                        print(f"TIMING {clip.id} {mask} {row['condition']} [{row['status']}] "
                              f"-> {path}", flush=True)
                    except Exception as exc:  # noqa: BLE001 - per-row error, sweep goes on
                        _record_error(manifest, "timing", row, exc)
                    _save_manifest(manifest_path, manifest)
    finally:
        if keep_awake is not None:
            keep_awake.terminate()


# --- quality ---------------------------------------------------------------------------------

def _quality_nominal(root: Path, row: dict, cond: Condition, stamp: dict | None
                     ) -> tuple[dict, str] | None:
    """``(nominal_ms, kind)``; None when a job-running condition has no timing run."""
    if not cond.jobs:
        return {}, "none: the condition submits no jobs"
    found = _latest_realtime(root, row["clip"], row["method"], row["label"], stamp)
    if found is None:
        return None
    nominal = dict((_read_json(found / "realtime.json") or {}).get("nominal_ms") or {})
    row["nominal_source_run_dir"] = str(found)
    if not nominal:
        return {}, ("unavailable: no job completed in the timing run "
                    "(DeferredWorker default delay)")
    return nominal, "measured"


def _run_quality(args, specs, manifest, manifest_path, nudge) -> None:
    root, cache_root = Path(args.root), Path(args.cache_root)
    for clip, spec, masks in _iter_loaded(specs, manifest):
        intrinsics = intrinsics_mode(spec)
        true_mesh = has_true_mesh(clip)
        for mask in masks:
            for row in _rows_for(manifest, clip.id, mask):
                cond = CONDITION_BY_NAME[row["condition"]]
                if cond.is_oracle and not true_mesh:
                    row.update(status="skipped", reason=NO_TRUE_MESH, quality_status="skipped")
                    continue
                try:
                    method = cond.method(mask, cache_root, nudge)
                    row["method"] = method.name
                    stamp = cache_stamp(clip.id, mask, cache_root) if cond.is_img3d else None
                    nominal = _quality_nominal(root, row, cond, stamp)
                    if nominal is None:
                        reason = "no three-repeat timing run for this label: run --timing first"
                        row.update(quality_status="skipped", quality_error=reason)
                        if row.get("status") in ("not run", None):
                            row.update(status="skipped", reason=reason)
                        print(f"SKIP QUALITY {clip.id} {mask} {cond.name}: {reason}", flush=True)
                        _save_manifest(manifest_path, manifest)
                        continue
                    nominal_ms, nominal_kind = nominal
                    path = (_latest_quality(root, EXPERIMENT, clip.id, method.name,
                                            row["label"], nominal_ms, stamp)
                            if args.skip_done else None)
                    reused = path is not None
                    if path is None:
                        controls = oracle_controls(clip) if cond.is_oracle else None
                        cfg = _config(spec, mask, row["label"], intrinsics,
                                      nominal_ms=nominal_ms, controls=controls)
                        path = run_offline(clip, method, cfg, out_root=root)
                        if cond.is_img3d:
                            method.export_meshes(path)
                            write_json(path / STAMP_NAME, stamp)
                    if cond.is_img3d and not ((path / SHAPE_NAME).is_file()
                                              and (path / STRETCH_NAME).is_file()):
                        write_shape_files(path, clip)
                    status = run_status(_read_json(path / "run.json"), cond)
                    row.update(quality_status="complete", quality_run_dir=str(path),
                               quality_reused=reused, nominal_ms=nominal_ms,
                               nominal_kind=nominal_kind, status=status,
                               reason=status if status in FAILED_STATUSES else None)
                    print(f"QUALITY {clip.id} {mask} {cond.name} [{status}; {nominal_kind}]"
                          f"{' (reused)' if reused else ''} -> {path}", flush=True)
                except Exception as exc:  # noqa: BLE001 - per-row error, sweep goes on
                    _record_error(manifest, "quality", row, exc)
                _save_manifest(manifest_path, manifest)


# --- exploratory: registration gates off (ruling R20) -------------------------------------------

def explore_targets(root: Path, clips: list[str] | None = None
                    ) -> tuple[list[tuple[str, str]], str]:
    """``(clip, mask)`` pairs to explore and where they came from: the pairs with an img3d row
    ``failed (fit)`` in the newest ``--all`` manifest; with no such manifest, every non-synthetic
    Exp 10 clip and mask source. ``clips`` filters clip ids by substring, as ``--clips`` does."""
    found = []
    for path in (Path(root) / EXPERIMENT).glob("manifest_all_*.json"):
        doc = _read_json(path)
        if doc and doc.get("mode") == "all" and isinstance(doc.get("runs"), list):
            found.append((doc.get("started") or "", path.name, path, doc))
    if found:
        _, _, path, doc = max(found, key=lambda item: item[:2])
        pairs = list(dict.fromkeys(
            (r["clip"], r["mask"]) for r in doc["runs"]
            if r.get("condition") in CONDITION_BY_NAME and CONDITION_BY_NAME[r["condition"]].is_img3d
            and r.get("status") == "failed (fit)"))
        source = f"img3d rows failed (fit) in {path.name}"
    else:
        pairs = [(s.clip_id, m) for s in EVAL_MATRIX[EXPERIMENT]
                 if not s.skip_reason and s.loader != "synthetic" for m in s.mask_sources]
        source = "no --all manifest: every non-synthetic Exp 10 clip and mask source"
    if clips:
        pairs = [(c, m) for c, m in pairs if any(part in c for part in clips)]
    return pairs, source


def explore_nominal(root: Path, clip_id: str, mask: str, spec: ClipSpec, cond: Condition,
                    nudge: dict | None, cache_root: Path, stamp: dict | None
                    ) -> tuple[dict, str, str | None]:
    """``(nominal_ms, nominal_kind, source_run_dir)`` for an ungated row.

    As ``--quality`` reads them: the headline (gated) img3d condition's three-repeat timing run
    of this clip and mask. Its fit failed, so it completed no job and has no nominal; then the
    same clip and mask's ``memory_keyframes_triggered`` timing run (the same Exp 5 depth job
    without the nudge), recorded as a fallback. Neither: ``{}`` (the DeferredWorker default)."""
    intrinsics = intrinsics_mode(spec)
    headline = CONDITION_BY_NAME[cond.headline_name]
    row = {"clip": clip_id, "method": headline.method(mask, cache_root, nudge).name,
           "label": headline.label(mask, spec, intrinsics, nudge)}
    got = _quality_nominal(root, row, headline, stamp)
    if got is not None and got[0]:
        return got[0], f"measured: headline {headline.name} timing run", \
            row.get("nominal_source_run_dir")
    why = (f"no headline {headline.name} timing run" if got is None
           else f"the headline {headline.name} timing run completed no job (failed fit)")
    memory = CONDITION_BY_NAME["memory_keyframes_triggered"]
    mrow = {"clip": clip_id, "method": memory.method(mask, cache_root).name,
            "label": memory.label(mask, spec, intrinsics, nudge)}
    got_m = _quality_nominal(root, mrow, memory, None)
    if got_m is not None and got_m[0]:
        return got_m[0], (f"fallback: memory_keyframes_triggered nominals of the same clip and "
                          f"mask ({why})"), mrow.get("nominal_source_run_dir")
    return {}, (f"unavailable: {why}, and memory_keyframes_triggered has no measured nominal "
                "either (DeferredWorker default delay)"), mrow.get("nominal_source_run_dir")


def _contour(mask: np.ndarray) -> np.ndarray:
    """One-pixel inner outline of a boolean mask."""
    m = np.asarray(mask, bool)
    inner = m.copy()
    inner[1:, :] &= m[:-1, :]
    inner[:-1, :] &= m[1:, :]
    inner[:, 1:] &= m[:, :-1]
    inner[:, :-1] &= m[:, 1:]
    return m & ~inner


def write_frame0_overlay(run_dir: Path, export_dir: Path, out_path: Path | None = None,
                         title: str = "") -> Path | None:
    """The posed startup mesh over ``frame0.png``, for a visual check of the placement.

    Reads ``mesh_startup.npz`` (vertices in C0) and ``run.json`` (K) from ``run_dir`` and
    ``frame0.png`` / ``mask0.png`` from ``export_dir``. Three panels, cropped around the mask
    and the mesh: (1) the frame with the mesh silhouette tinted red, its outline red and the
    mask outline green; (2) the mesh alone, shaded by its camera-frame normal; (3) that shading
    blended over the frame. None (nothing written) when the run has no startup mesh."""
    import cv2

    from wrap3d.camera import Intrinsics
    from wrap3d.render import Open3DRaycastRenderer

    run_dir, export_dir = Path(run_dir), Path(export_dir)
    if not (run_dir / "mesh_startup.npz").is_file():
        return None
    run = _read_json(run_dir / "run.json") or {}
    k = run.get("K") or {}
    frame = cv2.imread(str(export_dir / "frame0.png"), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(export_dir / "mask0.png"), cv2.IMREAD_GRAYSCALE)
    if frame is None or mask is None:
        raise FileNotFoundError(f"{export_dir}: frame0.png or mask0.png unreadable")
    H, W = frame.shape[:2]
    if (k.get("width"), k.get("height")) != (W, H):
        raise ValueError(f"{run_dir}: run K is {k.get('width')}x{k.get('height')}, "
                         f"frame0.png is {W}x{H}")
    K = Intrinsics(fx=float(k["fx"]), fy=float(k["fy"]), cx=float(k["cx"]), cy=float(k["cy"]),
                   width=W, height=H)
    mesh = _load_mesh(run_dir / "mesh_startup.npz")
    r = Open3DRaycastRenderer().render(mesh, np.eye(4), K)
    hit, mask = np.asarray(r.hit, bool), mask > 127
    n = np.nan_to_num(np.asarray(r.normal_cam, float))
    shade = np.zeros_like(frame)
    # Normal map (BGR): x -> red, y -> green, toward the camera -> blue; lit by |n_z|.
    lit = np.clip(np.abs(n[..., 2]), 0.2, 1.0)[..., None]
    colors = np.stack([0.5 - 0.5 * n[..., 2], 0.5 - 0.5 * n[..., 1], 0.5 + 0.5 * n[..., 0]], -1)
    shade[hit] = np.clip(255.0 * colors[hit] * lit[hit], 0, 255).astype(np.uint8)
    p1 = frame.copy()
    p1[hit] = (0.6 * p1[hit] + 0.4 * np.array([0, 0, 255])).astype(np.uint8)
    p1[_contour(hit)] = (0, 0, 255)
    p1[_contour(mask)] = (0, 255, 0)
    p2 = shade.copy()
    p2[_contour(mask)] = (0, 255, 0)
    p3 = frame.copy()
    p3[hit] = (0.35 * p3[hit] + 0.65 * shade[hit]).astype(np.uint8)
    p3[_contour(mask)] = (0, 255, 0)
    ys, xs = np.nonzero(hit | mask)
    pad = int(0.15 * max(np.ptp(ys) + 1, np.ptp(xs) + 1)) + 4
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, W)
    scale = max(1.0, 360.0 / (y1 - y0))
    panels = [cv2.resize(p[y0:y1, x0:x1], None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_NEAREST) for p in (p1, p2, p3)]
    gap = np.full((panels[0].shape[0], 6, 3), 255, np.uint8)
    body = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    params = run.get("method_params") or {}
    lines = [title or f"{run.get('clip_id')} / {run.get('mask_source')} / {run.get('method')}",
             f"fitness {params.get('fitness', float('nan')):.3f}  IoU "
             f"{params.get('silhouette_iou', float('nan')):.3f}  init {params.get('init_used')}  "
             f"(gates {params.get('fit_min_fitness')}/{params.get('fit_min_iou')})",
             "red: mesh silhouette, green: mask outline | mesh shaded by normal | blended"]
    header = np.full((22 * len(lines) + 6, body.shape[1], 3), 255, np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(header, text, (6, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
                    cv2.LINE_AA)
    out_path = Path(out_path) if out_path is not None else run_dir / OVERLAY_NAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), np.vstack([header, body])):
        raise OSError(f"cannot write {out_path}")
    return out_path


def _new_explore_manifest(root: Path, specs: list[ClipSpec], targets: list[tuple[str, str]],
                          source: str, nudge: dict | None, cache_root: Path,
                          clips_filter: list[str]) -> tuple[Path, dict]:
    started = time.strftime("%Y%m%d-%H%M%S")
    out = Path(root) / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"manifest_explore_{started}.json"
    wanted = set(targets)
    rows = []
    for spec in specs:
        for mask in spec.mask_sources:
            if (spec.clip_id, mask) not in wanted:
                continue
            for cond in EXPLORE_CONDITIONS:
                rows.append({
                    "clip": spec.clip_id, "mask": mask, "condition": cond.name,
                    "headline_condition": cond.headline_name, "method": None,
                    "label": cond.label(mask, spec, intrinsics_mode(spec), nudge),
                    "is_oracle": False, "exploratory": True,
                    "tuning_clip": spec.clip_id == TUNING_CLIP, "status": "not run",
                    "reason": None, "timing_status": "not timed (exploratory)",
                    "quality_status": "not run"})
    manifest = {
        "experiment": EXPERIMENT, "protocol": PROTOCOL, "mode": EXPLORE_MODE, "started": started,
        "note": EXPLORE_NOTE, "model": MODEL, "clips_filter": list(clips_filter),
        "cache_root": str(cache_root), "nudge": nudge, "fit_thresholds": _fit_thresholds(),
        "explore_fit_gates": dict(UNGATED_GATES), "targets_source": source,
        "targets": [list(t) for t in targets],
        "trigger_parameters": dict(FROZEN_TRIGGER_PARAMETERS), **git_info(),
        "conditions": [c.name for c in EXPLORE_CONDITIONS], "runs": rows, "errors": [],
        "skipped": [], "overlays": [],
    }
    _save_manifest(path, manifest)
    return path, manifest


def _run_explore(args, nudge: dict) -> int:
    root, cache_root = Path(args.root), Path(args.cache_root)
    targets, source = explore_targets(root, args.clips)
    specs = [s for s in EVAL_MATRIX[EXPERIMENT] if any(s.clip_id == c for c, _ in targets)]
    manifest_path, manifest = _new_explore_manifest(root, specs, targets, source, nudge,
                                                    cache_root, args.clips)
    manifest["tuning_file"] = str(args.tuning)
    print(f"EXPLORE (registration gates off; not headline): {len(targets)} clip/mask pairs "
          f"from {source}", flush=True)
    overlay_dir = root / EXPERIMENT / "overlays"
    for clip, spec, masks in _iter_loaded(specs, manifest):
        intrinsics = intrinsics_mode(spec)
        for mask in masks:
            for row in _rows_for(manifest, clip.id, mask):
                cond = EXPLORE_CONDITION_BY_NAME[row["condition"]]
                try:
                    method = cond.method(mask, cache_root, nudge)
                    row["method"] = method.name
                    stamp = cache_stamp(clip.id, mask, cache_root)
                    nominal_ms, nominal_kind, nominal_from = explore_nominal(
                        root, clip.id, mask, spec, cond, nudge, cache_root, stamp)
                    path = (_latest_quality(root, EXPERIMENT, clip.id, method.name,
                                            row["label"], nominal_ms, stamp)
                            if args.skip_done else None)
                    reused = path is not None
                    if path is None:
                        cfg = _config(spec, mask, row["label"], intrinsics,
                                      nominal_ms=nominal_ms)
                        path = run_offline(clip, method, cfg, out_root=root)
                        method.export_meshes(path)
                        write_json(path / STAMP_NAME, stamp)
                        write_json(path / "explore.json", {
                            "note": EXPLORE_NOTE, "fit_gates": dict(UNGATED_GATES),
                            "headline_condition": cond.headline_name,
                            "nominal_ms": nominal_ms, "nominal_kind": nominal_kind,
                            "nominal_source_run_dir": nominal_from})
                    if not ((path / SHAPE_NAME).is_file() and (path / STRETCH_NAME).is_file()):
                        write_shape_files(path, clip)
                    overlay = None
                    export = EXPORT_ROOT / clip.id.replace("/", "__") / mask
                    if export.is_dir():
                        overlay = path / OVERLAY_NAME
                        if not overlay.is_file():
                            overlay = write_frame0_overlay(path, export)
                        if overlay is not None:
                            copy = overlay_dir / (f"{clip.id.replace('/', '__')}__{mask}__"
                                                  f"{method.name}.png")
                            copy.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(overlay, copy)
                            manifest["overlays"].append(str(copy))
                    run_doc = _read_json(path / "run.json") or {}
                    params = run_doc.get("method_params") or {}
                    status = run_status(run_doc, cond)
                    row.update(quality_status="complete", quality_run_dir=str(path),
                               quality_reused=reused, nominal_ms=nominal_ms,
                               nominal_kind=nominal_kind, nominal_source_run_dir=nominal_from,
                               status=status,
                               reason=status if status in FAILED_STATUSES else None,
                               overlay=None if overlay is None else str(overlay),
                               fit={k: params.get(k) for k in (
                                   "fitness", "silhouette_iou", "init_used", "passed",
                                   "fit_min_fitness", "fit_min_iou", "pose_fit")})
                    print(f"EXPLORE {clip.id} {mask} {cond.name} [{status}; fitness "
                          f"{params.get('fitness')}, IoU {params.get('silhouette_iou')}, "
                          f"{params.get('init_used')}; {nominal_kind}]"
                          f"{' (reused)' if reused else ''} -> {path}", flush=True)
                except Exception as exc:  # noqa: BLE001 - per-row error, sweep goes on
                    _record_error(manifest, "quality", row, exc)
                _save_manifest(manifest_path, manifest)
    manifest["finished"] = time.strftime("%Y%m%d-%H%M%S")
    _save_manifest(manifest_path, manifest)
    print(f"Done (exploratory): {manifest['n_complete_quality']} quality, statuses "
          f"{manifest['n_status']}, {manifest['n_errors']} errors; manifest {manifest_path}",
          flush=True)
    return int(bool(manifest["errors"]))


# --- tuning ----------------------------------------------------------------------------------

def _flip(T: np.ndarray) -> np.ndarray:
    """``T`` rotated 180 degrees about the camera y axis through its translation."""
    flipped = np.asarray(T, float).copy()
    flipped[:3, :3] = np.diag([-1.0, 1.0, -1.0]) @ flipped[:3, :3]
    return flipped


def fit_check(clip, spec: ClipSpec, mask: str, cache_root: Path) -> dict:
    """The tuning clip's registration against the current fit gates, and a flipped start."""
    from wrap3d.img3d_cache import BuildFailure, load_prediction
    from wrap3d.img3d_register import register_prediction
    from wrap3d.methods.pnp import reference_depth
    from wrap3d.runner.offline import build_init

    thresholds = _fit_thresholds()
    out = {"clip": clip.id, "mask": mask, "thresholds": thresholds}
    pred = load_prediction(MODEL, clip.id, mask, root=cache_root)
    if isinstance(pred, BuildFailure):
        out.update(passed=False, status=pred.reason, build_failure=dict(pred.detail))
        return out
    method = CONDITION_BY_NAME[f"img3d_{MODEL}_fixed"].method(mask, cache_root)
    init = build_init(clip, method, _config(spec, mask, "fit check", intrinsics_mode(spec)))
    depth0, _ = reference_depth(init, "depthpro")
    mask0 = np.asarray(init.mask, bool)
    fit = register_prediction(pred.mesh, pred.pose, depth0, mask0, init.K)
    out.update(passed=fit.passed, status=STATUS_OK if fit.passed else "failed (fit)",
               fitness=fit.fitness, silhouette_iou=fit.silhouette_iou, rmse=fit.rmse,
               init_used=fit.init_used, n_starts=fit.n_starts, ms=fit.ms, pose_fit=fit.pose_fit,
               pose_available=pred.pose is not None,
               margins={"fitness": fit.fitness - thresholds["min_fitness"],
                        "iou": fit.silhouette_iou - thresholds["min_iou"]})
    if not fit.passed:
        out["note"] = ("the tuning clip fails the fit gates: record its fitness and IoU and set "
                       "the thresholds just below them, with a ruling (Task X7 Step 2)")
        return out
    flipped = register_prediction(pred.mesh, _flip(fit.T), depth0, mask0, init.K)
    flip_fit = flipped.pose_fit or {}
    out["flip"] = {"start": FLIP_NOTE, "pose_fit": flip_fit,
                   "rejected": bool(flip_fit.get("failed_gates")),
                   "recovered": {"passed": flipped.passed, "init_used": flipped.init_used,
                                 "fitness": flipped.fitness,
                                 "silhouette_iou": flipped.silhouette_iou}}
    return out


def _tune_label(spec: ClipSpec, mask: str, sigma: float, cap: float) -> str:
    return (CONDITION_BY_NAME[f"img3d_{MODEL}_nudge"].label(
        mask, spec, intrinsics_mode(spec), {"nudge_sigma_frac": sigma, "nudge_cap_frac": cap})
        + " / tune (DeferredWorker default delay)")


def _tune_candidate(run_dir: Path, sigma: float, cap: float) -> dict:
    metrics = _read_json(run_dir / "metrics.json") or {}
    stretch = _read_json(run_dir / STRETCH_NAME) or {}
    run = _read_json(run_dir / "run.json") or {}
    hidden = metrics.get("hidden_side") or {}
    final = stretch.get("final") or {}
    return {"nudge_sigma_frac": sigma, "nudge_cap_frac": cap, "run_dir": str(run_dir),
            "status": run_status(run, CONDITION_BY_NAME[f"img3d_{MODEL}_nudge"]),
            "hidden0_err_median": (hidden.get("hidden0") or {}).get("err_median"),
            "hidden0_coverage": (hidden.get("hidden0") or {}).get("coverage"),
            "visible0_err_median": (hidden.get("visible0") or {}).get("err_median"),
            "logarea_abs_p95": final.get("logarea_abs_p95"),
            "n_collapsed": final.get("n_collapsed"),
            "coverage_mean": (metrics.get("coverage") or {}).get("mean"),
            "fitness": (run.get("method_params") or {}).get("fitness"),
            "silhouette_iou": (run.get("method_params") or {}).get("silhouette_iou")}


def run_tuning(args) -> int:
    root, cache_root = Path(args.root), Path(args.cache_root)
    tuning_path = Path(args.tuning)
    if tuning_path.exists() and not args.force:
        previous = (_read_json(tuning_path) or {}).get("selected")
        raise TuningMissing(f"{tuning_path} exists (selected {previous}): the nudge settings are "
                            "frozen; pass --force to tune again and overwrite it")
    spec = next(s for s in EVAL_MATRIX[EXPERIMENT] if s.clip_id == TUNING_CLIP)
    started = time.strftime("%Y%m%d-%H%M%S")
    out = root / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / f"manifest_tune_{started}.json"
    manifest = {"experiment": EXPERIMENT, "mode": "tune", "protocol": PROTOCOL,
                "started": started, "tuning_clip": TUNING_CLIP, "mask": TUNING_MASK,
                "grid": {"nudge_sigma_frac": NUDGE_SIGMA_GRID, "nudge_cap_frac": NUDGE_CAP_GRID},
                "selection_rule": SELECTION_RULE, "worker_timing_mismatch": TUNING_WORKER_TIMING,
                "cache_root": str(cache_root), **git_info(),
                "fit_check": None, "candidates": [], "errors": [], "selected": None}
    write_json(manifest_path, manifest)
    clip, _ = load_spec(spec)
    if TUNING_MASK not in available_mask_sources(clip, spec):
        raise RuntimeError(f"{TUNING_CLIP}: mask source {TUNING_MASK!r} unavailable")
    check = fit_check(clip, spec, TUNING_MASK, cache_root)
    manifest["fit_check"] = check
    write_json(manifest_path, manifest)
    print(f"FIT CHECK {TUNING_CLIP}: {check.get('status')} fitness={check.get('fitness')} "
          f"IoU={check.get('silhouette_iou')} thresholds={check['thresholds']}", flush=True)
    if not check.get("passed"):
        print(f"Tuning stopped: {check.get('note') or check.get('status')}; no tuning file "
              f"written; manifest {manifest_path}", flush=True)
        return 1
    if not check["flip"]["rejected"]:
        print("WARNING: the flipped start passed the fit gates on the tuning clip (see "
              "fit_check.flip); review before freezing", flush=True)
    for sigma in NUDGE_SIGMA_GRID:
        for cap in NUDGE_CAP_GRID:
            label = _tune_label(spec, TUNING_MASK, sigma, cap)
            nudge = {"nudge_sigma_frac": sigma, "nudge_cap_frac": cap}
            method = CONDITION_BY_NAME[f"img3d_{MODEL}_nudge"].method(TUNING_MASK, cache_root,
                                                                     nudge)
            stamp = cache_stamp(clip.id, TUNING_MASK, cache_root)
            try:
                path = (_latest_quality(root, TUNE_EXPERIMENT, clip.id, method.name, label, {},
                                        stamp) if args.skip_done else None)
                if path is None:
                    cfg = _config(spec, TUNING_MASK, label, intrinsics_mode(spec),
                                  experiment=TUNE_EXPERIMENT)
                    path = run_offline(clip, method, cfg, out_root=root)
                    method.export_meshes(path)
                    write_json(path / STAMP_NAME, stamp)
                if not (path / STRETCH_NAME).is_file():
                    write_shape_files(path, clip)
                candidate = _tune_candidate(path, sigma, cap)
                manifest["candidates"].append(candidate)
                print(f"TUNE sigma={sigma:g} cap={cap:g}: hidden0 median "
                      f"{candidate['hidden0_err_median']}, logarea p95 "
                      f"{candidate['logarea_abs_p95']} [{candidate['status']}] -> {path}",
                      flush=True)
            except Exception as exc:  # noqa: BLE001 - per-point error, the grid goes on
                manifest["errors"].append({"nudge_sigma_frac": sigma, "nudge_cap_frac": cap,
                                           "error": f"{type(exc).__name__}: {exc}",
                                           "traceback": traceback.format_exc()})
                print(f"ERROR tune sigma={sigma:g} cap={cap:g}: {exc}", flush=True)
            write_json(manifest_path, manifest)
    complete = (len(manifest["candidates"]) == len(NUDGE_SIGMA_GRID) * len(NUDGE_CAP_GRID)
                and not manifest["errors"])
    best = select_nudge(manifest["candidates"]) if complete else None
    if best is not None:
        manifest["selected"] = {"nudge_sigma_frac": best["nudge_sigma_frac"],
                                "nudge_cap_frac": best["nudge_cap_frac"]}
    manifest["finished"] = time.strftime("%Y%m%d-%H%M%S")
    write_json(manifest_path, manifest)
    if best is None:
        print(f"Tuning incomplete ({len(manifest['candidates'])} candidates, "
              f"{len(manifest['errors'])} errors) or no candidate qualified; no tuning file "
              f"written; manifest {manifest_path}", flush=True)
        return 1
    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(tuning_path, {
        "selected": manifest["selected"], "selection_rule": SELECTION_RULE,
        "grid": manifest["grid"], "candidates": manifest["candidates"],
        "fit_check": check, "fit_thresholds": check["thresholds"],
        "tuning_clip": TUNING_CLIP, "mask": TUNING_MASK, "tune_manifest": str(manifest_path),
        "worker_timing_mismatch": TUNING_WORKER_TIMING,
    })
    print(f"Selected nudge {manifest['selected']}; tuning file {tuning_path}; manifest "
          f"{manifest_path}", flush=True)
    return 0


# --- entry point -----------------------------------------------------------------------------

def run(args) -> int:
    if args.mode == "tune" and args.clips:
        raise ValueError("--tune runs on the tuning clip only; --clips does not apply")
    nudge = None if args.mode == "tune" else require_tuning(args.tuning)
    os.environ[ALLOW_DOWNLOAD_ENV] = "0"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if args.mode == "tune":
        return run_tuning(args)
    if args.mode == EXPLORE_MODE:
        return _run_explore(args, nudge)
    specs = _matrix_specs(args.clips)
    if not specs:
        raise ValueError("no Experiment 10 clips selected")
    manifest_path, manifest = _new_manifest(args.root, specs, args.mode, nudge,
                                            Path(args.cache_root), args.clips)
    manifest["tuning_file"] = str(args.tuning)
    if args.mode in ("timing", "all"):
        _run_timing(args, specs, manifest, manifest_path, nudge)
        if manifest.get("timing_gate_passed") is False:
            if args.mode == "all":
                print("Quality not started: the R19 timing gate did not pass.", flush=True)
            _save_manifest(manifest_path, manifest)
            return 2
    if args.mode in ("quality", "all"):
        _run_quality(args, specs, manifest, manifest_path, nudge)
    manifest["finished"] = time.strftime("%Y%m%d-%H%M%S")
    _save_manifest(manifest_path, manifest)
    print(f"Done: {manifest['n_complete_timing']} timing, {manifest['n_complete_quality']} "
          f"quality, statuses {manifest['n_status']}, {manifest['n_errors']} errors; "
          f"manifest {manifest_path}", flush=True)
    return int(bool(manifest["errors"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--tune", action="store_true",
                       help="fit-threshold check and the 3x3 nudge grid on the tuning clip")
    modes.add_argument("--timing", action="store_true", help="three-repeat realtime runs")
    modes.add_argument("--quality", action="store_true",
                       help="offline quality runs with the measured nominals")
    modes.add_argument("--all", action="store_true", help="timing, then quality")
    modes.add_argument("--explore-ungated", action="store_true",
                       help="exploratory (R20): img3d with registration gates at 0 on the "
                            "clips whose headline img3d rows failed the fit; never headline")
    parser.add_argument("--clips", nargs="*", default=[], help="filter clip ids by substring")
    parser.add_argument("--root", type=Path, default=RUNS_DIR, help="runs directory")
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT_IMG3D,
                        help="image-to-3D cache root (holds sam3d/<clip>/<mask>/)")
    parser.add_argument("--tuning", type=Path, default=TUNING_CACHE,
                        help="tuning file written by --tune and read by the other stages")
    parser.add_argument("--force", action="store_true",
                        help="--tune: overwrite an existing tuning file")
    parser.add_argument("--no-skip-done", dest="skip_done", action="store_false",
                        help="rerun complete conditions rather than reuse them")
    parser.set_defaults(skip_done=True)
    args = parser.parse_args(argv)
    args.mode = ("tune" if args.tune else "timing" if args.timing
                 else "quality" if args.quality
                 else EXPLORE_MODE if args.explore_ungated else "all")
    try:
        return run(args)
    except TuningMissing as exc:
        print(f"run_exp10: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
