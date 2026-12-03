"""Run Experiment 8: rendered-model masks instead of per-frame segmentation (spec 8.8).

Usage from ``geometry/``::

    python scripts/run_exp8.py --all              # evaluation split: timing, then quality
    python scripts/run_exp8.py --all --dev        # development split (car-shadow, seed 0)
    python scripts/run_exp8.py --timing
    python scripts/run_exp8.py --quality
    python scripts/run_exp8.py --all --smoke --root /tmp/exp8_smoke --clips car-shadow --dev

Six conditions per clip, each a mask policy (``wrap3d.runner.mask_policy``) with live
layer-1 models: ``seg_every_frame`` (``pnp``, layer 1's mode B), ``silhouette_only``,
``silhouette_plus_N`` for N in {5, 10, 30} and ``silhouette_plus_triggered`` (all
``pnp_maskless``). Every method uses projection mapping and cached Depth Pro depth, so the
modes differ only in their masks (rulings Q28, Q41); the frozen ``pnp_maskless``
thresholds must record the same mapping and depth source, else the script stops.

Per (clip, mode): ``run_realtime`` with a ThreadWorker, three repeats at 30 fps, gated once
on an idle host (R19) before the timing batch; then the offline DeferredWorker quality run
with live model calls, its ``"segmentation"`` nominal measured from that realtime run
(``measure_nominal_ms``). ``seg_every_frame`` and ``silhouette_only`` submit no jobs, so
their quality runs use no nominal; a jobs mode whose timing run completed no job (a
trigger that never fired) borrows the median of the clip's measured plus_N nominals,
labelled ``derived``. Completed runs are reused when the label, repeats,
policy and thresholds match exactly; ``--no-skip-done`` re-runs them.

SAM 3 and EdgeTAM are loaded once per process (local weights only; downloads stay off)
and reused; each run gets a fresh EdgeTAM session. ``--sam3-out-of-loop`` is spec 10's
memory fallback: the triggered mode re-initializes with EdgeTAM prompted by the last good
mask (frame 0 still uses SAM 3); it is labelled and logged. SAM 3's prompt and frame-0
instance reference follow the A8 mask cache (DAVIS_TARGETS, TMT_CLIPS); synthetic clips,
which the cache has no rule for, use ``SYNTHETIC_PROMPTS`` (labelled ``explicit``):
shape-only (ruling Q43a), probed on every synthetic clip (``SYNTHETIC_PROMPT_PROBE``).

``--smoke`` runs one repeat, labels every run ``smoke`` and refuses the default runs
directory, so smoke runs never enter the report.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import psutil
from huggingface_hub import try_to_load_from_cache

from wrap3d.data.masks import LAYER1_MODEL_KEYS, layer1_models
from wrap3d.depth import ALLOW_DOWNLOAD_ENV
from wrap3d.methods.maskless import PnPMasklessMethod, load_thresholds
from wrap3d.methods.pnp import PnPMethod
from wrap3d.metrics.memory import _mps_driver_mb
from wrap3d.runner.mask_policy import (POLICY_MASK_SOURCE, SEGMENTATION, SegEveryFrame,
                                       SilhouetteOnly, SilhouettePlusN,
                                       SilhouettePlusTriggered, cache_sam3_rule)
from wrap3d.runner.matrix import EVAL_MATRIX, ClipSpec, load_spec
from wrap3d.runner.offline import RunConfig, run_offline
from wrap3d.runner.realtime import measure_nominal_ms, run_realtime
from wrap3d.runner.runlog import REPO_DIR, RUNS_DIR, git_info, jsonable, write_json
from wrap3d.segmentation import LiveEdgeTam, LiveSam3

EXPERIMENT = "exp8"
PROTOCOL = "spec8.8-live-sam3-edgetam-v1"
REPEATS = 3
FPS = 30.0
MAPPING = "projection"
DEPTH_SOURCE = "depthpro"
PLUS_N = (5, 10, 30)
# The A8 mask cache has no SAM 3 rule for synthetic scenes (it uses their GT masks); the
# frame-0 pick is still the cache's (max IoU to GT frame 0), so the prompt only has to find
# the object. Keyed by the scene's shape (the clip name's first token). Ruling Q43a: the
# seed sets the materials, so a prompt names the shape, never a colour.
SYNTHETIC_PROMPTS = {"cylinder": "a cylinder", "asymmetric": "an egg"}
# Q43a's frame-0 SAM 3 probe of those prompts on every synthetic clip of
# EVAL_MATRIX["exp8"] (both splits), with the cache's GT-reference pick:
# clip -> (prompt, n instances, best IoU to GT frame 0); each must be >= WEAK_PICK_IOU.
# Local SAM 3 (facebook/sam3 @ 3c879f39826c281e95690f02c7821c4de09afae7) on mps, 2026-12-03.
# Rejected shape-only candidates found no instance on any clip: "a can", "a tube",
# "an object" (cylinder); "a pebble", "an object" (asymmetric); "an egg-shaped object"
# also passed (IoU 0.991-0.993) and was not needed.
SYNTHETIC_PROMPT_PROBE = {
    "synthetic/cylinder_turntable_seed0": ("a cylinder", 1, 0.988),
    "synthetic/cylinder_turntable_seed1": ("a cylinder", 1, 0.989),
    "synthetic/cylinder_turn_return_seed0": ("a cylinder", 1, 0.988),
    "synthetic/cylinder_turn_return_seed1": ("a cylinder", 1, 0.989),
    "synthetic/asymmetric_turntable_seed0": ("an egg", 1, 0.990),
    "synthetic/asymmetric_turntable_seed1": ("an egg", 1, 0.991),
    "synthetic/asymmetric_turn_return_seed0": ("an egg", 1, 0.990),
    "synthetic/asymmetric_turn_return_seed1": ("an egg", 1, 0.991),
    "synthetic/asymmetric_turn_away_return_long_seed0": ("an egg", 1, 0.990),
    "synthetic/asymmetric_turn_away_return_long_seed1": ("an egg", 1, 0.991),
    "synthetic/asymmetric_occlude_return_long_seed0": ("an egg", 1, 0.991),
    "synthetic/asymmetric_occlude_return_long_seed1": ("an egg", 1, 0.992),
}
SYNTHETIC_PROMPT_PROBE_NOTE = ("ruling Q43a: shape-only prompts, frame-0 SAM 3 probe on every "
                               "synthetic exp8 clip (both splits), GT-reference pick IoU >= "
                               "WEAK_PICK_IOU (0.5); facebook/sam3@3c879f39, mps, 2026-12-03")
NO_JOBS_NOMINAL = "none: mode submits no segmentation jobs"


# --- conditions -------------------------------------------------------------------------

@dataclass(frozen=True)
class Mode:
    name: str
    method_name: str
    n: int | None = None

    @property
    def jobs(self) -> bool:
        """Whether this mode submits ``"segmentation"`` jobs (and so needs a nominal)."""
        return self.name.startswith("silhouette_plus_")

    def method(self):
        """``pnp`` or ``pnp_maskless``, projection mapping and the run's depth source; the
        maskless thresholds come from the frozen record (with its provenance)."""
        if self.method_name == "pnp":
            return PnPMethod(depth_source=DEPTH_SOURCE, mapping=MAPPING)
        return PnPMasklessMethod(depth_source=DEPTH_SOURCE, mapping=MAPPING)

    def policy(self, models: "LiveModels", prompt: str, *, sam3_in_loop: bool = True):
        """A new policy for one run, with a fresh EdgeTAM session wrapper; its
        ``run_params()["models"]["sources"]`` carries the model ids and local revisions."""
        sam3 = models.sam3(prompt)
        if self.name == "seg_every_frame":
            policy = SegEveryFrame(models.edgetam(), sam3)
        elif self.name == "silhouette_only":
            policy = SilhouetteOnly(sam3)
        elif self.name == "silhouette_plus_triggered":
            policy = (SilhouettePlusTriggered(models.edgetam(), sam3) if sam3_in_loop else
                      SilhouettePlusTriggered(models.edgetam(), None, frame0_sam3=sam3))
        else:
            policy = SilhouettePlusN(self.n, models.edgetam(), sam3)
        base, sources = policy.run_params, copy.deepcopy(models.sources)

        def run_params() -> dict:
            params = base()
            params["models"]["sources"] = copy.deepcopy(sources)
            return params
        policy.run_params = run_params
        return policy


MODES = (
    Mode("seg_every_frame", "pnp"),
    Mode("silhouette_only", "pnp_maskless"),
    *(Mode(f"silhouette_plus_{n}", "pnp_maskless", n) for n in PLUS_N),
    Mode("silhouette_plus_triggered", "pnp_maskless"),
)


@dataclass
class LiveModels:
    """The loaded layer-1 models, shared by every run of the process."""
    detector: object
    tracker: object
    device: str
    precision: dict
    load: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)     # model ids and local HF revisions

    def sam3(self, prompt: str) -> LiveSam3:
        return LiveSam3(prompt=prompt, detector=self.detector, device=self.device)

    def edgetam(self) -> LiveEdgeTam:
        """A new wrapper around the loaded tracker; its ``start`` opens a fresh session."""
        return LiveEdgeTam(tracker=self.tracker, device=self.device)

    def log(self, sam3_in_loop: bool) -> dict:
        return {"loaded": True, "device": self.device, "precision": dict(self.precision),
                "load": self.load, "sources": copy.deepcopy(self.sources),
                "model_ids": {k: v.get("id") for k, v in self.sources.items()},
                "sam3_in_live_loop": sam3_in_loop,
                "sam3_note": None if sam3_in_loop else
                "spec 10 fallback: SAM 3 only at frame 0; triggered re-init uses EdgeTAM "
                "prompted with the last good mask"}


def _dtype(model_owner) -> str:
    try:
        return str(next(model_owner.model.parameters()).dtype).replace("torch.", "")
    except (AttributeError, StopIteration, TypeError):
        return "unreported"


def _model_sources() -> dict:
    """Layer-1 model ids (``LAYER1_MODEL_KEYS``) and the local HF snapshot revision of each
    one's weights, read from the cache directory (no network)."""
    out = {}
    for key, repo in sorted(LAYER1_MODEL_KEYS.items()):
        path = try_to_load_from_cache(repo, "model.safetensors")
        cached = isinstance(path, str)
        out[key] = {"id": repo, "revision": Path(path).parent.name if cached else None,
                    "cached": cached}
    return out


def _load_models(sam3_in_loop: bool = True) -> LiveModels:
    """SAM 3 and EdgeTAM from the local HF cache (never downloads), with load memory."""
    os.environ[ALLOW_DOWNLOAD_ENV] = "0"
    rss0 = psutil.Process().memory_info().rss / 2**20
    t0 = time.perf_counter()
    detector, tracker, device = layer1_models(None, load=("sam3", "edgetam"))
    load = {"ms": (time.perf_counter() - t0) * 1e3, "rss_before_mb": rss0,
            "rss_mb": psutil.Process().memory_info().rss / 2**20,
            "mps_driver_mb": _mps_driver_mb(),
            "host_total_mb": psutil.virtual_memory().total / 2**20}
    print(f"Loaded SAM 3 + EdgeTAM on {device}: {load}", flush=True)
    return LiveModels(detector=detector, tracker=tracker, device=device,
                      precision={"sam3": _dtype(detector), "edgetam": _dtype(tracker)},
                      load=load)


class _ModelHolder:
    """Loads the models on first use only, so a fully reused sweep loads nothing."""

    def __init__(self, sam3_in_loop: bool, sources: dict):
        self.sam3_in_loop = sam3_in_loop
        self.sources = sources
        self.models: LiveModels | None = None

    def get(self, manifest: dict) -> LiveModels:
        if self.models is None:
            self.models = _load_models(self.sam3_in_loop)
            self.models.sources = copy.deepcopy(self.sources)
            manifest["models"] = self.models.log(self.sam3_in_loop)
        return self.models

    def expected(self, mode: Mode, prompt: str) -> dict:
        """What a run of ``mode`` with ``prompt`` would record, built without loading any
        model: the comparable policy and method parameters that reuse must match."""
        stub = LiveModels(detector=_STUB, tracker=_STUB, device="unloaded", precision={},
                          sources=self.sources)
        policy = mode.policy(stub, prompt, sam3_in_loop=self.sam3_in_loop)
        return {"policy": _comparable_policy(policy.run_params()),
                "method": _comparable_method(getattr(mode.method(), "run_params", None))}


_STUB = object()


def _normalized(value):
    return json.loads(json.dumps(jsonable(value)))


def _comparable_policy(params: dict | None) -> dict:
    """Policy parameters minus run outputs (``summary``, ``per_repeat``), devices (checked
    by the run itself) and ``trigger.tau_edge`` (set at attach; compared via the method)."""
    p = copy.deepcopy(params or {})
    for key in ("summary", "per_repeat"):
        p.pop(key, None)
    if isinstance(p.get("trigger"), dict):
        p["trigger"].pop("tau_edge", None)
    for model in (p.get("models") or {}).values():
        if isinstance(model, dict):
            model.pop("device", None)
    return _normalized(p)


def _comparable_method(params: dict | None) -> dict | None:
    """Method parameters minus the frozen-file provenance (path, hash, date)."""
    if params is None:
        return None
    p = copy.deepcopy(params)
    p.pop("thresholds_frozen", None)
    return _normalized(p)


# --- thresholds (ruling Q41) ------------------------------------------------------------

def _check_thresholds(record: dict) -> None:
    """The frozen ``pnp_maskless`` thresholds must be tuned with this run's mapping and depth."""
    if record.get("mapping") != MAPPING:
        raise ValueError(f"frozen exp8 thresholds have mapping {record.get('mapping')!r}; "
                         f"Experiment 8 runs mapping {MAPPING!r} (Q41)")
    if record.get("depth_source") != DEPTH_SOURCE:
        raise ValueError(f"frozen exp8 thresholds have depth_source "
                         f"{record.get('depth_source')!r}; the runs use {DEPTH_SOURCE!r} (Q41)")


def _check_method(method, record: dict) -> None:
    """A run's method uses the run mapping and, if maskless, exactly the frozen thresholds."""
    if getattr(method, "mapping", None) != record.get("mapping"):
        raise ValueError(f"{method.name}: mapping {getattr(method, 'mapping', None)!r} differs "
                         f"from the frozen thresholds' {record.get('mapping')!r} (Q41)")
    if isinstance(method, PnPMasklessMethod):
        for key in ("tau_occ", "tau_edge"):
            if getattr(method, key) != record.get(key):
                raise ValueError(f"{method.name}: {key} {getattr(method, key)} differs from the "
                                 f"frozen {record.get(key)}")


def _thresholds_log(record: dict) -> dict:
    provenance = record.get("_provenance") or {}
    return {key: record.get(key) for key in ("tau_occ", "tau_edge", "mapping", "depth_source",
                                             "constraint_unmet", "git_commit", "git_dirty",
                                             "date")} | {"sha256": provenance.get("sha256"),
                                                         "path": provenance.get("path")}


# --- labels, configs and specs ----------------------------------------------------------

def _prompt(clip) -> tuple[str, str]:
    """``(prompt, source)``: the mask cache's rule, else ``SYNTHETIC_PROMPTS`` by shape."""
    rule = cache_sam3_rule(clip)
    if rule["prompt"] is not None:
        return rule["prompt"], rule["prompt_source"]
    tokens = clip.id.split("/", 1)[-1].split("_")
    shape = next((token for token in tokens if token in SYNTHETIC_PROMPTS), None)
    if shape is None:
        raise ValueError(f"{clip.id}: no SAM 3 prompt (no mask-cache rule and no shape in "
                         f"SYNTHETIC_PROMPTS {sorted(SYNTHETIC_PROMPTS)})")
    return SYNTHETIC_PROMPTS[shape], "explicit"


def _intrinsics(spec: ClipSpec) -> str:
    return "dataset" if spec.loader in {"synthetic", "kubric", "ycbv"} else "estimated"


def _label(spec: ClipSpec, mode: Mode, intrinsics: str, *, smoke: bool = False,
           sam3_in_loop: bool = True) -> str:
    parts = [f"mask_policy={mode.name}", spec.landmark_source, DEPTH_SOURCE, f"K={intrinsics}",
             f"mapping={MAPPING}"]
    if not sam3_in_loop:
        parts.append("sam3_out_of_loop (spec 10)")
    parts += ["Experiment 8", PROTOCOL]
    if smoke:
        parts.append("smoke")
    return " / ".join(parts)


def _config(spec: ClipSpec, label: str, intrinsics: str,
            nominal_ms: dict[str, float] | None = None) -> RunConfig:
    return RunConfig(experiment=EXPERIMENT, mask_source=POLICY_MASK_SOURCE,
                     landmark_source=spec.landmark_source, seed=0, write_videos=False,
                     label=label, intrinsics_mode=intrinsics, depth_source=DEPTH_SOURCE,
                     nominal_ms=dict(nominal_ms or {}))


def _matrix_specs(clips: list[str], dev: bool) -> list[ClipSpec]:
    """The split's specs (evaluation unless ``dev``), as Experiment 5 splits; recordings
    (evaluation rows) stay in the list and are reported as skipped."""
    specs = [s for s in EVAL_MATRIX[EXPERIMENT] if bool(s.dev) == bool(dev)]
    if clips:
        specs = [s for s in specs if any(part in s.clip_id for part in clips)]
    return specs


# --- reuse --------------------------------------------------------------------------------

def _run_dirs(root: Path, clip_id: str, mode: Mode) -> Path:
    return Path(root) / EXPERIMENT / clip_id.replace("/", "__") / mode.method_name


def _params_match(doc: dict, mode: Mode, expected: dict) -> bool:
    """Same policy (name, prompt, models and their revisions, schedule/trigger parameters)
    and same method parameters (thresholds, history, gate and cleanup sizes)."""
    policy = doc.get("mask_policy") or {}
    return (policy.get("name") == mode.name
            and _comparable_policy(policy) == expected["policy"]
            and _comparable_method(doc.get("method_params")) == expected["method"])


def _latest_realtime_record(root: Path, clip_id: str, mode: Mode, label: str, repeats: int,
                            expected: dict) -> tuple[dict, Path] | None:
    folder = _run_dirs(root, clip_id, mode)
    for run_dir in sorted((p for p in folder.glob("*") if p.is_dir()),
                          key=lambda p: p.name, reverse=True):
        try:
            doc = json.loads((run_dir / "realtime.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (doc.get("method") == mode.method_name and doc.get("clip_id") == clip_id
                and doc.get("repeats") == repeats and doc.get("worker_kind") == "thread"
                and doc.get("fps_clock") == FPS
                and (doc.get("config") or {}).get("label") == label
                and _params_match(doc, mode, expected)):
            try:
                _verify_realtime(doc, mode)       # a run that failed verification is not reused
            except RuntimeError:
                continue
            return doc, run_dir
    return None


def _latest_quality(root: Path, clip_id: str, mode: Mode, label: str, nominal_ms: dict,
                    expected: dict) -> Path | None:
    """Newest complete quality run with exactly this label, policy, thresholds and nominal."""
    folder = _run_dirs(root, clip_id, mode)
    for run_dir in sorted((p for p in folder.glob("*") if p.is_dir()),
                          key=lambda p: p.name, reverse=True):
        try:
            run = json.loads((run_dir / "run.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (run.get("status") == "complete" and (run_dir / "metrics.json").is_file()
                and run.get("method") == mode.method_name and run.get("clip_id") == clip_id
                and (run.get("config") or {}).get("label") == label
                and ((run.get("config") or {}).get("nominal_ms") or {}) == (nominal_ms or {})
                and _params_match(run, mode, expected)):
            return run_dir
    return None


def _quality_nominal(mode: Mode, timing_doc: dict | None) -> tuple[dict, str]:
    """``(nominal_ms, kind)`` for the DeferredWorker quality run from its realtime run."""
    if not mode.jobs:
        return {}, NO_JOBS_NOMINAL
    if timing_doc is None:
        return {}, "unavailable: no timing run"
    measured = measure_nominal_ms(timing_doc)
    if SEGMENTATION not in measured:
        return {}, ("unavailable: no segmentation job completed in the timing run "
                    "(DeferredWorker default 5-frame delay)")
    return {SEGMENTATION: measured[SEGMENTATION]}, "measured"


# --- the R19 gate (as Experiments 5 and 6) ------------------------------------------------

def _assert_timing_host_idle() -> None:
    """R19/Q16 gate, checked once immediately before the serialized timing batch."""
    load1 = os.getloadavg()[0]
    if load1 >= 4.0:
        raise RuntimeError(f"R19 timing gate: 1-minute host load is {load1:.2f} (must be < 4)")
    active = []
    markers = ("pytest", "run_exp", "benchmark", "torchrun")
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            if process.info["pid"] == os.getpid():
                continue
            command = " ".join(process.info.get("cmdline") or []).lower()
            if any(marker in command for marker in markers):
                active.append(f"pid={process.info['pid']} {command[:140]}")
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    if active:
        raise RuntimeError("R19 timing gate: another benchmark/test process is active: "
                           + "; ".join(active[:5]))


# --- manifest -------------------------------------------------------------------------------

def _save_manifest(path: Path, manifest: dict) -> None:
    manifest["n_complete_timing"] = sum(r.get("timing_status") == "complete"
                                        for r in manifest["runs"])
    manifest["n_complete_quality"] = sum(r.get("quality_status") == "complete"
                                         for r in manifest["runs"])
    manifest["n_errors"] = len(manifest["errors"])
    write_json(path, manifest)


def _git_provenance() -> dict:
    """``runlog.git_info()`` plus ``git_tracked_dirty``: changes to tracked files only, so a
    tree that is dirty only through untracked files (notes, results) is distinguishable."""
    info = git_info()
    result = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                            cwd=REPO_DIR, capture_output=True, text=True, check=False)
    info["git_tracked_dirty"] = (bool(result.stdout.strip()) if result.returncode == 0
                                 else None)
    return info


def _mode_order(clip_index: int) -> list[Mode]:
    """Timing order for the ``clip_index``-th clip: ``MODES`` rotated by the index, so no
    mode always runs first (warm-up) or last (heat) in the serialized batch."""
    k = clip_index % len(MODES)
    return list(MODES[k:] + MODES[:k])


def _new_manifest(root: Path, specs: list[ClipSpec], args, thresholds: dict,
                  repeats: int, sources: dict) -> tuple[Path, dict]:
    started = time.strftime("%Y%m%d-%H%M%S")
    out = Path(root) / EXPERIMENT
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"manifest_{started}.json"
    sam3_in_loop = not args.sam3_out_of_loop
    records = []
    for spec in specs:
        if spec.skip_reason:
            continue
        for mode in MODES:
            records.append({
                "clip": spec.clip_id, "split": "dev" if spec.dev else "eval",
                "mode": mode.name, "method": mode.method_name, "n": mode.n,
                "label": _label(spec, mode, _intrinsics(spec), smoke=args.smoke,
                                sam3_in_loop=sam3_in_loop),
                "timing_status": "not started", "quality_status": "not started"})
    manifest = {
        "mode": args.mode, "experiment": EXPERIMENT, "protocol": PROTOCOL,
        "split": "dev" if args.dev else "eval", "smoke": bool(args.smoke),
        "started": started, "clips_filter": list(args.clips), "repeats": repeats,
        "fps_clock": FPS, "worker_kind": "thread", "mapping": MAPPING,
        "depth_source": DEPTH_SOURCE, "modes": [m.name for m in MODES],
        "thresholds": _thresholds_log(thresholds),
        "models": {"loaded": False, "sam3_in_live_loop": sam3_in_loop,
                   "sources": copy.deepcopy(sources),
                   "model_ids": {k: v.get("id") for k, v in sources.items()},
                   "note": "no model loaded in this invocation: every needed run was reused"},
        **_git_provenance(), "timing_mode_order": {},
        "synthetic_prompts": dict(SYNTHETIC_PROMPTS),
        "synthetic_prompt_probe_note": SYNTHETIC_PROMPT_PROBE_NOTE, "prompts": {},
        "runs": records, "errors": [], "skipped": [],
        "recording_skips": [{"clip": s.clip_id, "reason": s.skip_reason}
                            for s in specs if s.skip_reason],
        "timing_gate": "R19 idle host; three-repeat thread worker; serialized per clip",
        "quality_nominal_note": ("seg_every_frame and silhouette_only submit no segmentation "
                                 "jobs: their DeferredWorker quality runs use no nominal. A jobs mode "
                                 "whose timing run completed no segmentation job borrows the "
                                 "median measured nominal of the clip's other jobs modes "
                                 "(derived; same EdgeTAM job)"),
    }
    _save_manifest(path, manifest)
    return path, manifest


def _row(manifest: dict, clip_id: str, mode: Mode) -> dict:
    return next(r for r in manifest["runs"] if r["clip"] == clip_id and r["mode"] == mode.name)


def _iter_loaded(specs: list[ClipSpec], manifest: dict):
    for spec in specs:
        if spec.skip_reason:
            continue
        try:
            clip, problems = load_spec(spec)
        except (FileNotFoundError, ValueError) as exc:
            manifest["skipped"].append({"clip": spec.clip_id,
                                        "reason": f"{type(exc).__name__}: {exc}"})
            for row in manifest["runs"]:
                if row["clip"] == spec.clip_id:
                    row.setdefault("load_error", f"{type(exc).__name__}: {exc}")
            continue
        for issue in problems:
            manifest["skipped"].append({"clip": spec.clip_id, "reason": issue})
        yield clip, spec


def _record_error(manifest: dict, phase: str, clip: str, mode: str, label: str,
                  exc: Exception) -> None:
    manifest["errors"].append({"phase": phase, "clip": clip, "mode": mode, "label": label,
                               "error": f"{type(exc).__name__}: {exc}",
                               "traceback": traceback.format_exc()})
    print(f"ERROR {phase} {clip} {mode}: {exc}", flush=True)


def _calls(summary: dict | None) -> dict:
    summary = summary or {}
    return {key: summary.get(key) for key in ("calls", "jobs", "late_masks", "reinits",
                                              "reinit_failures", "reinit_skipped_min_gap",
                                              "sync_ms_total", "lock_wait_ms_total")}


def _timing_summary(doc: dict, run_path: Path) -> dict:
    per_repeat = (doc.get("mask_policy") or {}).get("per_repeat") or []
    return {"timing_status": "complete", "timing_run_id": run_path.name,
            "timing_run_dir": str(run_path), "timing_nominal_ms": doc.get("nominal_ms", {}),
            "timing": {key: doc.get(key) for key in ("fps", "latency_p50_ms", "latency_p95_ms",
                                                     "startup_ms", "budget_ms_per_100",
                                                     "n_frames_processed", "memory")},
            "timing_segmentation": [_calls(s) for s in per_repeat]}


def _verify_realtime(doc: dict, mode: Mode) -> None:
    """F2 carry: realtime.json holds the policy parameters written after ``attach``."""
    policy = doc.get("mask_policy") or {}
    if policy.get("name") != mode.name:
        raise RuntimeError(f"realtime.json mask_policy is {policy.get('name')!r}, not {mode.name}")
    if mode.name == "silhouette_plus_triggered" and (policy.get("trigger") or {}).get(
            "tau_edge") is None:
        raise RuntimeError("realtime.json mask_policy trigger tau_edge is None")


# --- phases -------------------------------------------------------------------------------

def _clip_plan(specs: list[ClipSpec], manifest: dict, holder: _ModelHolder):
    """Yield ``(clip, spec, prompt, expected_by_mode)`` for each loadable clip, with its
    prompt recorded in the manifest (also when every run is reused)."""
    for clip, spec in _iter_loaded(specs, manifest):
        try:
            prompt, source = _prompt(clip)
            manifest["prompts"][clip.id] = {"prompt": prompt, "source": source}
            probe = SYNTHETIC_PROMPT_PROBE.get(clip.id)
            if probe is not None:
                manifest["prompts"][clip.id]["probe"] = {
                    "prompt": probe[0], "n_instances": probe[1], "best_iou": probe[2],
                    "matches_prompt": probe[0] == prompt}
        except Exception as exc:
            for mode in MODES:
                row = _row(manifest, clip.id, mode)
                row.update(timing_status="error", quality_status="error",
                           timing_error=f"{type(exc).__name__}: {exc}",
                           quality_error=f"{type(exc).__name__}: {exc}")
            _record_error(manifest, "plan", clip.id, "*", "", exc)
            continue
        expected = {}
        for mode in MODES:       # a failure belongs to its mode and is raised at its turn
            try:
                expected[mode.name] = holder.expected(mode, prompt)
            except Exception as exc:
                expected[mode.name] = exc
        yield clip, spec, prompt, expected


def _run_timing(root: Path, specs: list[ClipSpec], manifest: dict, manifest_path: Path, *,
                holder: _ModelHolder, thresholds: dict, repeats: int, skip_done: bool) -> None:
    pending = []
    for clip, _, _, expected in _clip_plan(specs, manifest, holder):
        for mode in MODES:
            row = _row(manifest, clip.id, mode)
            found = (_latest_realtime_record(root, clip.id, mode, row["label"], repeats,
                                             expected[mode.name])
                     if skip_done and not isinstance(expected[mode.name], Exception) else None)
            if found is not None:
                doc, run_path = found
                row.update(_timing_summary(doc, run_path), timing_reused=True)
                continue
            pending.append(row)
    _save_manifest(manifest_path, manifest)
    if not pending:
        manifest["timing_gate_passed"] = True
        manifest["timing_gate_note"] = "all required timing artifacts reused"
        _save_manifest(manifest_path, manifest)
        return
    try:
        _assert_timing_host_idle()
    except (RuntimeError, PermissionError) as exc:
        reason = (f"not run: cannot verify R19 idle host: {exc}"
                  if isinstance(exc, PermissionError) else f"not run: {exc}")
        for row in pending:
            row.update(timing_status="not run", timing_error=reason)
        manifest.setdefault("timing_skips", []).append({"reason": reason,
                                                          "n_conditions": len(pending)})
        manifest["timing_gate_passed"] = False
        manifest["timing_gate_note"] = reason
        print(f"SKIP TIMING: {reason}", flush=True)
        _save_manifest(manifest_path, manifest)
        return
    manifest["timing_gate_passed"] = True
    manifest["timing_gate_note"] = "fresh R19 idle-host check passed"
    _save_manifest(manifest_path, manifest)

    pending_keys = {(row["clip"], row["mode"]) for row in pending}
    loaded_specs = [s for s in specs if any(k[0] == s.clip_id for k in pending_keys)]
    # the index counts the whole split (not only pending or --clips-filtered clips), so a
    # resumed or filtered run keeps each clip's order
    split = _matrix_specs([], dev=bool(specs[0].dev)) if specs else []
    split_index = {x.clip_id: i for i, x in enumerate(x for x in split if not x.skip_reason)}
    for clip, spec, prompt, expected in _clip_plan(loaded_specs, manifest, holder):
        order = _mode_order(split_index[spec.clip_id])
        manifest["timing_mode_order"][clip.id] = [m.name for m in order]
        for mode in order:
            if (clip.id, mode.name) not in pending_keys:
                continue
            row = _row(manifest, clip.id, mode)
            try:
                if isinstance(expected[mode.name], Exception):
                    raise expected[mode.name]
                models = holder.get(manifest)
                method = mode.method()
                _check_method(method, thresholds)
                policy = mode.policy(models, prompt, sam3_in_loop=holder.sam3_in_loop)
                cfg = _config(spec, row["label"], _intrinsics(spec))
                run_path = run_realtime(clip, method, cfg, worker_kind="thread",
                                        repeats=repeats, fps=FPS, out_root=root,
                                        mask_policy=policy)
                doc = json.loads((run_path / "realtime.json").read_text())
                _verify_realtime(doc, mode)
                row.update(_timing_summary(doc, run_path), timing_reused=False)
                print(f"TIMING {clip.id} {mode.name}: fps {doc.get('fps'):.2f}, "
                      f"p95 {doc.get('latency_p95_ms'):.0f} ms -> {run_path}", flush=True)
            except Exception as exc:
                row.update(timing_status="error", timing_error=f"{type(exc).__name__}: {exc}")
                _record_error(manifest, "timing", clip.id, mode.name, row["label"], exc)
            _save_manifest(manifest_path, manifest)


def _clip_nominals(root: Path, manifest: dict, clip_id: str, repeats: int,
                   expected: dict) -> dict[str, tuple[dict, str, str | None, Path | None]]:
    """Per mode ``(nominal_ms, kind, source_run_id, own timing run dir)``. All jobs modes submit the same
    EdgeTAM ``"segmentation"`` job, so one whose timing run completed none (e.g. a trigger
    that never fired) borrows the median of the clip's measured ones, labelled ``derived``
    (as Experiment 6 borrows a matching timing row)."""
    out = {}
    for mode in MODES:
        row = _row(manifest, clip_id, mode)
        timing = (None if isinstance(expected[mode.name], Exception) else
                  _latest_realtime_record(root, clip_id, mode, row["label"], repeats,
                                          expected[mode.name]))
        nominal, kind = _quality_nominal(mode, None if timing is None else timing[0])
        out[mode.name] = (nominal, kind, None if timing is None else timing[1].name,
                          None if timing is None else timing[1])
    measured = {name: value[0][SEGMENTATION] for name, value in out.items()
                if value[1] == "measured"}
    for mode in MODES:
        nominal, kind, source, own = out[mode.name]
        if mode.jobs and kind != "measured" and measured:
            values = sorted(measured.values())
            mid = len(values) // 2
            median = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
            out[mode.name] = ({SEGMENTATION: float(median)},
                              f"derived: median of {', '.join(sorted(measured))} timing runs "
                              f"(same EdgeTAM segmentation job); own run {kind}",
                              ",".join(out[name][2] for name in sorted(measured)), own)
    return out


def _stamp_nominal(run_dir: Path, kind: str, source_run_ids: str | None) -> None:
    """Record the nominal's provenance in the quality run's own run.json (``exp8_nominal``),
    so the report can label it without the manifest."""
    path = run_dir / "run.json"
    run = json.loads(path.read_text())
    run["exp8_nominal"] = {"nominal_kind": kind, "nominal_source_run_ids": source_run_ids}
    write_json(path, run)


def _run_quality(root: Path, specs: list[ClipSpec], manifest: dict, manifest_path: Path, *,
                 holder: _ModelHolder, thresholds: dict, repeats: int,
                 skip_done: bool) -> None:
    for clip, spec, prompt, expected in _clip_plan(specs, manifest, holder):
        nominals = _clip_nominals(root, manifest, clip.id, repeats, expected)
        for mode in MODES:
            row = _row(manifest, clip.id, mode)
            try:
                if isinstance(expected[mode.name], Exception):
                    raise expected[mode.name]
                nominal_ms, kind, source_run_id, own_timing = nominals[mode.name]
                row.update(nominal_ms=nominal_ms, nominal_kind=kind,
                           nominal_source_run_id=source_run_id)
                if own_timing is not None and not row.get("timing_run_dir"):
                    # --quality alone: point the row at the timing run it was paired with
                    row.update(timing_run_dir=str(own_timing), timing_run_id=own_timing.name)
                path = (_latest_quality(root, clip.id, mode, row["label"], nominal_ms,
                                        expected[mode.name]) if skip_done else None)
                reused = path is not None
                if path is None:
                    models = holder.get(manifest)
                    method = mode.method()
                    _check_method(method, thresholds)
                    policy = mode.policy(models, prompt, sam3_in_loop=holder.sam3_in_loop)
                    cfg = _config(spec, row["label"], _intrinsics(spec), nominal_ms)
                    path = run_offline(clip, method, cfg, out_root=root, mask_policy=policy)
                    _stamp_nominal(path, kind, source_run_id)
                run = json.loads((path / "run.json").read_text())
                metrics = json.loads((path / "metrics.json").read_text())
                row.update(quality_status="complete", quality_run_id=path.name,
                           quality_run_dir=str(path), quality_reused=reused,
                           quality={"jandf": metrics.get("jandf"),
                                    "lost_frac": metrics.get("lost_frac"),
                                    "occlusion_error": metrics.get("occlusion_error"),
                                    **_calls((run.get("mask_policy") or {}).get("summary"))})
                print(f"QUALITY {clip.id} {mode.name} [{kind}] -> {path}", flush=True)
            except Exception as exc:
                row.update(quality_status="error", quality_error=f"{type(exc).__name__}: {exc}")
                _record_error(manifest, "quality", clip.id, mode.name, row["label"], exc)
            _save_manifest(manifest_path, manifest)


def run(args) -> int:
    if args.smoke and Path(args.root).resolve() == Path(RUNS_DIR).resolve():
        raise ValueError("--smoke runs must go to a scratch --root, not the runs directory")
    os.environ[ALLOW_DOWNLOAD_ENV] = "0"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    thresholds = load_thresholds()
    _check_thresholds(thresholds)
    repeats = 1 if args.smoke else REPEATS
    specs = _matrix_specs(args.clips, args.dev)
    sources = _model_sources()
    manifest_path, manifest = _new_manifest(args.root, specs, args, thresholds, repeats, sources)
    holder = _ModelHolder(sam3_in_loop=not args.sam3_out_of_loop, sources=sources)
    if args.mode in {"timing", "all"}:
        _run_timing(args.root, specs, manifest, manifest_path, holder=holder,
                    thresholds=thresholds, repeats=repeats, skip_done=args.skip_done)
    if args.mode == "timing" and manifest.get("timing_gate_passed") is False:
        return 2
    if args.mode == "all" and manifest.get("timing_gate_passed") is False:
        print("Quality sweep not started because the R19 timing gate did not pass.", flush=True)
        return 2
    if args.mode in {"quality", "all"}:
        _run_quality(args.root, specs, manifest, manifest_path, holder=holder,
                     thresholds=thresholds, repeats=repeats, skip_done=args.skip_done)
    _save_manifest(manifest_path, manifest)
    print(f"Done: {manifest['n_complete_timing']} timing, {manifest['n_complete_quality']} "
          f"quality, {len(manifest['errors'])} errors; manifest {manifest_path}", flush=True)
    return int(bool(manifest["errors"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--timing", action="store_true", help="three-repeat realtime runs")
    modes.add_argument("--quality", action="store_true",
                       help="DeferredWorker quality runs with the measured nominals")
    modes.add_argument("--all", action="store_true", help="timing, then quality")
    parser.add_argument("--dev", action="store_true", help="development split instead of evaluation")
    parser.add_argument("--clips", nargs="*", default=[], help="filter clip ids by substring")
    parser.add_argument("--root", type=Path, default=RUNS_DIR)
    parser.add_argument("--smoke", action="store_true",
                        help="one repeat, labelled smoke; needs a scratch --root")
    parser.add_argument("--sam3-out-of-loop", action="store_true",
                        help="spec 10 memory fallback: no SAM 3 re-init in the triggered mode")
    parser.add_argument("--no-skip-done", dest="skip_done", action="store_false",
                        help="repeat complete runs rather than resume")
    parser.set_defaults(skip_done=True)
    args = parser.parse_args()
    args.mode = "all" if args.all else ("timing" if args.timing else "quality")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
