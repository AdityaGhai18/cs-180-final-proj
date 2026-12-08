"""Which clips each experiment runs on: the clip guide's First evaluation batch, transcribed.

``EVAL_MATRIX[exp]`` lists one ``ClipSpec`` per (clip, landmark source). The source of truth
is ``geometry/evaluation_clips.md`` §First evaluation batch; ``tests/test_matrix.py`` parses
that table and checks this transcription against it.

Development split (clip guide, "Development set"): the seed-0 synthetic scenes, DAVIS
``car-shadow`` and TMT ``dl_bookI_s1``. Everything else is evaluation-only. The guide's
"initial diagnostics" list (Book I, the mug, the DAVIS clips) is a viewing order, not the
tuning set; only the clips named under "Development set" are used for tuning.

``iter_clips(exp)`` loads each spec's clip, attaches cached masks
(``data/cache/masks/<clip>/<source>.npz``) and landmark files
(``annotations/<clip>/<source>.json``) the loader did not attach, and skips with a printed
reason anything whose data is missing.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from ..data.clip import SCORING_ONLY_MASKS, Clip
from ..data.davis import davis_clip_id, load_davis
from ..data.davis_targets import DAVIS_TARGETS
from ..data.kubric import KUBRIC_ROOT, KUBRIC_SCENES, load_kubric
from ..data.masks import MASK_CACHE, load_masks
from ..data.pot280 import POT_VARIANTS, load_pot
from ..data.synthetic import load_synthetic
from ..data.tmt import load_tmt
from ..data.ycbv import YCBV_ROOT, YCBV_SELECTION, load_ycbv_scene
from ..groundtruth.schema import ANNOTATIONS_DIR, load_landmarks

SYNTHETIC_ROOT = Path(__file__).resolve().parents[2] / "data" / "synthetic"


@dataclass(frozen=True)
class ClipSpec:
    loader: str                 # key of LOADERS
    args: dict                  # keyword arguments for that loader
    mask_sources: list[str]     # every mask source the clip is run with
    landmark_source: str        # landmarks the runs are scored on
    dev: bool                   # development (tuning) clip
    # Ground truth the clip must carry for scoring (Q7). Never run inputs: they are not mask_sources.
    scoring_masks: tuple[str, ...] = ()
    # Set for rows that cannot run (recordings): iter_clips reports the reason without loading.
    skip_reason: str | None = None

    @property
    def clip_id(self) -> str:
        """The loaded clip's id, computed without touching the data."""
        a = self.args
        if self.loader == "synthetic":
            return f"synthetic/{a['name']}"
        if self.loader == "kubric":
            return f"kubric/{a['scene']}"
        if self.loader == "ycbv":
            r = a.get("frame_range")
            return f"ycbv/{a['scene']:06d}_{a['obj']:06d}" + (f"@{r[0]}-{r[1]}" if r else "")
        if self.loader == "tmt":
            return f"tmt/{a['name']}"
        if self.loader == "pot":
            return f"pot/{a['seq']}"
        if self.loader == "davis":
            return davis_clip_id(a["name"], a["instance_id"])
        if self.loader == "recording":
            return f"recording/{a['name']}"
        return f"{self.loader}/{a}"


# Loader name -> function(**args) -> Clip. Roots are read at call time so tests can patch them.
LOADERS: dict[str, Callable[..., Clip]] = {
    "synthetic": lambda name: load_synthetic(SYNTHETIC_ROOT / name),
    "kubric": lambda scene: load_kubric(KUBRIC_ROOT / scene),
    "ycbv": lambda scene, obj, frame_range=None: load_ycbv_scene(YCBV_ROOT, scene, obj, frame_range),
    "tmt": lambda name: load_tmt(name),
    "pot": lambda seq: load_pot(seq),
    "davis": lambda name, instance_id: load_davis(name, instance_id),
}


def _synthetic(names: list[str]) -> list[ClipSpec]:
    return [ClipSpec("synthetic", {"name": f"{n}_seed{seed}"}, ["gt"], "synthetic", dev=seed == 0)
            for n in names for seed in (0, 1)]


def _exp1() -> list[ClipSpec]:
    edge, quad = "edgetam_cached", "quad_from_corners"
    specs: list[ClipSpec] = []
    # Synthetic plane, cylinder, asymmetric x translate, turntable, turn-and-return, tilt (plane only)
    specs += _synthetic([f"{s}_{t}" for s in ("plane", "cylinder", "asymmetric")
                         for t in ("translate", "turntable", "turn_return")] + ["plane_tilt"])
    # Synthetic moving light; low-texture variants
    specs += _synthetic(["cylinder_lighting", "asymmetric_lighting",
                         "cylinder_turntable_lowtex", "plane_translate_lowtex"])
    # Kubric MOVi-E subset
    specs += [ClipSpec("kubric", {"scene": s}, ["gt"], "kubric", False) for s in KUBRIC_SCENES]
    # YCB-Video, up to 3 scenes (dataset visible masks)
    specs += [ClipSpec("ycbv", {"scene": p["scene"], "obj": p["obj"], "frame_range": p["frame_range"]},
                       ["gt"], "ycbv_render", False) for p in YCBV_SELECTION]
    # TMT dl_bookI_s1 (development); POT-280 V06, two variants: cached EdgeTAM, quad as control
    specs.append(ClipSpec("tmt", {"name": "dl_bookI_s1"}, [edge, quad], "tmt_corners", True))
    specs += [ClipSpec("pot", {"seq": v}, [edge, quad], "pot_corners", False) for v in POT_VARIANTS]
    # TMT dl_mugIII_s1: 4 corners + CoTracker3 pseudo-labels, scored separately
    specs += [ClipSpec("tmt", {"name": "dl_mugIII_s1"}, [edge], lm, False)
              for lm in ("tmt_corners", "cotracker3_pseudo")]
    # TMT dl_bookIII_s1
    specs.append(ClipSpec("tmt", {"name": "dl_bookIII_s1"}, [edge], "tmt_corners", False))
    # DAVIS car-roundabout, car-shadow (development), bmx-trees (both targets): gt and cached EdgeTAM
    for name in ("car-roundabout", "car-shadow", "bmx-trees"):
        specs += [ClipSpec("davis", {"name": name, "instance_id": i}, ["gt", edge], "tapvid",
                           name == "car-shadow") for i, _ in DAVIS_TARGETS[name]]
    # DAVIS dance-twirl, lab-coat: DAVIS ground-truth masks
    for name in ("dance-twirl", "lab-coat"):
        specs += [ClipSpec("davis", {"name": name, "instance_id": i}, ["gt"], "tapvid", False)
                  for i, _ in DAVIS_TARGETS[name]]
    return specs


def _exp2() -> list[ClipSpec]:
    """Geometry/mapping evaluation clips; DAVIS entries provide novel-view panels only."""
    specs = _synthetic([f"{s}_{t}" for s in ("plane", "cylinder", "asymmetric")
                        for t in ("translate", "turntable", "turn_return")] + ["plane_tilt"])
    specs += [ClipSpec("ycbv", {"scene": p["scene"], "obj": p["obj"],
                                 "frame_range": p["frame_range"]},
                       ["gt"], "ycbv_render", False) for p in YCBV_SELECTION]
    # Use ground-truth masks for the panels. The clip loader still needs TAP-Vid landmarks,
    # even though Experiment 2 does not score them, so that the shared ClipSpec loader works.
    for name in ("car-roundabout", "car-shadow", "bmx-trees"):
        specs += [ClipSpec("davis", {"name": name, "instance_id": instance_id},
                           ["gt"], "tapvid", name == "car-shadow")
                  for instance_id, _prompt in DAVIS_TARGETS[name]]
    return specs


NO_RECORDINGS = "no recordings (decision-log row 10)"


def _recording(name: str, mask_sources: list[str] | None = None) -> ClipSpec:
    """A clip-guide "Rec." row: kept in the matrix, reported as skipped (decision-log row 10)."""
    return ClipSpec("recording", {"name": name}, mask_sources or ["edgetam_cached"], "recording",
                    False, skip_reason=NO_RECORDINGS)


def _kubric() -> list[ClipSpec]:
    return [ClipSpec("kubric", {"scene": s}, ["gt"], "kubric", False) for s in KUBRIC_SCENES]


def _ycbv() -> list[ClipSpec]:
    return [ClipSpec("ycbv", {"scene": p["scene"], "obj": p["obj"], "frame_range": p["frame_range"]},
                     ["gt"], "ycbv_render", False) for p in YCBV_SELECTION]


def _davis(name: str, sources: list[str]) -> list[ClipSpec]:
    return [ClipSpec("davis", {"name": name, "instance_id": i}, list(sources), "tapvid",
                     name == "car-shadow") for i, _ in DAVIS_TARGETS[name]]


def _ext_rows() -> dict[str, list[ClipSpec]]:
    """Experiments 4-9, one entry per clip-guide row of the "Experiments 4-9" table.

    Mask sources are run inputs only. ``silhouette_gt`` and ``occluder_gt`` are scoring-only
    (Q7): the occluder sweep runs on the visible ``gt`` and lists them in ``scoring_masks``.
    """
    edge = "edgetam_cached"
    cyl_asym = _synthetic([f"{s}_{t}" for s in ("cylinder", "asymmetric")
                           for t in ("turntable", "turn_return")])
    turn_away = _synthetic(["asymmetric_turn_away_return_long"])
    occ = [ClipSpec(c.loader, c.args, c.mask_sources, c.landmark_source, c.dev,
                    scoring_masks=("silhouette_gt", "occluder_gt"))
           for c in _synthetic(["asymmetric_occlude_return_long"])]
    plane = _synthetic(["plane_translate"])
    cam_rot = _synthetic(["asymmetric_cam_rot_center"])
    sheets = _synthetic(["sheet_bend", "sheet_fold"])
    # 4 corners and CoTracker3 pseudo-labels, scored separately (as in Exp 1)
    mug = [ClipSpec("tmt", {"name": "dl_mugIII_s1"}, [edge], lm, False)
           for lm in ("tmt_corners", "cotracker3_pseudo")]
    book3 = [ClipSpec("tmt", {"name": "dl_bookIII_s1"}, [edge], "tmt_corners", False)]
    garment = _davis("dance-twirl", ["garment_cached"]) + _davis("lab-coat", ["garment_cached"])
    return {
        "exp4": cyl_asym + plane + _kubric() + _ycbv() + mug + _davis("car-roundabout", ["gt", edge])
        + _davis("car-shadow", ["gt", edge]) + [_recording("stationary_lighting")],
        "exp5": cyl_asym + turn_away + occ + _ycbv() + book3
        + [_recording("rigid_turn_return"), _recording("rigid_occlude_return")],
        "exp6": cyl_asym + turn_away + cam_rot + _ycbv() + _davis("car-roundabout", ["gt", edge])
        + [_recording("rigid_turn_return"), _recording("rigid_occlude_return")],
        "exp7": sheets + garment + [_recording("cloth_gentle_bend")],
        "exp8": cyl_asym + turn_away + occ + book3 + _davis("car-roundabout", ["gt", edge])
        + _davis("car-shadow", ["gt", edge]) + _davis("bmx-trees", ["gt"])
        + [_recording("rigid_turn_return"), _recording("rigid_occlude_return")],
        "exp9": cyl_asym + cam_rot + _kubric() + _ycbv() + _davis("car-roundabout", ["gt", edge]),
        # Exp 10 (image-to-3D shape completion): the turn-away and turn-return synthetic clips
        # (seeds 0 and 1), YCB-Video, and DAVIS car-roundabout with both mask sources.
        "exp10": _synthetic(["asymmetric_turn_away_return_long", "asymmetric_turn_return"])
        + _ycbv() + _davis("car-roundabout", ["gt", edge]),
    }


_EXP1_SPECS = _exp1()
# Every row in the first evaluation batch is shared by Exp 1 and Exp 3.
EVAL_MATRIX: dict[str, list[ClipSpec]] = {"exp1": _EXP1_SPECS, "exp2": _exp2(), "exp3": list(_EXP1_SPECS),
                                    **_ext_rows()}


def load_spec(spec: ClipSpec) -> tuple[Clip, list[str]]:
    """Load ``spec``'s clip with its cached masks and landmarks attached.

    Returns ``(clip, problems)``; ``problems`` names mask sources that could not be attached.
    Raises FileNotFoundError when the clip itself or its landmark source is missing.
    """
    clip = LOADERS[spec.loader](**spec.args)
    problems = []
    for src in spec.mask_sources:
        if src in clip.masks:
            continue
        try:
            clip.masks[src] = load_masks(clip.id, src, root=MASK_CACHE)
        except FileNotFoundError as e:
            problems.append(f"mask source {src!r}: {e}")
    problems += [f"scoring mask {m!r} missing" for m in spec.scoring_masks if m not in clip.masks]
    if spec.landmark_source not in clip.landmarks:
        path = Path(ANNOTATIONS_DIR) / clip.id.replace("/", "__") / f"{spec.landmark_source}.json"
        if not path.exists():
            raise FileNotFoundError(f"no {spec.landmark_source!r} landmarks for {clip.id} at {path}")
        clip.landmarks[spec.landmark_source] = load_landmarks(path)
    if not clip.landmarks[spec.landmark_source].landmarks:
        raise ValueError(f"{clip.id}: the {spec.landmark_source!r} landmark set has no landmarks "
                         f"(notes: {clip.landmarks[spec.landmark_source].notes[:200]!r})")
    return clip, problems


def available_mask_sources(clip: Clip, spec: ClipSpec) -> list[str]:
    """The spec's run-input mask sources that the loaded clip has, in spec order.

    Scoring-only sources (Q7) are never advertised, even if a custom spec lists them.
    """
    return [m for m in spec.mask_sources if m in clip.masks and m not in SCORING_ONLY_MASKS]


def iter_clips(exp: str, specs: list[ClipSpec] | None = None,
               skipped: list[tuple[ClipSpec, str]] | None = None) -> Iterator[tuple[Clip, ClipSpec]]:
    """Yield ``(clip, spec)`` for ``specs`` (default ``EVAL_MATRIX[exp]``), loading lazily.

    A clip whose data is missing is skipped: the reason is printed and appended to
    ``skipped`` as ``(spec, reason)``. A missing mask source is reported the same way, and the
    clip is still yielded with the sources it has (see ``available_mask_sources``). A spec with
    ``skip_reason`` (the "Rec." rows) is reported as skipped without loading anything.
    """
    for spec in (EVAL_MATRIX[exp] if specs is None else specs):
        if spec.skip_reason is not None:
            print(f"skip {spec.clip_id} ({spec.landmark_source}): {spec.skip_reason}")
            if skipped is not None:
                skipped.append((spec, spec.skip_reason))
            continue
        try:
            clip, problems = load_spec(spec)
        except (FileNotFoundError, ValueError) as e:
            reason = f"{type(e).__name__}: {e}"
            print(f"skip {spec.clip_id} ({spec.landmark_source}): {reason}")
            if skipped is not None:
                skipped.append((spec, reason))
            continue
        for p in problems:
            print(f"skip {spec.clip_id} {p}")
            if skipped is not None:
                skipped.append((spec, p))
        yield clip, spec
