"""CoTracker3 pseudo-labels where no exact landmarks exist (spec §6.5 "cotracker3").

CoTracker3 is a labelling tool only; it is never a component of any method.

- Model: the official ``facebookresearch/co-tracker`` repository at the pinned
  ``COTRACKER_COMMIT``, loaded through ``torch.hub`` (``cotracker3_offline``). Loading is
  offline: the repository and the ``scaled_offline.pth`` checkpoint must already be in the
  torch hub cache, unless ``WRAP3D_ALLOW_DOWNLOAD=1``. Runs on MPS when available, else CPU,
  in float32 (a 25M-parameter model where sub-pixel accuracy matters); an MPS failure falls
  back to CPU and is logged.
- Resolution: frames are resized to the model's 384x512 on the CPU (the predictor's own
  bilinear, align_corners=True step) and tracks are mapped back; inputs and outputs here are
  original-resolution pixel centres, so the round trip is measured in original pixels.
- Long clips: one model call over T frames grows super-linearly in time and memory on MPS
  (mug, 24 GB machine: 60 frames 4 s, 240 frames 314 s, 1047 frames thrashes swap). Clips
  longer than ``window`` (default 60, the model's training window) run ``track_anchored``:
  each window is the query frame followed by the next ``window - 1`` frames, always queried at
  the original seeds, and consecutive windows overlap by ``OVERLAP`` (8) frames. Two windows
  are independent matches against frame 0, so a track whose windows disagree by more than
  2 px on the overlap (frames visible in both) loses both windows' frames. Measured on the mug
  (round trip kept, median): chaining 60-frame windows (re-querying at the previous estimate)
  0/25, 8-15 px; chaining 240-frame calls 1/25, about 3.2 px; anchored 25/25, 0.67 px. The
  anchored round trip compares only frames 0 and T-1, which is why the seams are checked.
- Validation (``validate_on_tapvid``): TAP-Vid points are queried at their first visible frame
  and scored on later visible frames (TAP-Vid's "query first" protocol), with the same
  windowing as the labels. DAVIS clips are short, so anchor gaps beyond ~90 frames are unvalidated.
- Labelling (``pseudo_label``): ``goodFeaturesToTrack`` seeds in the eroded first-frame mask,
  tracked forward, then back from the last frame; a track is kept only if it returns within
  ``ROUND_TRIP_TOL_PX`` (2 px) of its seed. Labels always carry the validation error.
"""
from __future__ import annotations

import logging
import os
import warnings

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from collections.abc import Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ..data.clip import Clip, frames_sha256  # noqa: E402
from .schema import Landmark, LandmarkSet  # noqa: E402

COTRACKER_COMMIT = "82e02e8029753ad4ef13cf06be7f4fc5facdda4d"   # main on 2026-11-30
COTRACKER_REPO = "facebookresearch/co-tracker"
CHECKPOINT_URL = "https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth"
CHECKPOINT_SHA256 = "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834"
ALLOW_DOWNLOAD_ENV = "WRAP3D_ALLOW_DOWNLOAD"   # same opt-in as wrap3d.depth
ROUND_TRIP_TOL_PX = 2.0
WINDOW = 60
OVERLAP = 8

log = logging.getLogger(__name__)


def _hub_paths() -> tuple[Path, Path]:
    hub = Path(torch.hub.get_dir())
    repo_dir = hub / f"{COTRACKER_REPO.replace('/', '_')}_{COTRACKER_COMMIT}"
    return repo_dir, hub / "checkpoints" / Path(CHECKPOINT_URL).name


def load_cotracker(device=None):
    """The ``cotracker3_offline`` predictor at ``COTRACKER_COMMIT`` on MPS, else CPU."""
    repo_dir, ckpt = _hub_paths()
    missing = [str(p) for p in (repo_dir, ckpt) if not p.exists()]
    if missing and os.environ.get(ALLOW_DOWNLOAD_ENV) != "1":
        raise RuntimeError(
            f"CoTracker3 is not in the torch hub cache (missing {missing}). It needs "
            f"github.com/{COTRACKER_REPO} at {COTRACKER_COMMIT} and {CHECKPOINT_URL} "
            f"(101,890,938 B). After the download is approved, set {ALLOW_DOWNLOAD_ENV}=1 once.")
    model = torch.hub.load(f"{COTRACKER_REPO}:{COTRACKER_COMMIT}", "cotracker3_offline",
                           trust_repo=True, skip_validation=True, verbose=False)
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        model = model.to(device)
    except RuntimeError as e:
        log.warning("cotracker3: cannot move to %s (%s); falling back to cpu", device, e)
        model = model.to("cpu")
    model.eval()
    log.info("loaded cotracker3_offline@%s on %s (float32)", COTRACKER_COMMIT[:8], _device(model))
    return model


def _device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cpu")


_MPS_FALLBACK = "is not currently supported on the MPS backend"
_logged_fallbacks: set[str] = set()


def _log_mps_fallbacks(caught) -> None:
    """Log PyTorch's per-op MPS->CPU fallback warnings once each; re-raise any other warning."""
    for w in caught:
        msg = str(w.message)
        if _MPS_FALLBACK not in msg:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        elif msg not in _logged_fallbacks:
            _logged_fallbacks.add(msg)
            log.info("cotracker3: %s", msg.split(" (Triggered")[0])


def _run(model, frames: Sequence[np.ndarray], queries: np.ndarray):
    """One model call over ``frames``; returns (tracks (N,T,2), visible (N,T)) as numpy."""
    dev = _device(model)
    video = torch.from_numpy(np.stack([np.asarray(f) for f in frames])).permute(0, 3, 1, 2)
    q = torch.as_tensor(np.asarray(queries, np.float32))[None]
    h, w = video.shape[-2:]
    shape = tuple(getattr(model, "interp_shape", (h, w)))
    scale = torch.tensor([(w - 1) / (shape[1] - 1), (h - 1) / (shape[0] - 1)], dtype=torch.float64)
    if shape != (h, w):
        # The predictor's own first step (bilinear, align_corners=True), done here on the CPU in
        # chunks so the full-resolution clip never sits on the device; its resize is then identity.
        video = torch.cat([F.interpolate(c.float(), shape, mode="bilinear", align_corners=True)
                           for c in video.split(100)])
        q = q.clone()
        q[..., 1:] /= scale.float()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tracks, vis = model(video[None].float().to(dev), queries=q.to(dev))
        _log_mps_fallbacks(caught)
    except (RuntimeError, NotImplementedError) as e:
        if dev.type != "mps":
            raise
        log.warning("cotracker3: %s on mps; falling back to cpu", e)
        model.to("cpu")
        tracks, vis = model(video[None].float(), queries=q)
    tracks = tracks[0].permute(1, 0, 2).cpu().double() * scale
    tracks = tracks.numpy()
    return tracks, vis[0].permute(1, 0).cpu().numpy().astype(bool)


@dataclass
class Tracked:
    """``track_anchored`` output. ``keep`` (N,T) is False on segments dropped by a failed seam
    check; ``seam_px`` (N,S) is each track's disagreement at each seam (NaN: unchecked, no frame
    of the overlap visible in both windows); ``seams`` are the frames where ownership passes to
    the next window."""
    tracks: np.ndarray
    visible: np.ndarray
    keep: np.ndarray
    seams: list[int]
    seam_px: np.ndarray


def _windows(n_t: int, window: int, overlap: int) -> list[tuple[int, int]]:
    """[start, stop) frame ranges after the anchor frame 0, consecutive ones sharing ``overlap``."""
    span = window - 1
    if span <= overlap:
        raise ValueError(f"window ({window}) must exceed overlap + 1 ({overlap + 1})")
    out, start = [], 1
    while True:
        stop = min(start + span, n_t)
        out.append((start, stop))
        if stop == n_t:
            return out
        start = stop - overlap


def track_anchored(model, frames: Sequence[np.ndarray], queries: np.ndarray, window: int = WINDOW,
                   overlap: int = OVERLAP, tol_px: float = ROUND_TRIP_TOL_PX) -> Tracked:
    """Anchored windows with seam checks; every query must be on frame 0.

    Window k is frame 0 followed by frames ``[s_k, e_k)``, queried at the frame-0 positions, and
    the next window starts ``overlap`` frames before ``e_k``. Window k owns ``[s_k, s_{k+1})``
    (the overlap belongs to the later window). Two windows are independent matches against
    frame 0, so at each seam a track's disagreement is the largest distance between their
    estimates over overlap frames that both call visible. Above ``tol_px``, it is unknown which
    window is wrong, so both windows' owned frames are dropped (``keep`` False) for that track.
    A window is also dropped for a track when none of its seams could be checked (the track is
    not visible in both windows anywhere on its overlaps), since nothing confirms it.
    """
    queries = np.asarray(queries, np.float64).reshape(-1, 3)
    if np.any(queries[:, 0] != 0):
        raise ValueError("anchored windows need every query on frame 0")
    n, n_t = len(queries), len(frames)
    wins = _windows(n_t, window, overlap)
    est = []
    for start, stop in wins:
        tr, vi = _run(model, [frames[0]] + [frames[t] for t in range(start, stop)], queries)
        est.append((tr[:, 1:], vi[:, 1:]))
    tracks = np.empty((n, n_t, 2))
    visible = np.empty((n, n_t), bool)
    tracks[:, 0], visible[:, 0] = queries[:, 1:], True
    owned = [(s, wins[k + 1][0] if k + 1 < len(wins) else n_t) for k, (s, _) in enumerate(wins)]
    for (s, e), (lo, hi), (tr, vi) in zip(wins, owned, est):
        tracks[:, lo:hi], visible[:, lo:hi] = tr[:, lo - s:hi - s], vi[:, lo - s:hi - s]
    seam_px = np.full((n, len(wins) - 1), np.nan)
    bad = np.zeros((n, len(wins)), bool)
    for k in range(len(wins) - 1):
        (s0, e0), (s1, _) = wins[k], wins[k + 1]
        a_tr, a_vi = est[k][0][:, s1 - s0:e0 - s0], est[k][1][:, s1 - s0:e0 - s0]
        b_tr, b_vi = est[k + 1][0][:, :e0 - s1], est[k + 1][1][:, :e0 - s1]
        d = np.where(a_vi & b_vi, np.linalg.norm(a_tr - b_tr, axis=2), np.nan)
        checked = np.isfinite(d).any(axis=1)
        seam_px[checked, k] = np.nanmax(d[checked], axis=1)
        fail = checked & (seam_px[:, k] > tol_px)
        bad[fail, k] = bad[fail, k + 1] = True
    ok = np.isfinite(seam_px)
    confirmed = np.zeros((n, len(wins)), bool)
    confirmed[:, :-1] |= ok
    confirmed[:, 1:] |= ok
    bad |= ~confirmed
    keep = np.ones((n, n_t), bool)
    for k, (lo, hi) in enumerate(owned):
        keep[bad[:, k], lo:hi] = False
    return Tracked(tracks, visible, keep, [lo for lo, _ in owned[1:]], seam_px)


def track_points(model, frames: Sequence[np.ndarray], queries: np.ndarray,
                 window: int | None = WINDOW, overlap: int = OVERLAP):
    """Track ``queries`` (N,3) ``[t, x, y]`` through ``frames``.

    Returns ``tracks`` (N,T,2) in pixel centres and ``visible`` (N,T) bool. A clip of at most
    ``window`` frames (or ``window=None``) is one model call. Longer clips run
    ``track_anchored`` (every query on frame 0); use it directly for its seam checks.
    """
    queries = np.asarray(queries, np.float64).reshape(-1, 3)
    if window is None or len(frames) <= window:
        return _run(model, frames, queries)
    out = track_anchored(model, frames, queries, window=window, overlap=overlap)
    return out.tracks, out.visible


class _Reversed(Sequence):
    def __init__(self, frames):
        self.frames = frames

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, t):
        if not 0 <= t < len(self.frames):
            raise IndexError(t)
        return self.frames[len(self.frames) - 1 - t]


def round_trip_filter(fwd_tracks: np.ndarray, rev_tracks: np.ndarray, seeds: np.ndarray,
                      tol_px: float = ROUND_TRIP_TOL_PX) -> np.ndarray:
    """Keep (N,) bool: finite tracks whose reverse pass returns within ``tol_px`` of the seed.

    ``fwd_tracks`` and ``rev_tracks`` are (N,T,2) in forward time order; the reverse pass
    starts from ``fwd_tracks[:, -1]`` and ends at ``rev_tracks[:, 0]``.
    """
    fwd, rev = np.asarray(fwd_tracks, float), np.asarray(rev_tracks, float)
    finite = np.isfinite(fwd).all(axis=(1, 2)) & np.isfinite(rev).all(axis=(1, 2))
    err = np.linalg.norm(rev[:, 0] - np.asarray(seeds, float), axis=1)
    return finite & (err <= tol_px)


def seam_stats(tracks: np.ndarray, visible: np.ndarray, seams: Sequence[int],
               tol_px: float = ROUND_TRIP_TOL_PX) -> dict:
    """Frame-to-frame steps (px) where a track is visible on both frames, split by whether the
    step ``t-1 -> t`` crosses a call boundary (``t in seams``) or stays inside one call."""
    tracks, visible = np.asarray(tracks, float), np.asarray(visible, bool)
    step = np.linalg.norm(np.diff(tracks, axis=1), axis=2)            # (N, T-1): t-1 -> t
    both = visible[:, 1:] & visible[:, :-1] & np.isfinite(step)
    at_seam = np.zeros(step.shape[1], bool)
    at_seam[[t - 1 for t in seams if 0 < t < tracks.shape[1]]] = True

    def q(v):
        return ({"median_px": round(float(np.median(v)), 3), "p95_px": round(float(np.percentile(v, 95)), 3),
                 "max_px": round(float(v.max()), 3), "n": int(v.size)} if v.size else {"n": 0})

    per = []
    for t in seams:
        if not 0 < t < tracks.shape[1]:
            continue
        v = step[both[:, t - 1], t - 1]
        if v.size:
            per.append({"frame": int(t), "median_px": round(float(np.median(v)), 2),
                        "max_px": round(float(v.max()), 2), f"n_over_{tol_px:g}px": int((v > tol_px).sum()),
                        "n": int(v.size)})
    return {"within_call": q(step[both & ~at_seam[None]]), "at_seams": q(step[both & at_seam[None]]),
            "per_seam_frames": [int(t) for t in seams], "per_seam": per}


def tracks_sha256(ls: LandmarkSet) -> str:
    """sha256 over each landmark's id, first frame and (t, x, y, state) entries in frame order."""
    import hashlib
    import json

    doc = [[lm.id, lm.first_frame, [[t, *lm.track[t]] for t in sorted(lm.track)]] for lm in ls.landmarks]
    return hashlib.sha256(json.dumps(doc).encode()).hexdigest()


def exclude_spans(ls: LandmarkSet, spans: Sequence[dict]) -> LandmarkSet:
    """Copy of ``ls`` with the entries in ``spans`` removed, so they are unlabelled (not scored).

    Each span is ``{"frames": [first, last]`` (inclusive)``, "ids": [...] or None`` (every
    landmark)``, "reason": str}``. Used for stretches a review disowns; tracks are otherwise
    unchanged. The result records ``exclusions``: the spans with the entries each removed
    (``n_removed``, ``n_visible_removed``), the hash of the tracks they were applied to
    (``source_tracks_sha256``, the reviewed tracks) and of the result (``tracks_sha256``).
    Applying the same spans again returns ``ls`` unchanged; other spans are refused.
    """
    import dataclasses

    spans = [{"frames": [int(s["frames"][0]), int(s["frames"][1])],
              "ids": None if s.get("ids") is None else sorted(int(i) for i in s["ids"]),
              "reason": str(s["reason"])} for s in spans]
    if ls.exclusions is not None:
        if [{k: s[k] for k in ("frames", "ids", "reason")} for s in ls.exclusions["spans"]] == spans:
            return ls
        raise ValueError(f"{ls.clip_id}: exclusions already applied with different spans")
    tracks = {lm.id: dict(lm.track) for lm in ls.landmarks}
    recorded = []
    for s in spans:
        a, b = s["frames"]
        n = n_vis = 0
        for lm_id, track in tracks.items():
            if s["ids"] is not None and lm_id not in s["ids"]:
                continue
            for t in [t for t in track if a <= t <= b]:
                n_vis += track.pop(t)[2] == "visible"
                n += 1
        recorded.append({**s, "n_removed": n, "n_visible_removed": n_vis})
    out = dataclasses.replace(ls, landmarks=[
        Landmark(id=lm.id, first_frame=lm.first_frame, track=tracks[lm.id]) for lm in ls.landmarks])
    out.notes = ls.notes + "; EXCLUDED (unlabelled, not scored): " + "; ".join(
        f"frames {s['frames'][0]}-{s['frames'][1]} "
        f"{'all tracks' if s['ids'] is None else 'ids ' + ', '.join(f'#{i}' for i in s['ids'])} "
        f"({s['reason']}; {s['n_removed']} entries, {s['n_visible_removed']} visible)" for s in recorded)
    out.exclusions = {"source_tracks_sha256": tracks_sha256(ls), "tracks_sha256": tracks_sha256(out),
                      "spans": recorded}
    return out


def _load_davis_id(clip_id: str) -> Clip:
    from ..data.davis import load_davis
    from ..data.davis_targets import DAVIS_TARGETS

    name = clip_id.removeprefix("davis/")
    name, _, inst = name.partition("#")
    instance = int(inst) if inst else DAVIS_TARGETS[name][0][0]
    return load_davis(name, instance)


class _From(Sequence):
    """``frames[start:]`` without copying."""

    def __init__(self, frames, start: int):
        self.frames, self.start = frames, start

    def __len__(self):
        return len(self.frames) - self.start

    def __getitem__(self, t):
        if not 0 <= t < len(self):
            raise IndexError(t)
        return self.frames[self.start + t]


def _track_from_queries(model, frames, q: np.ndarray, window: int | None) -> np.ndarray:
    """(N,T,2) tracks. With ``window``, each query frame's points run ``track_anchored`` from it
    (one call if the rest of the clip fits) and seam-dropped entries are NaN."""
    if window is None:
        return track_points(model, frames, q, window=None)[0]
    tracks = np.full((len(q), len(frames), 2), np.nan)
    for f in np.unique(q[:, 0]).astype(int):
        sel = q[:, 0] == f
        qf = np.c_[np.zeros(sel.sum()), q[sel, 1:]]
        rest = _From(frames, f)
        if len(rest) <= window:
            tracks[sel, f:] = _run(model, rest, qf)[0]
        else:
            out = track_anchored(model, rest, qf, window=window)
            tracks[sel, f:] = np.where(out.keep[..., None], out.tracks, np.nan)
    return tracks


def validate_on_tapvid(model, clip_ids: Sequence[str], window: int | None = None) -> dict:
    """Median and p95 error (px) against TAP-Vid tracks, querying each at its first visible frame.

    Uses each clip's on-target TAP-Vid landmarks (``annotations/<clip>/tapvid.json``, loaded by
    ``load_davis``). Errors are over later frames where TAP-Vid marks the point visible; the
    query frame is excluded (zero by construction). ``window=None`` tracks each clip in one
    call; an integer runs what ``pseudo_label`` runs (``track_anchored`` with its seam drops;
    dropped observations are counted in ``n_dropped``, not scored).
    """
    errors, per_clip, n_points, n_dropped, longest = [], {}, 0, 0, 0
    for cid in clip_ids:
        clip = _load_davis_id(cid)
        ls = clip.landmarks.get("tapvid")
        if ls is None:
            raise FileNotFoundError(f"{cid}: no TAP-Vid landmarks; run build_landmarks.py tapvid --all")
        lms = [lm for lm in ls.landmarks if lm.track.get(lm.first_frame, (0, 0, ""))[2] == "visible"]
        longest = max(longest, clip.n_frames)
        if not lms:
            per_clip[clip.id] = {"n_points": 0, "n_obs": 0}
            continue
        q = np.array([[lm.first_frame, *lm.track[lm.first_frame][:2]] for lm in lms])
        tracks = _track_from_queries(model, clip.frames, q, window)
        obs = [(i, t, x, y) for i, lm in enumerate(lms) for t, (x, y, s) in lm.track.items()
               if s == "visible" and t != lm.first_frame]
        e = [float(np.hypot(*(tracks[i, t] - (x, y)))) for i, t, x, y in obs
             if np.isfinite(tracks[i, t]).all()]
        n_dropped += len(obs) - len(e)
        errors += e
        n_points += len(lms)
        per_clip[clip.id] = {"n_points": len(lms), "n_obs": len(e), "n_dropped": len(obs) - len(e),
                             "median_px": float(np.median(e)) if e else None}
    if not errors:
        raise ValueError("no visible TAP-Vid observations to score")
    return {"median_px": float(np.median(errors)), "p95_px": float(np.percentile(errors, 95)),
            "n_points": n_points, "n_obs": len(errors), "n_dropped": n_dropped, "per_clip": per_clip,
            "protocol": "TAP-Vid query-first: on-target TAP-Vid tracks queried at their first visible "
                        "frame, error on later visible frames, original pixels",
            "window": window, "overlap": OVERLAP if window else None,
            "longest_clip_frames": longest,
            "model": f"cotracker3_offline@{COTRACKER_COMMIT}", "device": str(_device(model))}


def seed_points(frame: np.ndarray, mask: np.ndarray, n: int, erode_px: int,
                min_distance: float | None = None) -> tuple[np.ndarray, float]:
    """Up to ``n`` ``goodFeaturesToTrack`` corners inside ``mask`` eroded by ``erode_px``.

    ``min_distance`` defaults to half the spacing of ``n`` points spread over the eroded mask.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    eroded = cv2.erode(np.asarray(mask, np.uint8), k, borderValue=0)
    if min_distance is None:
        min_distance = max(3.0, 0.5 * float(np.sqrt(eroded.sum() / max(n, 1))))
    gray = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2GRAY)
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=n, qualityLevel=0.01,
                                  minDistance=min_distance, mask=eroded)
    pts = np.zeros((0, 2)) if pts is None else pts.reshape(-1, 2).astype(np.float64)
    return pts, float(min_distance)


def pseudo_label(model, clip: Clip, mask_source: str, n: int = 30, error: dict | None = None,
                 erode_px: int = 5, window: int | None = WINDOW, overlap: int = OVERLAP) -> LandmarkSet:
    """Round-trip-validated CoTracker3 tracks from seeds in the eroded first-frame mask.

    ``error`` is the validation result (``median_px``/``p95_px``) stored as
    ``pseudo_label_error_px``; pseudo-labels are never reported without it. Landmark ids are
    seed indices, so dropped tracks leave gaps. States: ``out_of_frame`` outside the image,
    else ``visible``/``occluded`` from CoTracker3's visibility.
    """
    if not error or "median_px" not in error or "p95_px" not in error:
        raise ValueError("pseudo_label needs the validation error (median_px, p95_px)")
    frame0 = clip.frame(0)
    h, w = frame0.shape[:2]
    seeds, min_dist = seed_points(frame0, clip.masks[mask_source][0], n, erode_px)
    if len(seeds) == 0:
        raise ValueError(f"{clip.id}: no seeds in the eroded '{mask_source}' mask on frame 0")
    q = np.concatenate([np.zeros((len(seeds), 1)), seeds], axis=1)
    if window is not None and clip.n_frames > window:
        out = track_anchored(model, clip.frames, q, window=window, overlap=overlap)
        fwd, vis, keep_t, seams, seam_px = out.tracks, out.visible, out.keep, out.seams, out.seam_px
    else:
        fwd, vis = _run(model, clip.frames, q)
        keep_t, seams, seam_px = np.ones(vis.shape, bool), [], np.zeros((len(seeds), 0))
    q_rev = np.concatenate([np.zeros((len(seeds), 1)), fwd[:, -1]], axis=1)
    rev, _ = track_points(model, _Reversed(clip.frames), q_rev, window=window, overlap=overlap)
    rev = rev[:, ::-1]
    keep = round_trip_filter(fwd, rev, seeds, ROUND_TRIP_TOL_PX)
    rt = np.linalg.norm(rev[:, 0] - seeds, axis=1)

    landmarks, seam_drops = [], {}
    for i in np.flatnonzero(keep):
        track = {}
        for t in range(clip.n_frames):
            if not keep_t[i, t]:
                continue
            x, y = (float(v) for v in fwd[i, t])
            inside = -0.5 <= x < w - 0.5 and -0.5 <= y < h - 0.5
            track[t] = (x, y, "out_of_frame" if not inside else "visible" if vis[i, t] else "occluded")
        landmarks.append(Landmark(id=int(i), first_frame=0, track=track))
        if not keep_t[i].all():
            seam_drops[int(i)] = int((~keep_t[i]).sum())

    kept_vis = vis & keep_t & keep[:, None]
    stats = seam_stats(fwd[keep], kept_vis[keep], seams)
    checked = np.isfinite(seam_px[keep])
    stats["seam_checks"] = {"checked": int(checked.sum()), "unchecked": int((~checked).sum()),
                            "failed": int((seam_px[keep][checked] > ROUND_TRIP_TOL_PX).sum()),
                            "disagreement_px_median": round(float(np.median(seam_px[keep][checked])), 3)
                            if checked.any() else None}
    dropped = {int(i): round(float(rt[i]), 2) for i in np.flatnonzero(~keep)}
    notes = (f"{len(landmarks)} of {len(seeds)} seeds kept by the {ROUND_TRIP_TOL_PX:g} px round trip "
             f"(forward from frame 0, reverse from frame {clip.n_frames - 1}); kept round-trip error "
             f"median {np.median(rt[keep]) if keep.any() else float('nan'):.2f} px; dropped "
             f"id: error px {dropped}")
    if seams:
        sc = stats["seam_checks"]
        notes += (f"; anchored windows of {window} frames overlapping by {overlap}: {sc['checked']} seam "
                  f"checks on kept tracks, {sc['failed']} over {ROUND_TRIP_TOL_PX:g} px (both windows' "
                  f"frames dropped), {sc['unchecked']} unchecked (not visible in both windows; a window with "
                  f"no checked seam is dropped); frames "
                  f"dropped per id {seam_drops}; visible step within windows median "
                  f"{stats['within_call'].get('median_px')} / p95 {stats['within_call'].get('p95_px')} px, "
                  f"at seams median {stats['at_seams'].get('median_px')} / p95 "
                  f"{stats['at_seams'].get('p95_px')} / max {stats['at_seams'].get('max_px')} px")
    error = dict(error)
    error["seams"] = stats
    return LandmarkSet(
        clip_id=clip.id,
        clip_identity={"frames_sha256": frames_sha256(clip.frames), "frame_count": clip.n_frames,
                       "resolution": [w, h]},
        source="cotracker3_pseudo",
        strength="pseudo",
        annotator=f"cotracker3@{COTRACKER_COMMIT}",
        target={"mask_source": mask_source, "erode_px": erode_px, "n_seeds": n,
                "min_distance_px": round(min_dist, 3), "round_trip_tol_px": ROUND_TRIP_TOL_PX,
                "window": window, "overlap": overlap if seams else None,
                "windowing": "anchored (seed frame + window-1 frames), seam-checked" if seams
                             else "single call", "model_resolution": list(getattr(model, "interp_shape", [])), "device": str(_device(model))},
        frames=list(range(clip.n_frames)),
        landmarks=landmarks,
        notes=notes,
        pseudo_label_error_px=error,
    )
