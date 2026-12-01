"""Matplotlib click tool for human landmark labels.

Keys: ``v`` arms a visible label (the next click places it), ``o`` marks the current
landmark occluded and ``x`` out of frame on the current frame (at its last known position),
``n``/``p`` next/previous landmark (``n`` past the last starts a new one), ``right``/``left``
move ±5 frames, ``s`` saves. ``on_key`` and ``on_click`` only change state, so they are
testable without a display; ``show`` binds them to a figure and disconnects matplotlib's
default key handler (its keymap uses s, o, p, v and the arrows). Saves use ``source="human"``,
``strength="human"``. A ``prefill`` set (e.g. CoTracker3 pseudo-labels) is display guidance only:
a save holds just the (landmark, frame) entries set in this session.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from ..data.clip import Clip, frames_sha256
from .schema import ANNOTATIONS_DIR, Landmark, LandmarkSet, save_landmarks

STEP = 5


class ClickTool:
    def __init__(self, clip: Clip, annotator: str, prefill: LandmarkSet | None = None,
                 root: Path = ANNOTATIONS_DIR):
        if prefill is not None and prefill.clip_id != clip.id:
            raise ValueError(f"prefill is for {prefill.clip_id}, not {clip.id}")
        self.clip, self.annotator, self.root = clip, annotator, Path(root)
        self.tracks: list[dict[int, tuple[float, float, str]]] = []   # this session's entries
        self.guide: list[dict[int, tuple[float, float, str]]] = []    # prefill, shown only
        self.ids: list[int] = []
        if prefill is not None:
            for lm in prefill.landmarks:
                self.ids.append(lm.id)
                self.tracks.append({})
                self.guide.append(dict(lm.track))
        self.target = ({} if prefill is None else
                       {"prefill_source": prefill.source, "prefill_annotator": prefill.annotator})
        self.t, self.k, self.armed = 0, 0, False
        self.fig = self.ax = None
        if not self.tracks:
            self._new_landmark()

    def _new_landmark(self) -> None:
        self.ids.append(max(self.ids, default=-1) + 1)
        self.tracks.append({})
        self.guide.append({})
        self.k = len(self.tracks) - 1

    def _last_xy(self) -> tuple[float, float]:
        track = self.tracks[self.k]
        earlier = [t for t in track if t <= self.t]
        if earlier:
            return track[max(earlier)][:2]
        later = [t for t in track if t > self.t]
        if later:
            return track[min(later)][:2]
        guide = self.guide[self.k].get(self.t)
        return guide[:2] if guide is not None else (float("nan"), float("nan"))

    def on_key(self, key: str):
        """Apply one key press; returns the saved path for ``s``, else None."""
        if key == "v":
            self.armed = True
        elif key in ("o", "x"):
            self.tracks[self.k][self.t] = (*self._last_xy(), "occluded" if key == "o" else "out_of_frame")
            self.armed = False
        elif key == "n":
            if self.k == len(self.tracks) - 1:
                self._new_landmark()
            else:
                self.k += 1
        elif key == "p":
            self.k = max(0, self.k - 1)
        elif key in ("right", "→"):
            self.t = min(self.clip.n_frames - 1, self.t + STEP)
        elif key in ("left", "←"):
            self.t = max(0, self.t - STEP)
        elif key == "s":
            return self.save()
        self._redraw()
        return None

    def on_click(self, x: float, y: float) -> None:
        if not self.armed:
            return
        self.tracks[self.k][self.t] = (float(x), float(y), "visible")
        self.armed = False
        self._redraw()

    def landmark_set(self) -> LandmarkSet:
        h, w = np.asarray(self.clip.frame(0)).shape[:2]
        lms = [Landmark(id=i, first_frame=min(tr), track=dict(sorted(tr.items())))
               for i, tr in zip(self.ids, self.tracks) if tr]
        return LandmarkSet(
            clip_id=self.clip.id,
            clip_identity={"frames_sha256": frames_sha256(self.clip.frames),
                           "frame_count": self.clip.n_frames, "resolution": [w, h]},
            source="human", strength="human", annotator=self.annotator, target=self.target,
            frames=list(range(self.clip.n_frames)), landmarks=lms,
        )

    def save(self) -> Path:
        return save_landmarks(self.landmark_set(), root=self.root)

    # display (not needed by the handlers)
    def show(self) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"'\w+' deprecated - use",
                                    category=DeprecationWarning)
            import matplotlib.pyplot as plt
        self.make_figure(plt)
        plt.show()

    def make_figure(self, plt):
        """Figure wired to the handlers, with matplotlib's default key handler removed."""
        self.fig, self.ax = plt.subplots(figsize=(10, 7))
        manager = self.fig.canvas.manager
        if manager is not None and getattr(manager, "key_press_handler_id", None) is not None:
            self.fig.canvas.mpl_disconnect(manager.key_press_handler_id)
            manager.key_press_handler_id = None
        self.fig.canvas.mpl_connect("key_press_event", lambda e: self.on_key(e.key))
        self.fig.canvas.mpl_connect(
            "button_press_event",
            lambda e: self.on_click(e.xdata, e.ydata) if e.inaxes is self.ax else None)
        self._redraw()
        return self.fig

    def _redraw(self) -> None:
        if self.ax is None:
            return
        ax = self.ax
        ax.clear()
        ax.imshow(self.clip.frame(self.t))
        for k, g in enumerate(self.guide):
            if self.t in g and self.t not in self.tracks[k] and np.isfinite(g[self.t][:2]).all():
                ax.plot(*g[self.t][:2], "+", ms=6, color="orange")   # prefill guidance
        for k, tr in enumerate(self.tracks):
            if self.t in tr and np.isfinite(tr[self.t][:2]).all():
                x, y, state = tr[self.t]
                ax.plot(x, y, "o" if state == "visible" else "x", ms=8 if k == self.k else 4,
                        color="lime" if k == self.k else "cyan")
        state = self.tracks[self.k].get(self.t, (None, None, "-"))[2]
        ax.set_title(f"{self.clip.id}  t={self.t}/{self.clip.n_frames - 1}  landmark #{self.ids[self.k]}"
                     f" ({state}){'  [click to place]' if self.armed else ''}")
        self.fig.canvas.draw_idle()
