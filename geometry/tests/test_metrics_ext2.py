"""Plan 2 Task A10: foldovers, coordinate jitter, J&F, occlusion error duration, memory,
and the offline and realtime runners' conditional use of each."""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from wrap3d.data.clip import Clip
from wrap3d.groundtruth.schema import Landmark, LandmarkSet
from wrap3d.methods.base import WrapOutput
from wrap3d.runner import RunConfig, run_offline

# --- foldovers ----------------------------------------------------------------------------

SQUARE = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
FACES = np.array([[0, 1, 2], [0, 2, 3]])


def test_foldover_flip():
    from wrap3d.metrics.foldovers import foldover_count

    assert foldover_count(SQUARE, SQUARE, FACES) == 0
    one = SQUARE.copy()
    one[3] = [3.0, -2.0]              # only face (0, 2, 3) turns over
    assert foldover_count(one, SQUARE, FACES) == 1
    other = SQUARE.copy()
    other[2] = [2.0, -3.0]            # only face (0, 1, 2) turns over
    assert foldover_count(other, SQUARE, FACES) == 1
    # A mirrored mesh flips every face, and a reference of either orientation works.
    assert foldover_count(SQUARE * [-1, 1], SQUARE, FACES) == 2
    assert foldover_count(SQUARE, SQUARE * [-1, 1], FACES) == 2


def test_foldover_ignores_degenerate_and_nonfinite_faces():
    from wrap3d.metrics.foldovers import foldover_count

    collapsed = SQUARE.copy()
    collapsed[2] = [2.0, 0.0]         # face (0,1,2) has zero area: no orientation
    assert foldover_count(collapsed, SQUARE, FACES) == 0
    nan = SQUARE.copy()
    nan[3] = np.nan
    assert foldover_count(nan, SQUARE, FACES) == 0
    assert foldover_count(SQUARE, SQUARE, np.zeros((0, 3), int)) == 0


# --- coordinate jitter --------------------------------------------------------------------

def test_jitter_zero_for_constant():
    from wrap3d.metrics.jitter import coordinate_jitter

    samples = {t: np.array([[0.2, 0.3], [0.7, 0.1]]) for t in range(5)}
    visible = {t: np.ones(2, bool) for t in range(5)}
    assert coordinate_jitter(samples, visible)["median"] == 0.0


def test_jitter_median_over_landmarks_and_visibility():
    from wrap3d.metrics.jitter import coordinate_jitter

    # Landmark 0 jumps 0.1 in x each frame; landmark 1 never moves; landmark 2 jumps wildly
    # but is hidden on every frame, so it is not scored.
    samples = {t: np.array([[0.1 * t, 0.0], [0.5, 0.5], [5.0 * t, 0.0]]) for t in range(4)}
    visible = {t: np.array([True, True, False]) for t in range(4)}
    r = coordinate_jitter(samples, visible)
    assert r["n_landmarks"] == 2
    assert r["median"] == pytest.approx(0.05)     # median of {0.1, 0.0}
    # A gap (frame 1 missing) breaks the chain: frame-to-frame means consecutive frames.
    gapped = {0: samples[0], 2: samples[2], 3: samples[3]}
    r = coordinate_jitter(gapped, visible)
    assert r["median"] == pytest.approx(0.05)
    assert coordinate_jitter({0: samples[0]}, visible)["median"] is None


# --- J&F ----------------------------------------------------------------------------------

def _layer1_funcs():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "realtime_tracking"))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from tracking.evaluate import boundary_f
        from tracking.methods import iou
    return iou, boundary_f


def _square(h, w, y0, x0, size):
    m = np.zeros((h, w), bool)
    m[y0:y0 + size, x0:x0 + size] = True
    return m


def test_jandf_matches_layer1():
    from wrap3d.metrics.jandf import jandf

    iou, boundary_f = _layer1_funcs()
    gt = [_square(40, 40, 8, 8, 20), _square(40, 40, 10, 10, 16), np.zeros((40, 40), bool)]
    pred = [_square(40, 40, 10, 12, 20), _square(40, 40, 10, 10, 16), _square(40, 40, 0, 0, 5)]
    r = jandf(pred, gt)
    J = np.mean([iou(p, g) for p, g in zip(pred, gt)])
    F = np.mean([boundary_f(p, g) for p, g in zip(pred, gt)])
    assert r["J"] == J and r["F"] == F
    assert r["JF"] == (J + F) / 2
    assert 0 < r["J"] < 1


def test_jandf_perfect_and_validation():
    from wrap3d.metrics.jandf import jandf

    m = [_square(30, 30, 5, 5, 10)] * 2
    assert jandf(m, m) == {"J": 1.0, "F": 1.0, "JF": 1.0, "n_frames": 2}
    with pytest.raises(ValueError):
        jandf(m, m[:1])
    assert jandf([], [])["JF"] is None


# --- occlusion error duration -------------------------------------------------------------

def test_occlusion_duration():
    from wrap3d.metrics.occlusion import occlusion_error_duration

    sil = np.zeros((10, 10), bool)
    sil[2:8, 2:8] = True                       # 36 px object silhouette
    occ = np.zeros((10, 10), bool)
    occ[2:8, 2:6] = True                       # card hides 24 of them
    occluded = sil & occ

    def valid(n_wrong):                        # n_wrong pixels of the occluded part still valid
        v = sil & ~occ
        idx = np.argwhere(occluded)[:n_wrong]
        v[idx[:, 0], idx[:, 1]] = True
        return v

    # 5% of 24 = 1.2: 1 wrong pixel is tolerated, 2 are an error.
    seq = [valid(0), valid(2), valid(5), valid(24), valid(1), valid(3), valid(0)]
    r = occlusion_error_duration(seq, [occ] * 7, [sil] * 7)
    assert r["max_run"] == 3 and r["total_frames"] == 4 and r["n_occluded_frames"] == 7
    # A frame with no occluded part ends a run: the card is gone.
    r = occlusion_error_duration(seq[1:4], [occ, np.zeros_like(occ), occ], [sil] * 3)
    assert r["max_run"] == 1 and r["total_frames"] == 2 and r["n_occluded_frames"] == 2
    r = occlusion_error_duration(seq[2:4], [occ] * 2, [sil] * 2, frac=0.5)
    assert r["total_frames"] == 1       # 5 of 24 is below 50%, 24 is not


# --- memory -------------------------------------------------------------------------------

def test_memory_monitor_reports():
    from wrap3d.metrics.memory import MemoryMonitor

    with MemoryMonitor(interval_s=0.01) as mon:
        block = np.ones(20_000_000)            # 160 MB
        block.sum()
        time.sleep(0.05)
        del block
    r = mon.result()
    assert r["peak_rss_mb"] > 100
    assert r["peak_mps_driver_mb"] is None or r["peak_mps_driver_mb"] >= 0
    assert r["mps_available"] == (r["peak_mps_driver_mb"] is not None)
    assert not any(t.name == "memory-monitor" for t in threading.enumerate())


def test_memory_monitor_stops_on_error_and_stop_is_idempotent():
    from wrap3d.metrics.memory import MemoryMonitor

    mon = MemoryMonitor(interval_s=0.01)
    with pytest.raises(RuntimeError):
        with mon:
            raise RuntimeError("boom")
    assert not any(t.name == "memory-monitor" for t in threading.enumerate())
    assert mon.result()["peak_rss_mb"] > 0
    mon.stop()


def test_memory_monitor_mps_absent_is_explicit(monkeypatch):
    import wrap3d.metrics.memory as memory

    monkeypatch.setattr(memory, "_mps_driver_mb", lambda: None)
    with memory.MemoryMonitor(interval_s=0.01) as mon:
        pass
    assert mon.result()["peak_mps_driver_mb"] is None
    assert mon.result()["mps_available"] is False
    readings = iter([10.0, 40.0, 25.0])
    monkeypatch.setattr(memory, "_mps_driver_mb", lambda: next(readings, 25.0))
    with memory.MemoryMonitor(interval_s=1000) as mon:
        pass
    assert mon.result()["peak_mps_driver_mb"] == 40.0


# --- runner integration (K35) -------------------------------------------------------------

N, H, W = 12, 40, 40


def _clip(masks, landmarks=None, **extra):
    clip = Clip(id="synthetic/a10", frames=[np.full((H, W, 3), 90, np.uint8)] * N,
                timestamps=np.arange(N) / 30.0, K=None, masks={"gt": masks, **extra},
                meta={"scene_type": "indoor"})
    if landmarks is not None:
        clip.landmarks["synthetic"] = LandmarkSet(
            clip_id=clip.id, clip_identity={}, source="synthetic", strength="exact",
            annotator="test", target={}, frames=list(range(N)), landmarks=landmarks)
    return clip


def _cfg(**kw):
    base = dict(experiment="a10", mask_source="gt", landmark_source=None, write_videos=False)
    base.update(kw)
    return RunConfig(**base)


def _load(run_dir):
    metrics = json.loads((run_dir / "metrics.json").read_text())
    lines = (run_dir / "per_frame.jsonl").read_text().splitlines()
    return metrics, [json.loads(line) for line in lines], lines


class _Method:
    """Valid = the input mask; optional per-frame uv, aux mesh and error injection."""

    name = "a10_method"
    needs_K = False

    def __init__(self, uv=None, mesh=None, fail_at=None, shown=None, lost_at=(), valid_fn=None):
        self.uv, self.mesh, self.fail_at = uv or {}, mesh or {}, fail_at
        self.shown, self.lost_at, self.valid_fn = shown or {}, set(lost_at), valid_fn

    def initialize(self, init):
        self.init = init

    def update(self, frame, mask, timestamp):
        t = self.init.frame_index(timestamp)
        if t == self.fail_at:
            raise RuntimeError("method failed")
        valid = np.asarray(mask, bool)
        if self.valid_fn is not None:
            valid = valid & self.valid_fn(t)
        uv = np.full(valid.shape + (2,), self.uv.get(t, 0.0), np.float32)
        out = WrapOutput(uv=np.where(valid[..., None], uv, np.float32(np.nan)), valid=valid,
                         lost=t in self.lost_at)
        if t in self.shown:
            out.aux["shown_mask"] = self.shown[t]
        if t in self.mesh:
            out.aux["mesh_verts_2d"] = self.mesh[t]
            out.aux["mesh_faces"] = FACES
        return out


def _lm():
    return [Landmark(0, 0, {t: (20.0, 20.0, "visible") for t in range(N)})]


def test_runner_foldovers_from_aux_mesh(tmp_path):
    flipped = SQUARE.copy()
    flipped[3] = [3.0, -2.0]
    mesh = {t: (flipped if t >= 5 else SQUARE) for t in range(N)}
    clip = _clip([_square(H, W, 5, 5, 20)] * N)
    run_dir = run_offline(clip, _Method(mesh=mesh), _cfg(), out_root=tmp_path)
    metrics, rows, lines = _load(run_dir)
    fo = metrics["foldovers"]
    assert fo["max_per_frame"] == 1 and fo["n_frames"] == N and fo["n_faces"] == 2
    assert fo["frac_frames_with_foldover"] == pytest.approx((N - 5) / N)
    assert all("mesh_verts_2d" not in line for line in lines)


def test_runner_jitter_from_landmark_samples(tmp_path):
    clip = _clip([np.ones((H, W), bool)] * N, landmarks=_lm())
    steady = run_offline(clip, _Method(), _cfg(landmark_source="synthetic"), out_root=tmp_path)
    assert _load(steady)[0]["jitter"]["median"] == 0.0
    shaky = run_offline(clip, _Method(uv={t: 0.1 * (t % 2) for t in range(N)}),
                        _cfg(landmark_source="synthetic"), out_root=tmp_path)
    j = _load(shaky)[0]["jitter"]
    assert j["median"] == pytest.approx(0.1 * np.sqrt(2), rel=1e-4) and j["n_landmarks"] == 1


def test_runner_jandf_against_gt_mask(tmp_path):
    iou, boundary_f = _layer1_funcs()
    gt = [_square(H, W, 8, 8, 20)] * N
    shown = [_square(H, W, 8 + t % 3, 8, 20) for t in range(N)]
    clip = _clip(gt, shown=shown)
    run_dir = run_offline(clip, _Method(), _cfg(mask_source="shown"), out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    J = np.mean([iou(s, g) for s, g in zip(shown, gt)])
    F = np.mean([boundary_f(s, g) for s, g in zip(shown, gt)])
    assert metrics["jandf"]["J"] == pytest.approx(J) and metrics["jandf"]["F"] == pytest.approx(F)
    assert metrics["jandf"]["JF"] == pytest.approx((J + F) / 2)


def test_runner_jandf_scores_input_mask_not_textured_region(tmp_path):
    gt = [_square(H, W, 8, 8, 20)] * N
    clip = _clip(gt, shown=gt)
    half = np.zeros((H, W), bool)
    half[:, :18] = True                          # the method textures only part of the mask
    run_dir = run_offline(clip, _Method(valid_fn=lambda t: half), _cfg(mask_source="shown"),
                          out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    assert metrics["jandf"]["J"] == 1.0 and metrics["jandf"]["JF"] == 1.0
    assert metrics["jandf_valid_region"]["J"] < 0.9      # secondary key keeps the textured region


def test_runner_jandf_aux_shown_mask_overrides(tmp_path):
    iou, boundary_f = _layer1_funcs()
    gt = [_square(H, W, 8, 8, 20)] * N
    own = [_square(H, W, 10, 8, 20)] * N
    clip = _clip(gt, shown=gt)
    run_dir = run_offline(clip, _Method(shown=dict(enumerate(own))), _cfg(mask_source="shown"),
                          out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    assert metrics["jandf"]["J"] == pytest.approx(iou(own[0], gt[0]))
    assert metrics["jandf"]["F"] == pytest.approx(boundary_f(own[0], gt[0]))


def test_runner_jandf_lost_frame_scores_shown_mask(tmp_path):
    gt = [_square(H, W, 8, 8, 20)] * N
    clip = _clip(gt, shown=gt)
    run_dir = run_offline(clip, _Method(lost_at={4, 5}), _cfg(mask_source="shown"),
                          out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    assert metrics["jandf"]["JF"] == 1.0 and metrics["jandf"]["n_frames"] == N
    assert metrics["jandf_valid_region"]["J"] < 1.0      # lost frames have an empty region


def test_runner_scores_jandf_after_memory_monitor_stops(tmp_path, monkeypatch):
    import importlib

    jandf_mod = importlib.import_module("wrap3d.metrics.jandf")
    from wrap3d.metrics.memory import MemoryMonitor

    events = []
    real_stop, real_layer1 = MemoryMonitor.stop, jandf_mod._layer1

    def stop(self):
        events.append("stop")
        real_stop(self)

    def layer1():
        events.append("layer1")
        return real_layer1()

    monkeypatch.setattr(MemoryMonitor, "stop", stop)
    monkeypatch.setattr(jandf_mod, "_layer1", layer1)
    gt = [_square(H, W, 8, 8, 20)] * N
    run_offline(_clip(gt, shown=gt), _Method(), _cfg(mask_source="shown"), out_root=tmp_path)
    assert "layer1" in events and events.index("stop") < events.index("layer1")


def test_runner_occlusion_gap_does_not_join_runs(tmp_path):
    sil = _square(H, W, 8, 8, 20)
    occ = _square(H, W, 8, 8, 10)
    gt = sil & ~occ
    shown = [sil if t in (2, 3, 5, 6) else gt for t in range(N)]
    occluder = [None if t == 4 else occ for t in range(N)]
    clip = _clip([gt] * N, shown=shown, silhouette_gt=[sil] * N, occluder_gt=occluder)
    run_dir = run_offline(clip, _Method(), _cfg(mask_source="shown"), out_root=tmp_path)
    oc = _load(run_dir)[0]["occlusion_error"]
    assert oc["max_run"] == 2 and oc["total_frames"] == 4


def test_runner_jitter_unit_is_labelled(tmp_path):
    clip = _clip([np.ones((H, W), bool)] * N, landmarks=_lm())
    run_dir = run_offline(clip, _Method(), _cfg(landmark_source="synthetic"), out_root=tmp_path)
    assert _load(run_dir)[0]["jitter"]["unit"] == "tiles"


def test_runner_occlusion_duration_uses_scoring_masks_only(tmp_path):
    sil = _square(H, W, 8, 8, 20)
    occ = _square(H, W, 8, 8, 10)               # card over the top-left quarter
    gt = sil & ~occ
    # The method shows the occluded quarter on frames 3..6, hides it elsewhere.
    shown = [(sil if 3 <= t <= 6 else gt) for t in range(N)]
    clip = _clip([gt] * N, shown=shown, silhouette_gt=[sil] * N, occluder_gt=[occ] * N)
    run_dir = run_offline(clip, _Method(), _cfg(mask_source="shown"), out_root=tmp_path)
    oc = _load(run_dir)[0]["occlusion_error"]
    assert oc["max_run"] == 4 and oc["total_frames"] == 4 and oc["n_occluded_frames"] == N
    with pytest.raises(ValueError, match="reserved for scoring"):
        run_offline(clip, _Method(), _cfg(mask_source="occluder_gt"), out_root=tmp_path)


def test_runner_new_metrics_null_without_inputs_and_memory_always(tmp_path):
    clip = Clip(id="synthetic/a10_bare", frames=[np.full((H, W, 3), 90, np.uint8)] * N,
                timestamps=np.arange(N) / 30.0, K=None,
                masks={"tracked": [np.ones((H, W), bool)] * N}, meta={"scene_type": "indoor"})
    run_dir = run_offline(clip, _Method(), _cfg(mask_source="tracked"), out_root=tmp_path)
    metrics, _, _ = _load(run_dir)
    for key in ("foldovers", "jitter", "jandf", "occlusion_error"):
        assert key in metrics and metrics[key] is None
    mem = metrics["memory"]
    assert mem["peak_rss_mb"] > 0 and "peak_mps_driver_mb" in mem and "mps_available" in mem


def test_runner_stops_memory_monitor_when_method_fails(tmp_path):
    clip = _clip([np.ones((H, W), bool)] * N)
    with pytest.raises(RuntimeError, match="method failed"):
        run_offline(clip, _Method(fail_at=3), _cfg(), out_root=tmp_path)
    assert not any(t.name == "memory-monitor" for t in threading.enumerate())


def test_realtime_records_memory(tmp_path):
    from wrap3d.runner.realtime import run_realtime

    clip = _clip([np.ones((H, W), bool)] * N)
    path = run_realtime(clip, _Method(), _cfg(), repeats=2, fps=1000.0, out_root=tmp_path)
    doc = json.loads((path / "realtime.json").read_text())
    assert doc["memory"]["peak_rss_mb"] > 0 and "peak_mps_driver_mb" in doc["memory"]
    assert all(r["memory"]["peak_rss_mb"] > 0 for r in doc["per_repeat"])
    assert doc["memory"]["peak_rss_mb"] == max(r["memory"]["peak_rss_mb"] for r in doc["per_repeat"])
    assert not any(t.name == "memory-monitor" for t in threading.enumerate())
