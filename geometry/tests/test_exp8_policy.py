"""Experiment 8 mask policies (spec 8.8, task F2), with fake EdgeTAM / SAM 3 models."""
import dataclasses
import json
import time

import numpy as np
import pytest

from wrap3d.async_worker import DeferredWorker, Job, WorkerAdapter
from wrap3d.data.clip import Clip
from wrap3d.data.synthetic import load_synthetic
from wrap3d.methods.base import WrapOutput, validate_output
from wrap3d.methods.maskless import PnPMasklessMethod
from wrap3d.methods.pnp import PnPMethod
from wrap3d.runner import RunConfig, run_offline
from wrap3d.runner.mask_policy import (POLICY_MASK_SOURCE, SegEveryFrame, SilhouetteOnly,
                                       SilhouettePlusN, SilhouettePlusTriggered,
                                       cache_sam3_rule)
from wrap3d.runner.realtime import run_realtime
from wrap3d.segmentation import LiveEdgeTam, LiveSam3
from wrap3d.synthetic.config import tiny_config
from wrap3d.synthetic.generate import generate_scene

H, W = 24, 32


# --- fakes ----------------------------------------------------------------------------

class FakeTracker:
    """EdgeTamTracker stand-in: ``start``/``step`` return ``masks(idx, prompt)``."""

    def __init__(self, masks, seconds=0.002, sleep=0.0):
        self.masks, self.seconds, self.sleep = masks, seconds, sleep
        self.calls = []          # (kind, frame_idx, prompt or None)

    def start(self, frame_idx, frame, mask):
        self.calls.append(("start", frame_idx, np.asarray(mask, bool).copy()))
        if self.sleep:
            time.sleep(self.sleep)
        return self.masks(frame_idx, mask), self.seconds

    def step(self, frame_idx, frame):
        self.calls.append(("step", frame_idx, None))
        return self.masks(frame_idx, None), self.seconds


class FakeDetector:
    """Sam3Detector stand-in: two instances, the decoy with the higher score."""

    def __init__(self, target, decoy, seconds=0.01):
        self.target, self.decoy, self.seconds = target, decoy, seconds
        self.references = []

    def detect(self, frame, prompt):
        target = self.target(frame) if callable(self.target) else self.target
        return np.stack([self.decoy, target]), np.array([0.95, 0.9]), self.seconds

    @staticmethod
    def _iou(a, b):
        union = np.logical_or(a, b).sum()
        return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)

    def pick(self, masks, scores, reference=None):    # layer 1's Sam3Detector.pick
        self.references.append(None if reference is None else reference.copy())
        if reference is None:
            i = int(np.argmax(scores))
        else:
            i = int(np.argmax([self._iou(m, reference) for m in masks]))
        return masks[i], float(scores[i])


def _box(y0, y1, x0, x1, shape=(H, W)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


TARGET = _box(6, 18, 8, 20)
DECOY = _box(0, 4, 26, 32)


def _toy_clip(n=25):
    frames = [np.full((H, W, 3), 10 * (t % 20), np.uint8) for t in range(n)]
    return Clip(id="synthetic/toy", frames=frames, timestamps=np.arange(n) / 30.0, K=None,
                masks={"gt": [TARGET.copy() for _ in range(n)]}, meta={"scene_type": "indoor"})


class FakeMaskless:
    """The slice of ``PnPMasklessMethod`` the policies use, recording calls."""

    name = "fake_maskless"
    supports_maskless = True
    needs_K = False

    def __init__(self, iou=0.9):
        self.tau_edge = 5.0
        self.needs_reinit = False
        self.generation = 0
        self.iou = iou
        self.late = []            # (k, mask)
        self.reinits = []         # (timestamp, mask)

    def integrate_late_mask(self, k, mask_k):
        self.late.append((k, np.asarray(mask_k, bool)))
        if self.iou < 0.5:
            self.needs_reinit = True
        return {"k": k, "iou": self.iou, "n_tracks_dropped": 0, "n_occluded_points": 0,
                "needs_reinit": self.needs_reinit, "skipped": False, "stale": False,
                "reason": None}

    def reinitialize(self, frame, mask, timestamp):
        self.reinits.append((timestamp, np.asarray(mask, bool)))
        self.generation += 1
        self.needs_reinit = False
        return {"generation": self.generation, "timestamp": timestamp}


def _out(t, n_inliers=100, edge=1.0, lost=False, reproj=1.0, iou=float("nan")):
    sil = _box(6, 18, 8 + t % 3, 20 + t % 3)
    out = WrapOutput.invalid(H, W, lost=lost)
    out.silhouette = None if lost else sil
    out.diagnostics = {"n_inliers": 0 if lost else n_inliers,
                       "reproj_median_px": float("nan") if lost else reproj,
                       "edge_chamfer_px": float("nan") if lost else edge,
                       "silhouette_iou_last": iou}
    return out


def _models(masks=None, **tracker_kw):
    tracker = FakeTracker(masks or (lambda idx, prompt: _box(6, 18, 8, 20)), **tracker_kw)
    return (LiveEdgeTam(tracker=tracker, device="fake"),
            LiveSam3(prompt="a toy", detector=FakeDetector(TARGET, DECOY), device="fake"))


def _drive(policy, method, clip, frames, outs, worker=None):
    """The runner's per-frame protocol: prefetch, mask_for, (update), on_result."""
    worker = worker or WorkerAdapter(DeferredWorker())
    mask0 = policy.start(clip)
    policy.attach(method, worker)
    records = {}
    for t in frames:
        worker.prefetch(t, frame_waiting=True)
        given = policy.mask_for(t, clip.frame(t), method)
        out = outs(t, given)
        records[t] = policy.on_result(t, clip.frame(t), out)
        records[t]["given"] = given
        records[t]["events"] = list(out.events)
    return mask0, records, worker


# --- brief tests ----------------------------------------------------------------------

def test_plus_n_submits_every_n():
    clip = _toy_clip()
    seg, sam3 = _models()
    method = FakeMaskless()
    policy = SilhouettePlusN(5, seg, sam3)
    mask0, rec, _ = _drive(policy, method, clip, range(21), lambda t, m: _out(t))

    assert np.array_equal(mask0, TARGET)                    # frame 0: SAM 3, picked by gt IoU
    assert np.array_equal(rec[0]["given"], mask0)
    assert all(rec[t]["given"] is None for t in range(1, 21))
    starts = [(idx, prompt) for kind, idx, prompt in seg.tracker.calls if kind == "start"]
    assert [idx for idx, _ in starts] == [5, 10, 15, 20]
    for idx, prompt in starts:                              # prompted by that frame's silhouette
        assert np.array_equal(prompt, _out(idx).silhouette)
    assert [t for t in rec if rec[t]["job_submitted"] is not None] == [5, 10, 15, 20]
    # DeferredWorker default delay 5: each mask is integrated before the update at k + 5
    assert [k for k, _ in method.late] == [5, 10, 15]
    for k in (5, 10, 15):
        assert f"async_integrated:segmentation@{k}" in rec[k + 5]["events"]
        assert [s["k"] for s in rec[k + 5]["late_masks"]] == [k]
    summary = policy.summary()
    assert summary["calls"] == {"sam3": {"sync": 1, "job": 0}, "edgetam": {"sync": 0, "job": 4}}
    assert summary["late_masks"]["integrated"] == 3
    assert policy.name == "silhouette_plus_5"


def test_plus_n_logs_skip_while_a_job_is_pending():
    clip = _toy_clip()
    seg, sam3 = _models()
    policy = SilhouettePlusN(5, seg, sam3)
    worker = WorkerAdapter(DeferredWorker({"segmentation": 7000 / 30}))    # 7-frame delay
    _, rec, _ = _drive(policy, FakeMaskless(), clip, range(16), lambda t, m: _out(t), worker)
    assert rec[5]["job_submitted"] == 5
    assert rec[10]["job_submitted"] is None and rec[10]["job_skipped"] == "pending"
    assert "seg_job_skipped_pending@10" in rec[10]["events"]
    assert rec[15]["job_submitted"] == 15
    assert policy.summary()["jobs"]["skipped_pending"] == 1


def test_triggered_on_low_inliers():
    clip = _toy_clip(40)
    seg, sam3 = _models()
    policy = SilhouettePlusTriggered(seg, sam3)
    low = set(range(8, 30))
    _, rec, _ = _drive(policy, FakeMaskless(), clip, range(30),
                       lambda t, m: _out(t, n_inliers=10 if t in low else 100))
    launched = [t for t in rec if rec[t]["job_submitted"] is not None]
    # first launch at 8; launches >= 5 frames apart; never while one is pending (delay 5)
    assert launched == [8, 13, 18, 23, 28]
    assert rec[8]["trigger_reasons"] == ["n_inliers"]
    assert all(rec[t]["trigger_reasons"] == [] for t in range(1, 8))


@pytest.mark.parametrize("reason,kw", [("edge_chamfer", {"edge": 9.0}),
                                       ("reproj_rising", "rise")])
def test_triggered_other_rules(reason, kw):
    clip = _toy_clip(20)
    seg, sam3 = _models()
    policy = SilhouettePlusTriggered(seg, sam3)

    def outs(t, m):
        if kw == "rise":
            return _out(t, reproj=5.0 if t == 12 else 1.0)
        return _out(t, **(kw if t == 12 else {}))

    _, rec, _ = _drive(policy, FakeMaskless(), clip, range(14), outs)
    assert [t for t in rec if rec[t]["job_submitted"] is not None] == [12]
    assert rec[12]["trigger_reasons"] == [reason]


def test_triggered_on_low_iou_at_last_segmentation():
    clip = _toy_clip(30)
    seg, sam3 = _models()
    method = FakeMaskless(iou=0.7)               # < 0.8 triggers; >= 0.5 does not re-init
    policy = SilhouettePlusTriggered(seg, sam3)
    _, rec, _ = _drive(policy, method, clip, range(25),
                       lambda t, m: _out(t, n_inliers=10 if t == 3 else 100))
    assert rec[3]["job_submitted"] == 3
    assert [s["k"] for s in rec[8]["late_masks"]] == [3]     # integrated before update(8)
    assert [k for k, _ in method.late] == [3, 8, 13, 18]
    assert rec[8]["trigger_reasons"] == ["seg_iou"]
    assert [t for t in rec if rec[t]["job_submitted"] is not None] == [3, 8, 13, 18, 23]
    assert method.reinits == []


def test_reinit_path_without_sam3_logged():
    clip = _toy_clip()
    new = _box(2, 10, 2, 12)
    seg, sam3 = _models(masks=lambda idx, prompt: new if idx == 7 else _box(6, 18, 8, 20))
    method = FakeMaskless()
    policy = SilhouettePlusTriggered(seg, None, frame0_sam3=sam3)

    def outs(t, given):
        if t == 6:
            method.needs_reinit = True          # e.g. a late mask with IoU < 0.5
        return _out(t)

    mask0, rec, _ = _drive(policy, method, clip, range(9), outs)
    assert len(method.reinits) == 1
    ts, mask = method.reinits[0]
    assert ts == float(clip.timestamps[7])               # the real clip timestamp
    assert np.array_equal(mask, new) and np.array_equal(rec[7]["given"], new)
    # EdgeTAM, prompted with the last good mask (frame 0's) on the current frame
    kind, idx, prompt = seg.tracker.calls[-1]
    assert (kind, idx) == ("start", 7) and np.array_equal(prompt, mask0)
    assert rec[7]["reinit"]["source"] == "edgetam_last_good"
    assert rec[7]["reinit"]["reason"] == "needs_reinit"
    assert "reinit_source:edgetam_last_good" in rec[7]["events"]
    assert rec[7]["sync_calls"] == [{"model": "edgetam", "purpose": "reinit", "frame": 7,
                                     "ms": 2.0}]
    assert policy.summary()["reinits"] == {"edgetam_last_good": 1}
    assert policy.run_params()["reinit_model"] == "edgetam_last_good (sam3 is None, spec 10)"


def test_triggered_reinit_uses_sam3_with_last_good_reference():
    clip = _toy_clip()
    seg, sam3 = _models()
    method = FakeMaskless()
    policy = SilhouettePlusTriggered(seg, sam3)
    _, rec, _ = _drive(policy, method, clip, range(8), lambda t, m: _out(t, lost=t == 4))
    # lost at 4: re-initialized immediately, at 5, with SAM 3 picked by overlap with the
    # last good mask (frame 0's SAM 3 mask here)
    assert rec[5]["reinit"]["source"] == "sam3" and rec[5]["reinit"]["reason"] == "lost"
    assert np.array_equal(sam3.detector.references[-1], TARGET)
    assert len(method.reinits) == 1 and method.reinits[0][0] == float(clip.timestamps[5])
    assert rec[5]["sync_calls"][0]["model"] == "sam3"


def test_plus_n_recovers_from_loss_at_next_scheduled_call():
    clip = _toy_clip()
    seg, sam3 = _models()
    method = FakeMaskless()
    policy = SilhouettePlusN(5, seg, sam3)
    _, rec, _ = _drive(policy, method, clip, range(13), lambda t, m: _out(t, lost=t in (7, 8, 9)))
    assert [r["reinit"] for t, r in rec.items() if t != 10] == [None] * 12
    assert rec[10]["reinit"]["source"] == "edgetam_last_good"
    assert rec[10]["reinit"]["reason"] == "lost"
    assert rec[10]["job_submitted"] is None          # the scheduled call was the re-init
    assert len(method.reinits) == 1


def test_silhouette_only_never_recovers():
    clip = _toy_clip()
    seg, sam3 = _models()
    method = FakeMaskless()
    policy = SilhouetteOnly(sam3)
    _, rec, _ = _drive(policy, method, clip, range(12), lambda t, m: _out(t, lost=t >= 3))
    assert all(rec[t]["given"] is None for t in range(1, 12))
    assert method.reinits == [] and method.late == []
    assert policy.summary()["calls"] == {"sam3": {"sync": 1, "job": 0},
                                         "edgetam": {"sync": 0, "job": 0}}


def test_seg_every_frame_starts_then_steps():
    clip = _toy_clip()
    seg, sam3 = _models(masks=lambda idx, prompt: _box(5, 17, 8, 20 + idx % 3))
    policy = SegEveryFrame(seg, sam3)
    mask0, rec, _ = _drive(policy, FakeMaskless(), clip, range(6), lambda t, m: _out(t))
    assert np.array_equal(mask0, TARGET)                 # InitData mask: frame-0 SAM 3
    assert [(k, i) for k, i, _ in seg.tracker.calls] == [("start", 0), ("step", 1), ("step", 2),
                                                         ("step", 3), ("step", 4), ("step", 5)]
    assert np.array_equal(seg.tracker.calls[0][2], mask0)  # start prompted with SAM 3's mask
    for t in range(6):                                     # EdgeTAM's mask, synchronously
        assert np.array_equal(rec[t]["given"], _box(5, 17, 8, 20 + t % 3))
        assert rec[t]["sync_ms"] == pytest.approx(2.0)     # frame-0 SAM 3 is startup work
    assert policy.summary()["frame0"]["ms"] == pytest.approx(10.0)


# --- frame-0 SAM 3 rule (the A8 cache's) ------------------------------------------------

def test_frame0_rule_matches_the_mask_cache():
    davis = Clip(id="davis/bmx-trees#2", frames=[], timestamps=np.zeros(0), K=None,
                 meta={"scene_type": "outdoor", "dataset": "davis2017", "sequence": "bmx-trees",
                       "target_instance": 2})
    assert cache_sam3_rule(davis) == {"prompt": "a cyclist", "prompt_source": "DAVIS_TARGETS",
                                      "iou_ref": "gt"}
    pot = Clip(id="pot/V06_2", frames=[], timestamps=np.zeros(0), K=None,
               meta={"scene_type": "indoor", "dataset": "pot280", "sequence": "V06_2"})
    assert cache_sam3_rule(pot)["iou_ref"] == "quad_from_corners"
    toy = _toy_clip()
    assert cache_sam3_rule(toy) == {"prompt": None, "prompt_source": None, "iou_ref": "gt"}

    seg, sam3 = _models()
    policy = SilhouetteOnly(sam3)
    assert np.array_equal(policy.start(toy), TARGET)
    frame0 = policy.summary()["frame0"]
    assert frame0["pick_rule"] == "max IoU to gt frame 0"       # the cache's label
    assert frame0["picked"] == 1 and frame0["pick_iou"] == 1.0
    assert frame0["prompt"] == "a toy" and frame0["prompt_source"] == "explicit"

    bad = dataclasses.replace(toy, meta={**toy.meta, "dataset": "davis2017",
                                         "sequence": "bmx-trees", "target_instance": 2})
    with pytest.raises(ValueError, match="cache rule"):
        policy.start(bad)


def test_worker_adapter_reserves_segmentation_results():
    worker = DeferredWorker(max_pending=2)
    adapter = WorkerAdapter(worker)
    adapter.reserve("segmentation")
    for kind in ("segmentation", "depth_keyframe"):
        assert adapter.submit(Job(kind, 0, 0.0, None, 0, lambda kind=kind: kind))
    assert [r.value for r in adapter.poll(5)] == ["depth_keyframe"]   # a method's poll
    ready, discarded = adapter.take("segmentation")
    assert [r.value for r in ready] == ["segmentation"] and discarded == []
    assert adapter.take("segmentation") == ([], [])
    with pytest.raises(ValueError):
        adapter.take("bundle")


# --- runner integration -----------------------------------------------------------------

@pytest.fixture(scope="module")
def turntable(tmp_path_factory):
    cfg = dataclasses.replace(tiny_config("asymmetric", "turntable"), n_frames=25, supersample=1)
    return load_synthetic(generate_scene(cfg, tmp_path_factory.mktemp("exp8_policy")))


def _gt_models(clip, seconds=0.002, sleep=0.0):
    gt = lambda idx, prompt: np.asarray(clip.masks["gt"][idx], bool)       # noqa: E731
    tracker = FakeTracker(gt, seconds=seconds, sleep=sleep)
    decoy = np.zeros(clip.frame(0).shape[:2], bool)
    decoy[:10, :10] = True
    detector = FakeDetector(np.asarray(clip.masks["gt"][0], bool), decoy)
    return (LiveEdgeTam(tracker=tracker, device="fake"),
            LiveSam3(prompt="an object", detector=detector, device="fake"))


def _policy_cfg(clip, **kw):
    return RunConfig(experiment="exp8_test", mask_source=POLICY_MASK_SOURCE,
                     landmark_source=None, write_videos=False,
                     controls={"gt_depth": clip.dense_gt.frame(0).depth}, **kw)


def _maskless():
    return PnPMasklessMethod(depth_source="gt_depth", tau_occ=100.0, tau_edge=5.0)


def _load(run_dir):
    run = json.loads((run_dir / "run.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "per_frame.jsonl").read_text().splitlines()]
    return run, rows


def test_plus_n_pattern_through_run_offline(turntable, tmp_path):
    """Frame 0 given, then late masks only; a blank frame 8 kills every track, the method is
    re-initialized at the next scheduled call (10), and the job for frame 5 (7-frame delay,
    still pending at 10) arrives at 12 as a stale pre-reinit mask and is discarded."""
    frames = [turntable.frame(t) for t in range(turntable.n_frames)]
    frames[8] = np.full_like(frames[8], 128)
    clip = dataclasses.replace(turntable, frames=frames)
    seg, sam3 = _gt_models(clip)
    policy = SilhouettePlusN(5, seg, sam3)
    cfg = _policy_cfg(clip, nominal_ms={"segmentation": 7000 / 30})
    run, rows = _load(run_offline(clip, _maskless(), cfg, out_root=tmp_path, mask_policy=policy))

    ev = {r["t"]: r["events"] for r in rows}
    seg_rows = {r["t"]: r["segmentation"] for r in rows}
    assert seg_rows[0]["given_mask"] is True
    assert all(not seg_rows[t]["given_mask"] for t in range(1, 25) if t != 10)
    assert seg_rows[5]["job_submitted"] == 5
    assert rows[8]["lost"] and rows[9]["lost"]
    assert seg_rows[10]["reinit"]["reason"] == "lost"
    assert seg_rows[10]["reinit"]["source"] == "edgetam_last_good"
    assert seg_rows[10]["given_mask"] is True
    assert "reinit" in ev[10] and "reinit_source:edgetam_last_good" in ev[10]
    assert not rows[10]["lost"]
    # stale pre-reinit mask: discarded by the method (generation), surfaced as an event
    assert [s["reason"] for s in seg_rows[12]["late_masks"]] == ["stale_generation"]
    assert "late_mask_stale:5" in ev[12]
    assert "late_mask_discarded:stale_generation@5" in ev[12]
    assert not any(e.startswith("async_integrated") for e in ev[12])
    assert seg_rows[15]["job_submitted"] == 15
    assert seg_rows[20]["job_skipped"] == "pending"
    assert "async_integrated:segmentation@15" in ev[22] and "late_mask:15" in ev[22]

    policy_log = run["mask_policy"]
    assert run["mask_source"] == "mask_policy:silhouette_plus_5"
    assert policy_log["name"] == "silhouette_plus_5" and policy_log["n"] == 5
    assert policy_log["summary"]["frame0"]["pick_rule"] == "max IoU to gt frame 0"
    assert policy_log["summary"]["reinits"] == {"edgetam_last_good": 1}
    assert policy_log["summary"]["late_masks"] == {"integrated": 1, "stale_generation": 1,
                                                   "superseded": 0, "too_old": 0, "errors": 0}
    assert policy_log["summary"]["calls"] == {"sam3": {"sync": 1, "job": 0},
                                              "edgetam": {"sync": 1, "job": 2}}


def test_late_masks_never_backfill_shown_frames(turntable):
    """Shown masks are fixed when a frame is returned: a late mask (here empty, IoU 0, so it
    also forces a re-initialization) changes later frames only."""
    from wrap3d.runner.offline import build_init
    clip = turntable
    seg, sam3 = _gt_models(clip)
    gt = seg.tracker.masks          # the late mask for frame 3 is empty; others are the gt
    seg.tracker.masks = lambda idx, prompt: np.zeros_like(gt(idx, prompt)) if idx == 3 else gt(idx, prompt)
    policy = SilhouettePlusN(3, seg, sam3)
    method = _maskless()
    mask0 = policy.start(clip)
    cfg = _policy_cfg(clip)
    method.initialize(build_init(clip, method, cfg, mask0=mask0))
    worker = WorkerAdapter(DeferredWorker())
    method.worker = worker
    policy.attach(method, worker)
    outs, shown, given = [], [], []
    for t in range(12):
        frame = clip.frame(t)
        worker.prefetch(t, frame_waiting=True)
        mask = policy.mask_for(t, frame, method)
        out = method.update(frame, mask, float(clip.timestamps[t]))
        policy.on_result(t, frame, out)
        validate_output(out, mask, frame_shape=frame.shape[:2])
        outs.append(out)
        given.append(mask)
        shown.append(np.array(out.aux.get("shown_mask", mask), bool, copy=True))
    # the job for frame 3 arrives at 8, and nothing before 8 changed afterwards
    assert "late_mask:3" in outs[8].events and "reinit" in outs[8].events
    assert not outs[8].lost
    assert not any("late_mask" in e for out in outs[:8] for e in out.events)
    assert [t for t, m in enumerate(given) if m is not None] == [0, 8]    # frame 0, re-init
    for t, out in enumerate(outs):
        assert np.array_equal(out.aux.get("shown_mask", given[t]), shown[t]), t
    assert shown[3].any() and shown[7].any()        # the empty late mask was never shown


def test_no_policy_run_unchanged(turntable, tmp_path):
    """Without a policy, run.json and per_frame rows keep exactly their keys (the
    byte-for-byte check against the pre-F2 runner is in the task report)."""
    cfg = RunConfig(experiment="exp8_test", mask_source="gt", landmark_source=None,
                    write_videos=False, controls={"gt_depth": turntable.dense_gt.frame(0).depth})
    run, rows = _load(run_offline(turntable, _maskless(), cfg, out_root=tmp_path))
    assert "mask_policy" not in run and run["mask_source"] == "gt"
    assert sorted(rows[0]) == ["composite_ms", "coverage", "coverage_gt", "coverage_uv",
                               "diagnostics", "events", "foreground_ms", "job_ms",
                               "landmark_slip_median", "landmark_slip_uv_secondary_median",
                               "lost", "render_ms", "t", "update_ms"]
    with pytest.raises(ValueError, match="mask_policy"):
        run_offline(turntable, _maskless(), dataclasses.replace(cfg, mask_source=POLICY_MASK_SOURCE),
                    out_root=tmp_path)
    seg, sam3 = _gt_models(turntable)
    with pytest.raises(ValueError, match="mask_source"):
        run_offline(turntable, _maskless(), cfg, out_root=tmp_path,
                    mask_policy=SilhouetteOnly(sam3))


def test_segmentation_ms_and_call_counts_recorded(turntable, tmp_path):
    seg, sam3 = _gt_models(turntable, seconds=0.004)
    policy = SegEveryFrame(seg, sam3)
    method = PnPMethod(depth_source="gt_depth")
    run, rows = _load(run_offline(turntable, method, _policy_cfg(turntable), out_root=tmp_path,
                                  mask_policy=policy))
    n = turntable.n_frames
    assert [r["segmentation"]["sync_ms"] for r in rows] == pytest.approx([4.0] * n)
    assert all(r["segmentation"]["given_mask"] for r in rows)
    assert all(r["update_ms"] >= r["segmentation"]["method_update_ms"] for r in rows)
    summary = run["mask_policy"]["summary"]
    assert summary["calls"] == {"sam3": {"sync": 1, "job": 0}, "edgetam": {"sync": n, "job": 0}}
    assert summary["sync_ms_total"] == pytest.approx(4.0 * n)
    assert summary["frame0"]["ms"] == pytest.approx(10.0)


def test_run_realtime_with_policy_smoke(turntable, tmp_path):
    seg, sam3 = _gt_models(turntable, sleep=0.01)
    policy = SilhouettePlusN(5, seg, sam3)
    run_dir = run_realtime(turntable, _maskless(), _policy_cfg(turntable), worker_kind="thread",
                           repeats=1, fps=60.0, out_root=tmp_path, mask_policy=policy)
    doc = json.loads((run_dir / "realtime.json").read_text())
    assert doc["mask_source"] == "mask_policy:silhouette_plus_5"
    assert doc["mask_policy"]["name"] == "silhouette_plus_5"
    rows = doc["per_frame"][0]
    assert all("segmentation" in r for r in rows)
    assert rows[0]["segmentation"]["given_mask"] is True
    jobs = [j for j in doc["per_job"][0] if j["kind"] == "segmentation"]
    assert jobs and all(j["error"] is None for j in jobs)
    summary = doc["mask_policy"]["per_repeat"][0]
    assert summary["calls"]["edgetam"]["job"] == len(jobs)
    assert doc["nominal_ms"]["segmentation"] > 0
