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

    def __init__(self, iou=0.9, skip_reason=None):
        self.skip_reason = skip_reason
        self.tau_edge = 5.0
        self.needs_reinit = False
        self.generation = 0
        self.iou = iou
        self.late = []            # (k, mask)
        self.reinits = []         # (timestamp, mask)

    def integrate_late_mask(self, k, mask_k):
        self.late.append((k, np.asarray(mask_k, bool)))
        if self.skip_reason is not None:
            return {"k": k, "iou": float("nan"), "skipped": True, "stale": True,
                    "reason": self.skip_reason, "needs_reinit": False}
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
                                     "ms": 2.0, "lock_wait_ms": pytest.approx(0.0, abs=5.0)}]
    assert rec[7]["lock_wait_ms"] == rec[7]["sync_calls"][0]["lock_wait_ms"]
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
    assert rec[5]["reinit"]["pick_iou"] == 1.0 and rec[5]["reinit"]["picked"] == 1
    assert np.array_equal(method.reinits[0][1], TARGET)
    assert len(method.reinits) == 1 and method.reinits[0][0] == float(clip.timestamps[5])
    assert rec[5]["sync_calls"][0]["model"] == "sam3"


def test_plus_n_recovers_from_loss_at_next_scheduled_call():
    clip = _toy_clip()
    seg, sam3 = _models()
    method = FakeMaskless()
    policy = SilhouettePlusN(5, seg, sam3)
    _, rec, worker = _drive(policy, method, clip, range(13),
                            lambda t, m: _out(t, lost=t in (7, 8, 9)))
    # the job for frame 5 (released at 10) predates the loss at 7: discarded by the adapter
    assert rec[10]["jobs_discarded"] == [5] and method.late == []
    assert "seg_job_discarded@5" in rec[10]["events"]
    assert "async_discarded:lost" in worker.drain_events()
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
    # Q40: mask0 (InitData and update(0)) is EdgeTAM's start mask, prompted with SAM 3's
    assert np.array_equal(mask0, _box(5, 17, 8, 20))
    assert [(k, i) for k, i, _ in seg.tracker.calls] == [("start", 0), ("step", 1), ("step", 2),
                                                         ("step", 3), ("step", 4), ("step", 5)]
    assert np.array_equal(seg.tracker.calls[0][2], TARGET)  # start prompted with SAM 3's mask
    for t in range(6):                                     # EdgeTAM's mask, synchronously
        assert np.array_equal(rec[t]["given"], _box(5, 17, 8, 20 + t % 3))
        # frame 0's SAM 3 and EdgeTAM start are startup work
        assert rec[t]["sync_ms"] == pytest.approx(0.0 if t == 0 else 2.0)
    frame0 = policy.summary()["frame0"]
    assert frame0["ms"] == pytest.approx(10.0) and frame0["edgetam_start_ms"] == pytest.approx(2.0)
    assert policy.summary()["calls"]["edgetam"] == {"sync": 6, "job": 0}


def _jobs_balance(policy):
    jobs = policy.summary()["jobs"]
    return jobs["submitted"] == jobs["completed"] + jobs["discarded"] + jobs["pending_at_end"]


def test_adapter_discards_masks_from_before_a_loss():
    clip = _toy_clip()
    seg, sam3 = _models()
    method = FakeMaskless()
    policy = SilhouettePlusN(10, seg, sam3)
    worker = WorkerAdapter(DeferredWorker({"segmentation": 3000 / 30}))     # 3-frame delay
    _, rec, worker = _drive(policy, method, clip, range(15),
                            lambda t, m: _out(t, lost=t == 12), worker)
    assert rec[10]["job_submitted"] == 10
    # released at 13; the method was lost at 12: stale ("lost") at the adapter
    assert rec[13]["jobs_discarded"] == [10] and rec[13]["late_masks"] == []
    assert "seg_job_discarded@10" in rec[13]["events"]
    assert "async_discarded:lost" in worker.drain_events()
    assert method.late == []
    assert worker.generation == 1 and worker.lost_since is None   # clear_lost() at 13
    assert _jobs_balance(policy) and policy.summary()["jobs"]["discarded"] == 1


def test_adapter_discards_masks_from_before_a_reinit():
    clip = _toy_clip()
    seg, sam3 = _models()
    method = FakeMaskless()
    policy = SilhouettePlusTriggered(seg, sam3)
    worker = WorkerAdapter(DeferredWorker({"segmentation": 7000 / 30}))     # 7-frame delay

    def outs(t, given):
        if t == 5:
            method.needs_reinit = True
        return _out(t, n_inliers=10 if t == 3 else 100)

    _, rec, worker = _drive(policy, method, clip, range(12), outs, worker)
    assert rec[3]["job_submitted"] == 3
    assert rec[6]["reinit"]["reason"] == "needs_reinit"
    assert rec[6]["reinit"]["adapter_generation"] == 1
    assert rec[10]["jobs_discarded"] == [3] and method.late == []
    assert "async_discarded:generation" in worker.drain_events()
    assert _jobs_balance(policy)


def test_method_side_stale_guard_is_surfaced():
    clip = _toy_clip()
    seg, sam3 = _models()
    method = FakeMaskless(skip_reason="superseded")
    policy = SilhouettePlusN(5, seg, sam3)
    _, rec, _ = _drive(policy, method, clip, range(13), lambda t, m: _out(t))
    assert "late_mask_discarded:superseded@5" in rec[10]["events"]
    assert rec[10]["late_masks"][0]["reason"] == "superseded"
    summary = policy.summary()
    assert summary["late_masks"]["superseded"] == 1 and summary["late_masks"]["integrated"] == 0
    assert summary["jobs"]["pending_at_end"] == 1 and _jobs_balance(policy)


def test_sam3_reinit_without_overlap_fails_and_is_rate_limited():
    clip = _toy_clip()
    seg, sam3 = _models()
    far = _box(18, 24, 0, 6)                     # overlaps neither TARGET nor the decoy
    reinit_sam3 = LiveSam3(prompt="a toy", detector=FakeDetector(far, DECOY), device="fake")
    method = FakeMaskless()
    policy = SilhouettePlusTriggered(seg, reinit_sam3, frame0_sam3=sam3)
    _, rec, _ = _drive(policy, method, clip, range(12), lambda t, m: _out(t, lost=t >= 4))
    assert method.reinits == []                   # never re-initialized from instance 0
    for t in (5, 10):
        assert rec[t]["reinit"]["failed"] and rec[t]["reinit"]["pick_iou"] == 0.0
        assert f"reinit_failed:sam3_no_overlap@{t}" in rec[t]["events"]
        assert rec[t]["given"] is None
    for t in (6, 7, 8, 9, 11):                    # Q39: failed attempts count too
        assert f"reinit_skipped:min_gap@{t}" in rec[t]["events"]
    assert policy.summary()["reinit_failures"] == 2


def test_sam3_reinit_weak_pick_logged():
    clip = _toy_clip()
    seg, sam3 = _models()
    weak = _box(6, 18, 8, 12)                     # IoU 1/3 with the last good mask
    reinit_sam3 = LiveSam3(prompt="a toy", detector=FakeDetector(weak, DECOY), device="fake")
    method = FakeMaskless()
    policy = SilhouettePlusTriggered(seg, reinit_sam3, frame0_sam3=sam3)
    _, rec, _ = _drive(policy, method, clip, range(7), lambda t, m: _out(t, lost=t == 4))
    assert "reinit_weak_pick:sam3@5" in rec[5]["events"]
    assert rec[5]["reinit"]["weak_pick"] and rec[5]["reinit"]["pick_iou"] == pytest.approx(1 / 3)
    assert len(method.reinits) == 1 and np.array_equal(method.reinits[0][1], weak)


def test_triggered_reinit_rate_limited():
    """Q39: re-init attempts (loss or needs_reinit) at least 5 frames apart."""
    clip = _toy_clip()
    seg, sam3 = _models()
    method = FakeMaskless()
    policy = SilhouettePlusTriggered(seg, sam3)

    def outs(t, given):
        if t == 6:
            method.needs_reinit = True            # blocked at 7-9, done at 10
        return _out(t, lost=4 <= t <= 7)

    _, rec, _ = _drive(policy, method, clip, range(17), outs)
    assert [t for t in rec if rec[t]["reinit"] is not None] == [5, 10]
    assert [rec[t]["reinit"]["reason"] for t in (5, 10)] == ["lost", "needs_reinit"]
    skipped = {t: rec[t]["reinit_skipped"]["reason"] for t in rec if rec[t]["reinit_skipped"]}
    assert skipped == {6: "lost", 7: "needs_reinit", 8: "needs_reinit", 9: "needs_reinit"}
    assert "reinit_skipped:min_gap@6" in rec[6]["events"]
    assert policy.summary()["reinit_skipped_min_gap"] == 4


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
    still pending at 10) arrives at 12 as a stale pre-reinit mask: the adapter discards it
    (generation bumped by the re-init) and the policy surfaces it."""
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
    # stale pre-reinit mask: discarded at the adapter, never integrated
    assert seg_rows[10]["reinit"]["adapter_generation"] == 1
    assert seg_rows[12]["late_masks"] == [] and seg_rows[12]["jobs_discarded"] == [5]
    assert "async_discarded:generation" in ev[12] and "seg_job_discarded@5" in ev[12]
    assert not any(e.startswith(("async_integrated", "late_mask")) for e in ev[12])
    assert seg_rows[15]["job_submitted"] == 15
    assert seg_rows[20]["job_skipped"] == "pending"
    assert "async_integrated:segmentation@15" in ev[22] and "late_mask:15" in ev[22]

    policy_log = run["mask_policy"]
    assert run["mask_source"] == "mask_policy:silhouette_plus_5"
    assert policy_log["name"] == "silhouette_plus_5" and policy_log["n"] == 5
    assert policy_log["summary"]["frame0"]["pick_rule"] == "max IoU to gt frame 0"
    assert policy_log["summary"]["reinits"] == {"edgetam_last_good": 1}
    assert policy_log["summary"]["late_masks"] == {"integrated": 1, "stale_generation": 0,
                                                   "superseded": 0, "too_old": 0, "errors": 0}
    jobs = policy_log["summary"]["jobs"]
    assert jobs["submitted"] == 2 and jobs["discarded"] == 1 and jobs["completed"] == 1
    assert jobs["submitted"] == jobs["completed"] + jobs["discarded"] + jobs["pending_at_end"]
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


class GivenGtPolicy:
    """Hands out the clip's gt masks through the policy code path (no segmentation)."""

    name = "given_gt"

    def run_params(self):
        return {"name": self.name}

    def start(self, clip):
        self.masks = clip.masks["gt"]
        return np.asarray(self.masks[0], bool)

    def attach(self, method, worker):
        pass

    def mask_for(self, t, frame, method):
        return np.asarray(self.masks[t], bool)

    def on_result(self, t, frame, out):
        return {}

    def summary(self):
        return {}


TIMING = ("_ms", "timing", "memory", "budget")


def _strip(obj):
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items()
                if k != "segmentation" and not any(s in k for s in TIMING)}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def test_policy_code_path_leaves_outputs_unchanged(turntable, tmp_path):
    """The same masks through no policy and through the policy path give identical rows
    and metrics, timing fields aside."""
    controls = {"gt_depth": turntable.dense_gt.frame(0).depth}
    plain = RunConfig(experiment="plain", mask_source="gt", landmark_source=None,
                      write_videos=False, controls=controls)
    a = run_offline(turntable, _maskless(), plain, out_root=tmp_path)
    b = run_offline(turntable, _maskless(), _policy_cfg(turntable), out_root=tmp_path,
                    mask_policy=GivenGtPolicy())
    for name in ("metrics.json",):
        assert _strip(json.loads((a / name).read_text())) == _strip(json.loads((b / name).read_text()))
    rows_a, rows_b = (_load(d)[1] for d in (a, b))
    assert _strip(rows_a) == _strip(rows_b)
    assert all("segmentation" not in r for r in rows_a)
    assert all(r["segmentation"] == {"method_update_ms": r["segmentation"]["method_update_ms"]}
               for r in rows_b)


def test_segmentation_ms_and_call_counts_recorded(turntable, tmp_path):
    seg, sam3 = _gt_models(turntable, seconds=0.004)
    policy = SegEveryFrame(seg, sam3)
    method = PnPMethod(depth_source="gt_depth")
    run, rows = _load(run_offline(turntable, method, _policy_cfg(turntable), out_root=tmp_path,
                                  mask_policy=policy))
    n = turntable.n_frames
    assert [r["segmentation"]["sync_ms"] for r in rows] == pytest.approx([0.0] + [4.0] * (n - 1))
    assert all(r["segmentation"]["given_mask"] for r in rows)
    assert all(r["update_ms"] >= r["segmentation"]["method_update_ms"] for r in rows)
    summary = run["mask_policy"]["summary"]
    assert summary["calls"] == {"sam3": {"sync": 1, "job": 0}, "edgetam": {"sync": n, "job": 0}}
    assert summary["sync_ms_total"] == pytest.approx(4.0 * (n - 1))
    assert summary["frame0"]["ms"] == pytest.approx(10.0)
    assert summary["frame0"]["edgetam_start_ms"] == pytest.approx(4.0)
    assert all(r["segmentation"]["lock_wait_ms"] >= 0 for r in rows)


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


# --- one device: no two threads in a model call at once (F3 fix round 2) -------------

class FakeDevice:
    """Counts threads inside any model call; ``max_active`` > 1 is concurrent MPS work."""

    def __init__(self):
        import threading
        self._guard = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.log = []             # (model, thread name)

    def call(self, model, seconds):
        import threading
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.log.append((model, threading.current_thread().name))
        try:
            time.sleep(seconds)
        finally:
            with self._guard:
                self.active -= 1


class DeviceTracker(FakeTracker):
    def __init__(self, device, masks, job_sleep):
        import threading
        super().__init__(masks)
        self.device, self.job_sleep = device, job_sleep
        self.entered = threading.Event()      # a worker-thread start (the job) is running

    def start(self, frame_idx, frame, mask):
        import threading
        if threading.current_thread().name == "wrap3d-worker":
            self.entered.set()
        self.device.call("edgetam.start", self.job_sleep)
        return super().start(frame_idx, frame, mask)

    def step(self, frame_idx, frame):
        self.device.call("edgetam.step", 0.01)
        return super().step(frame_idx, frame)


class DeviceDetector(FakeDetector):
    def __init__(self, device, target, decoy):
        super().__init__(target, decoy)
        self.device = device

    def detect(self, frame, prompt):
        self.device.call("sam3.detect", 0.02)
        return super().detect(frame, prompt)


def _device_models(device, job_sleep=0.3):
    tracker = DeviceTracker(device, lambda idx, prompt: _box(6, 18, 8, 20), job_sleep)
    return (LiveEdgeTam(tracker=tracker, device="fake"),
            LiveSam3(prompt="a toy", detector=DeviceDetector(device, TARGET, DECOY),
                     device="fake"))


def test_sam3_reinit_waits_for_a_running_edgetam_job():
    """The sweep's abort: a SAM 3 re-init on the main thread while the ThreadWorker ran an
    EdgeTAM job. Every model call must hold the one device lock; the wait is recorded."""
    from wrap3d.async_worker import ThreadWorker

    clip = _toy_clip()
    device = FakeDevice()
    seg, sam3 = _device_models(device)
    method = FakeMaskless()
    policy = SilhouettePlusTriggered(seg, sam3)
    base = ThreadWorker(max_pending=1)
    try:
        # job submitted at 1 (low inliers), lost at 2, SAM 3 re-init at 3: job still running
        def outs(t, given):
            if t == 2:                       # the job from frame 1 is inside EdgeTAM
                assert seg.tracker.entered.wait(timeout=5.0)
            return _out(t, n_inliers=0 if t == 1 else 100, lost=t == 2)
        _, rec, _ = _drive(policy, method, clip, range(5), outs, worker=WorkerAdapter(base))
        base.wait_idle(timeout=5.0)
    finally:
        base.close(wait=True)
    assert rec[1]["job_submitted"] == 1
    assert rec[3]["reinit"]["source"] == "sam3"
    assert ("edgetam.start", "wrap3d-worker") in device.log
    assert ("sam3.detect", "MainThread") in device.log
    assert device.max_active == 1
    sam3_call = next(c for c in rec[3]["sync_calls"] if c["model"] == "sam3")
    assert sam3_call["lock_wait_ms"] > 100            # waited for the 300 ms job
    assert rec[3]["lock_wait_ms"] == pytest.approx(sam3_call["lock_wait_ms"])
    assert policy.summary()["lock_wait_ms_total"] >= sam3_call["lock_wait_ms"]


def test_frame0_sam3_of_a_new_policy_waits_for_another_policys_job():
    """The lock is process-wide (the models are shared), not per policy."""
    from wrap3d.async_worker import ThreadWorker

    clip = _toy_clip()
    device = FakeDevice()
    seg, sam3 = _device_models(device)
    first = SilhouettePlusN(1, seg, sam3)
    base = ThreadWorker(max_pending=1)
    try:
        _drive(first, FakeMaskless(), clip, range(2), lambda t, m: _out(t),
               worker=WorkerAdapter(base))
        assert seg.tracker.entered.wait(timeout=5.0)        # job at 1 now inside EdgeTAM
        second = SilhouetteOnly(LiveSam3(prompt="a toy", detector=sam3.detector,
                                         device="fake"))
        second.start(clip)                                  # frame-0 SAM 3
        base.wait_idle(timeout=5.0)
    finally:
        base.close(wait=True)
    assert [m for m, _ in device.log][-2:] == ["edgetam.start", "sam3.detect"]
    assert device.max_active == 1
    assert second.summary()["frame0"]["lock_wait_ms"] > 100


def test_seg_every_frame_start_and_steps_hold_the_device_lock():
    clip = _toy_clip()
    device = FakeDevice()
    seg, sam3 = _device_models(device, job_sleep=0.01)
    policy = SegEveryFrame(seg, sam3)
    from wrap3d.runner import mask_policy as mp

    seen = []
    original = seg.tracker.step

    def step(frame_idx, frame):
        seen.append(mp.DEVICE_LOCK.locked())
        return original(frame_idx, frame)
    seg.tracker.step = step
    original_start = seg.tracker.start

    def start(frame_idx, frame, mask):
        seen.append(mp.DEVICE_LOCK.locked())
        return original_start(frame_idx, frame, mask)
    seg.tracker.start = start
    _, rec, _ = _drive(policy, PnPLike(), clip, range(3), lambda t, m: _out(t))
    assert seen and all(seen)
    assert "lock_wait_ms" in policy.summary()["frame0"]
    assert "edgetam_start_lock_wait_ms" in policy.summary()["frame0"]


class PnPLike:
    name = "pnp_like"
    supports_maskless = False


def test_run_params_record_the_device_lock():
    """Runs from before the process-wide lock (no ``model_lock``) never match for reuse."""
    from wrap3d.runner import mask_policy as mp
    seg, sam3 = _models()
    for policy in (SilhouetteOnly(sam3), SegEveryFrame(seg, sam3), SilhouettePlusN(5, seg, sam3),
                   SilhouettePlusTriggered(seg, sam3)):
        assert policy.run_params()["model_lock"] == mp.MODEL_LOCK
