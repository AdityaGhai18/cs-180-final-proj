from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import textwrap

import numpy as np
import pytest

from wrap3d.methods.base import WrapOutput
from wrap3d.runner.offline import RunConfig, run_offline
from wrap3d.runner.replay import replay_schedule
from wrap3d.runner.report import collect_runs


def _job(kind="bundle", src_frame=10, generation=0, fn=lambda: 7):
    from wrap3d.async_worker import Job

    return Job(kind, src_frame, src_frame / 30, None, generation, fn)


def test_deferred_release_deterministic():
    from wrap3d.async_worker import DeferredWorker

    releases = []
    for _ in range(2):
        worker = DeferredWorker({"bundle": 100.0}, fps=30)
        assert worker.submit(_job())
        assert worker.poll(12) == []
        results = worker.poll(13)
        assert len(results) == 1
        releases.append((results[0].released_frame, results[0].value))
    assert releases == [(13, 7), (13, 7)]


def test_thread_worker_runs_and_counts_budget():
    from wrap3d.async_worker import ThreadWorker

    worker = ThreadWorker()
    try:
        assert worker.submit(_job(fn=lambda: (time.sleep(0.005), "done")[1]))
        assert worker.wait_idle(timeout=2)
        results = worker.poll(17)
        assert len(results) == 1 and results[0].value == "done"
        assert results[0].released_frame == 17
        assert results[0].ms >= 4
        assert worker.busy_ms_total >= results[0].ms
    finally:
        worker.close()


def test_max_pending_one():
    from wrap3d.async_worker import ThreadWorker

    entered, release = threading.Event(), threading.Event()

    def blocked():
        entered.set()
        assert release.wait(2)
        return "done"

    worker = ThreadWorker(max_pending=1)
    try:
        assert worker.submit(_job(fn=blocked))
        assert entered.wait(1)
        assert not worker.submit(_job(src_frame=11))
        release.set()
        assert worker.wait_idle(timeout=2)
        assert len(worker.poll(12)) == 1
        assert worker.submit(_job(src_frame=12))
    finally:
        release.set()
        worker.close()


def test_stale_result_discarded_records_event():
    from wrap3d.async_worker import DeferredWorker, WorkerAdapter

    adapter = WorkerAdapter(DeferredWorker({"bundle": 0}, fps=30))
    assert adapter.submit(_job(src_frame=1))
    adapter.bump_generation()
    adapter.prefetch(1)
    assert adapter.poll(1) == []
    assert adapter.drain_events() == ["async_discarded:generation"]


def test_prefetched_result_revalidated_after_generation_bump():
    from wrap3d.async_worker import DeferredWorker, WorkerAdapter

    adapter = WorkerAdapter(DeferredWorker({"bundle": 0}, fps=30))
    assert adapter.submit(_job(src_frame=1))
    assert len(adapter.prefetch(1)) == 1
    adapter.bump_generation()
    assert adapter.poll(1) == []
    assert adapter.drain_events() == ["async_discarded:generation"]
    assert len(adapter.drain_completed()) == 1


def test_stale_result_after_loss_is_discarded():
    from wrap3d.async_worker import DeferredWorker, WorkerAdapter

    adapter = WorkerAdapter(DeferredWorker({}, fps=30))
    assert adapter.submit(_job(src_frame=2))
    adapter.mark_lost(3)
    adapter.prefetch(7)
    assert adapter.poll(7) == []
    assert adapter.drain_events() == ["async_discarded:lost"]


def test_prefetched_result_revalidated_after_loss():
    from wrap3d.async_worker import DeferredWorker, WorkerAdapter

    adapter = WorkerAdapter(DeferredWorker({"bundle": 0}, fps=30))
    assert adapter.submit(_job(src_frame=1))
    assert len(adapter.prefetch(1)) == 1
    adapter.mark_lost(2)
    assert adapter.poll(2) == []
    assert adapter.drain_events() == ["async_discarded:lost"]
    assert len(adapter.drain_completed()) == 1


def test_recovery_invalidates_buffered_pre_loss_result():
    from wrap3d.async_worker import DeferredWorker, WorkerAdapter

    adapter = WorkerAdapter(DeferredWorker({"bundle": 0}, fps=30))
    assert adapter.submit(_job(src_frame=1))
    assert len(adapter.prefetch(1)) == 1
    adapter.mark_lost(2)
    adapter.clear_lost()
    assert adapter.poll(2) == []
    assert adapter.drain_events() == ["async_discarded:generation"]
    assert len(adapter.drain_completed()) == 1


def test_interleaved_worker_only_runs_between_frames():
    from wrap3d.async_worker import InterleavedWorker

    ran = []
    worker = InterleavedWorker()
    assert worker.submit(_job(fn=lambda: ran.append("ran")))
    assert worker.poll(1, frame_waiting=True) == []
    assert ran == []
    results = worker.poll(2, frame_waiting=False)
    assert ran == ["ran"] and results[0].released_frame == 2
    assert worker.busy_ms_total >= results[0].ms


class _FakeMethod:
    name = "fake"
    needs_K = False

    def __init__(self, work_s=0.0, schedule_job=False):
        self.work_s = work_s
        self.schedule_job = schedule_job

    def initialize(self, init):
        assert hasattr(self, "worker")
        self.timestamps = []

    def update(self, frame, mask, timestamp):
        self.timestamps.append(timestamp)
        if self.schedule_job:
            self.worker.submit(_job(src_frame=len(self.timestamps) - 1,
                                     fn=lambda: (time.sleep(self.work_s), "job")[1]))
        elif self.work_s:
            time.sleep(self.work_s)
        return WrapOutput.invalid(*frame.shape[:2])


def _short_clip(tiny_scene, n=10):
    clip = tiny_scene("cylinder", "turntable")
    return dataclasses.replace(
        clip,
        frames=clip.frames[:n],
        timestamps=clip.timestamps[:n],
        masks={key: values[:n] for key, values in clip.masks.items()},
        dense_gt=None,
    )


def _cfg():
    return RunConfig(experiment="async_test", mask_source="gt", landmark_source=None,
                     write_videos=False)


@pytest.mark.slow
def test_realtime_paces_frames(tiny_scene, tmp_path):
    from wrap3d.runner.realtime import run_realtime

    clip = _short_clip(tiny_scene)
    path = run_realtime(clip, _FakeMethod(work_s=0.01), _cfg(), repeats=1,
                        fps=30, out_root=tmp_path)
    realtime = json.loads((path / "realtime.json").read_text())
    repeat = realtime["per_repeat"][0]
    assert repeat["processed_frames"] == list(range(10))
    assert repeat["wall_ms"] == pytest.approx(9 / 30 * 1000, rel=0.30)


@pytest.mark.slow
def test_realtime_skips_when_slow(tiny_scene, tmp_path):
    from wrap3d.runner.realtime import run_realtime

    clip = _short_clip(tiny_scene, n=12)
    path = run_realtime(clip, _FakeMethod(work_s=0.05), _cfg(), repeats=1,
                        fps=30, out_root=tmp_path)
    realtime = json.loads((path / "realtime.json").read_text())
    expected = [frame for frame, _, _ in replay_schedule(lambda _: 0.05, clip.n_frames)]
    actual = realtime["per_repeat"][0]["processed_frames"]
    assert len(actual) == len(expected)
    assert all(abs(a - e) <= 1 for a, e in zip(actual, expected))


def test_realtime_provenance_and_report_merge(tiny_scene, tmp_path):
    from wrap3d.runner.realtime import run_realtime

    clip = _short_clip(tiny_scene, n=3)
    cfg = dataclasses.replace(_cfg(), controls={"depth": "gt"})
    path = run_realtime(clip, _FakeMethod(), cfg, worker_kind="interleaved", repeats=1,
                        fps=1000, out_root=tmp_path)
    realtime = json.loads((path / "realtime.json").read_text())
    for key in ("label", "clip_id", "method", "repeats", "fps_clock", "resolution",
                "precision", "device", "K", "K_source", "seed", "mask_source",
                "landmark_source", "landmark_strength", "config", "controls_used", "control",
                "depth_model", "depth", "clip_meta", "git_commit", "versions"):
        assert key in realtime
    assert realtime["worker_kind"] == "interleaved"
    assert realtime["controls_used"] == ["depth"] and realtime["control"] is True
    assert realtime["config"]["worker_kind"] == realtime["worker_kind"]
    assert realtime["config"]["nominal_ms"] == realtime["nominal_ms"]
    assert "per_frame" in realtime and "per_job" in realtime
    row = collect_runs("async_test", tmp_path)[0]
    assert row["realtime.worker_kind"] == "interleaved"
    assert row["realtime.control"] is True


def test_measure_nominal_ms_uses_per_kind_medians():
    from wrap3d.runner.realtime import measure_nominal_ms

    data = {"per_repeat": [
        {"per_job": [{"kind": "bundle", "ms": 10}, {"kind": "bundle", "ms": 30},
                      {"kind": "segmentation", "ms": 50}]},
        {"per_job": [{"kind": "bundle", "ms": 20}, {"kind": "segmentation", "ms": 70}]},
    ]}
    assert measure_nominal_ms(data) == {"bundle": 20.0, "segmentation": 60.0}


def test_offline_separates_foreground_and_job_time(tiny_scene, tmp_path):
    clip = _short_clip(tiny_scene, n=3)
    cfg = dataclasses.replace(_cfg(), nominal_ms={"bundle": 0})
    path = run_offline(clip, _FakeMethod(work_s=0.003, schedule_job=True), cfg,
                       out_root=tmp_path)
    run = json.loads((path / "run.json").read_text())
    rows = [json.loads(line) for line in (path / "per_frame.jsonl").read_text().splitlines()]
    assert run["worker_kind"] == "deferred" and run["nominal_ms"] == {"bundle": 0}
    assert all(row["job_ms"] >= 2 and row["foreground_ms"] >= 0 for row in rows)
    assert all(row["update_ms"] == pytest.approx(row["job_ms"] + row["foreground_ms"], abs=0.1)
               for row in rows)


@pytest.mark.slow
def test_two_thread_mps_stable():
    env = dict(os.environ, KMP_INIT_AT_FORK="FALSE", OMP_NUM_THREADS="1")
    probe = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.backends.mps.is_available())"],
        cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True,
        timeout=30)
    if probe.returncode != 0:
        pytest.skip(f"could not probe MPS in this host environment: {probe.stderr[-200:]}")
    if probe.stdout.strip().splitlines()[-1] != "True":
        pytest.skip("MPS is unavailable on this host")

    script = textwrap.dedent("""
        import time
        import numpy as np
        import torch
        from wrap3d.async_worker import Job, ThreadWorker

        device = torch.device("mps")
        a = torch.randn((128, 128), device=device)
        b = torch.randn((128, 128), device=device)
        def workload():
            deadline = time.perf_counter() + 10
            value = None
            while time.perf_counter() < deadline:
                value = a @ b
                _ = float(value[0, 0].item())
            return value.cpu().numpy()
        worker = ThreadWorker()
        try:
            assert worker.submit(Job("bundle", 0, 0.0, None, 0, workload))
            main_result = workload()
            assert worker.wait_idle(timeout=12)
            thread_result = worker.poll(1)[0].value
            np.testing.assert_allclose(main_result, thread_result, rtol=1e-4, atol=1e-4)
        finally:
            worker.close()
    """)
    result = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
