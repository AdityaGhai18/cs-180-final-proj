import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from wrap3d.data.clip import Clip
from wrap3d.groundtruth.schema import DenseGT, Landmark, LandmarkSet
from wrap3d.methods.base import InitData, OracleMethod, WrapOutput, validate_output
from wrap3d.runner import offline, replay
from wrap3d.runner.offline import RunConfig, build_init, run_offline
from wrap3d.runner.replay import run_replay
from wrap3d.texture import Placement


def _clip(n=2):
    return Clip(id="synthetic/interface", frames=[np.full((4, 4, 3), 100, np.uint8)] * n,
                timestamps=12.5 + np.arange(n) / 13.0, K=None,
                masks={"gt": [np.ones((4, 4), bool)] * n}, meta={"scene_type": "indoor"})


def _config(**kwargs):
    return RunConfig(
        "interface", "gt", kwargs.pop("landmark_source", None), texture="checkerboard",
        **{"write_videos": False, **kwargs},
    )


def _rows(run_dir):
    return [json.loads(line) for line in (run_dir / "per_frame.jsonl").read_text().splitlines()]


def _json(run_dir, name):
    return json.loads((run_dir / name).read_text())


@pytest.fixture
def object_clip(tmp_path):
    clip = _clip()
    (tmp_path / "gt").mkdir()
    pose0 = np.diag([-1.0, -1.0, 1.0, 1.0])
    pose0[:3, 3] = [1.0, 2.0, 3.0]
    pose1 = pose0.copy()
    pose1[2, 3] += 0.2
    for t, pose in enumerate((pose0, pose1)):
        np.savez(tmp_path / "gt" / f"{t:06d}.npz",
                 uv_ref=np.full((4, 4, 2), np.nan),
                 obj_xyz=np.broadcast_to([-0.5375, -0.7625, 0.25], (4, 4, 3)),
                 depth=np.full((4, 4), 3.25 + 0.2 * t), T_cam_obj=pose,
                 visible=np.ones((4, 4), bool))
    clip.dense_gt = DenseGT(tmp_path, Placement.from_mask(clip.masks["gt"][0]), 0.2)
    clip.landmarks["synthetic"] = LandmarkSet(
        clip_id=clip.id, clip_identity={}, source="synthetic", strength="exact",
        annotator="test", target={}, frames=[0, 1],
        landmarks=[Landmark(0, 0, {0: (1.25, 1.25, "visible"), 1: (1.25, 1.25, "visible")})],
    )
    return clip


class _ObjectOracle:
    name = "object_oracle"
    needs_K = False

    def __init__(self, offset):
        self.offset = offset

    def initialize(self, init):
        self.init = init

    def update(self, frame, mask, timestamp):
        t = self.init.frame_index(timestamp)
        gt = self.init.controls["gt_frame"](t)
        pose0 = self.init.controls["gt_frame"](0).T_cam_obj
        out = WrapOutput(np.full((4, 4, 2), np.nan), mask & gt.visible)
        out.coord_kind = "obj"
        out.tile_world = 0.05
        out.tile_origin = np.array([1.50, 2.75, 3.25])
        out.obj_xyz = gt.obj_xyz @ pose0[:3, :3].T + pose0[:3, 3]
        if t:
            out.obj_xyz[..., 2] += self.offset
        out.normals_obj = np.broadcast_to([0, 0, 1], out.obj_xyz.shape)
        return out


@pytest.mark.parametrize(("offset", "slip"), [(0.0, 0.0), (0.0125, 0.25)])
def test_obj_coord_slip(object_clip, tmp_path, offset, slip):
    cfg = _config(controls={"gt_frame": object_clip.dense_gt.frame}, landmark_source="synthetic")
    run_dir = run_offline(object_clip, _ObjectOracle(offset), cfg, tmp_path)

    metrics = _json(run_dir, "metrics.json")
    assert metrics["slip"] == {
        "median": pytest.approx(slip), "p95": pytest.approx(slip),
        "missing_frac": 0.0, "n_obs": 1,
    }
    assert _rows(run_dir)[1]["landmark_slip_median"] == pytest.approx(slip)
    assert metrics["image_slip_px"] is None and metrics["distortion"] is None
    run = _json(run_dir, "run.json")
    assert run["coord_kind"] == "obj"
    assert run["metrics_enabled"]["image_slip_px"] is False
    assert run["metrics_enabled"]["distortion"] is False


def test_obj_render_and_dense_jumps_without_reference_uv(object_clip, tmp_path, monkeypatch):
    # The centroid-relative xy=(0.75, 0.25) hits the green texel. A z-facing
    # normal gives this plane all the weight, and uniform luma gives shading 1.
    texture = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], np.uint8)
    monkeypatch.setattr(offline, "load_texture", lambda name: texture)
    monkeypatch.setattr(offline, "numbered_grid", lambda: texture)
    frames = {}

    class FrameCapture:
        codec = "test"

        def __init__(self, path):
            self.frames = frames[path.name] = []

        def write(self, frame):
            self.frames.append(frame.copy())

        def close(self):
            pass

    monkeypatch.setattr(offline, "VideoWriter", FrameCapture)
    cfg = _config(controls={"gt_frame": object_clip.dense_gt.frame}, write_videos=True)
    run_dir = run_offline(object_clip, _ObjectOracle(0.0125), cfg, tmp_path)

    green = np.broadcast_to([0, 255, 0], (4, 4, 3))
    for name in ("grid.mp4", "material.mp4"):
        assert len(frames[name]) == object_clip.n_frames
        for frame in frames[name]:
            np.testing.assert_array_equal(frame, green)
    metrics = _json(run_dir, "metrics.json")
    assert metrics["coverage_gt"]["mean"] == 1.0
    assert metrics["jumps"] == {"count": 1, "per_100_frames": 50.0}
    failures = _json(run_dir / "failures", "failures.json")
    assert failures["score"] == "median_obj_err_tiles"
    assert [(r["t"], r["score"]) for r in failures["frames"]] == [
        (1, pytest.approx(0.25)), (0, pytest.approx(0.0)),
    ]


def _obj_output():
    out = WrapOutput(np.full((4, 4, 2), np.nan), np.ones((4, 4), bool))
    out.coord_kind = "obj"
    out.obj_xyz = np.broadcast_to([0.10, 0.20, 0.30], (4, 4, 3)).copy()
    out.normals_obj = np.broadcast_to([0, 0, 1.0], (4, 4, 3)).copy()
    out.tile_world = 0.05
    out.tile_origin = np.array([0.05, 0.05, 0.05])
    return out


@pytest.mark.parametrize("tile_world", [None, 0.0, -0.05, np.nan, np.inf])
def test_obj_requires_tile_world(tile_world):
    out = _obj_output()
    out.tile_world = tile_world
    with pytest.raises(ValueError, match="tile_world"):
        validate_output(out, out.valid)


@pytest.mark.parametrize(("field", "value"), [
    ("obj_xyz", np.zeros((4, 4, 2))),
    ("obj_xyz", np.full((4, 4, 3), np.nan)),
    ("normals_obj", None),
    ("normals_obj", np.zeros((4, 3, 3))),
    ("normals_obj", np.full((4, 4, 3), np.inf)),
    ("tile_origin", np.zeros(2)),
    ("tile_origin", np.array([0.0, 0.0, np.inf])),
])
def test_validate_object_fields(field, value):
    out = _obj_output()
    setattr(out, field, value)
    with pytest.raises(ValueError, match=field):
        validate_output(out, out.valid)


def test_obj_coord_map_is_independent_of_uv_and_origin():
    from wrap3d.methods.base import coord_map

    out = _obj_output()
    validate_output(out, None)
    np.testing.assert_allclose(coord_map(out), np.broadcast_to([2, 4, 6], (4, 4, 3)))


class _Valid:
    name = "valid"
    needs_K = False

    def initialize(self, init):
        self.init = init
        self.masks = []

    def update(self, frame, mask, timestamp):
        assert mask is not None
        self.masks.append(mask)
        return WrapOutput(np.zeros((4, 4, 2)), mask)


@pytest.mark.parametrize("runner", [run_offline, run_replay])
def test_none_mask_rejected_for_regular_methods(runner, tmp_path):
    clip = _clip()
    clip.masks["gt"][1] = None
    method = _Valid()
    with pytest.raises(ValueError, match="supports_maskless"):
        runner(clip, method, _config(), out_root=tmp_path)
    assert len(method.masks) == 1


class _Maskless(_Valid):
    supports_maskless = True

    def __init__(self, with_silhouette=True):
        self.with_silhouette = with_silhouette

    def update(self, frame, mask, timestamp):
        if mask is not None:
            return super().update(frame, mask, timestamp)
        self.masks.append(None)
        valid = np.zeros((4, 4), bool)
        valid[:2, :2] = True
        out = WrapOutput(np.zeros((4, 4, 2)), valid)
        out.silhouette = np.ones((4, 4), bool) if self.with_silhouette else None
        return out


@pytest.mark.parametrize("runner", [run_offline, run_replay])
def test_frame_zero_still_requires_a_mask(runner, tmp_path):
    clip = _clip()
    clip.masks["gt"][0] = None
    with pytest.raises(ValueError, match="frame 0.*initializ"):
        runner(clip, _Maskless(), _config(), out_root=tmp_path)


@pytest.mark.parametrize(("with_silhouette", "coverage"), [(True, 0.25), (False, 1.0)])
def test_opted_in_maskless_offline_uses_silhouette_or_valid(tmp_path, with_silhouette, coverage):
    clip = _clip()
    clip.masks["gt"][1] = None
    method = _Maskless(with_silhouette)
    run_dir = run_offline(clip, method, _config(), out_root=tmp_path)
    assert method.masks[1] is None
    assert _rows(run_dir)[1]["coverage"] == coverage
    assert _rows(run_dir)[1]["render_ms"] is not None


def test_opted_in_maskless_replay_passes_none(tmp_path):
    clip = _clip()
    clip.masks["gt"][1] = None
    method = _Maskless()
    run_replay(clip, method, _config(), repeats=1, out_root=tmp_path)
    assert method.masks[1] is None


def test_maskless_valid_pixels_must_be_inside_the_silhouette():
    out = WrapOutput(np.zeros((4, 4, 2)), np.ones((4, 4), bool))
    out.silhouette = np.zeros((4, 4), bool)
    with pytest.raises(ValueError, match="outside.*silhouette"):
        validate_output(out, None)


def test_replay_oracle_uses_source_indices_past_skipped_frames(monkeypatch, tmp_path):
    clip = _clip(n=5)
    ticks = iter(np.arange(10) * 0.05)
    monkeypatch.setattr(replay, "time", SimpleNamespace(perf_counter=ticks.__next__))
    indices = []

    def gt_uv(t):
        indices.append(t)
        return np.full((4, 4, 2), t)

    run_dir = run_replay(clip, OracleMethod(), _config(controls={"gt_uv_frames": gt_uv}),
                         repeats=1, out_root=tmp_path)
    assert indices == [0, 1, 2, 4]
    assert _json(run_dir, "replay.json")["n_frames_processed"] == 4


def test_build_init_exposes_only_source_metadata():
    clip = _clip()
    init = build_init(clip, _Valid(), _config())
    assert init.clip_id == clip.id
    assert init.frame_index(clip.timestamps[1]) == 1
    assert init.controls == {}
    with pytest.raises(ValueError, match="timestamp"):
        init.frame_index(1 / 30)


@pytest.mark.parametrize("timestamp", [12.5, np.nan, np.inf])
def test_build_init_rejects_ambiguous_or_nonfinite_source_timestamps(timestamp):
    clip = _clip()
    clip.timestamps[1] = timestamp
    with pytest.raises(ValueError, match="timestamp"):
        build_init(clip, _Valid(), _config())


def test_legacy_oracle_still_counts_updates():
    clip = _clip()
    mask = clip.masks["gt"][0]
    frame = clip.frame(0)
    init = InitData(frame, mask, 100.0, None, Placement.from_mask(mask),
                    {"gt_uv_frames": lambda t: np.full((4, 4, 2), t)})
    oracle = OracleMethod()
    oracle.initialize(init)
    for t in (0, 1):
        np.testing.assert_array_equal(oracle.update(frame, mask, 100.0).uv, t)


class _WithEvents(_Valid):
    def update(self, frame, mask, timestamp):
        out = super().update(frame, mask, timestamp)
        out.events = ["keyframe_added"]
        out.aux = {"uv_secondary": np.zeros((*out.valid.shape, 2)), "opaque": object()}
        out.diagnostics = {"small": np.array([2, 4]), "timing_ms": np.float32(1.5)}
        return out


def test_events_logged_but_aux_is_never_serialized(tmp_path):
    run_dir = run_offline(_clip(), _WithEvents(), _config(), out_root=tmp_path)
    for row in _rows(run_dir):
        assert row["events"] == ["keyframe_added"]
        assert row["diagnostics"] == {"small": [2, 4], "timing_ms": 1.5}
        assert "aux" not in row


def test_events_and_aux_have_independent_defaults():
    a = WrapOutput.invalid(4, 4)
    b = WrapOutput.invalid(4, 4)
    a.events.append("keyframe_added")
    a.aux["depth"] = np.zeros((4, 4))
    assert b.events == [] and b.aux == {}


@dataclass
class _Diagnostic:
    array: np.ndarray


@pytest.mark.parametrize("nest", [
    lambda a: a,
    lambda a: [_Diagnostic(a)],
    lambda a: {"second": ({"third": a},)},
])
def test_large_diagnostics_are_rejected_inside_supported_containers(tmp_path, nest):
    class Large(_Valid):
        def update(self, frame, mask, timestamp):
            out = super().update(frame, mask, timestamp)
            out.diagnostics = {"first": nest(np.zeros((200, 300)))}
            return out

    with pytest.raises(ValueError, match=r"diagnostics.*aux"):
        run_offline(_clip(), Large(), _config(), out_root=tmp_path)


def test_run_rejects_switching_coordinate_kind(object_clip, tmp_path):
    class Mixed(_ObjectOracle):
        def update(self, frame, mask, timestamp):
            if timestamp == self.init.timestamp:
                return WrapOutput(np.zeros((4, 4, 2)), mask)
            return super().update(frame, mask, timestamp)

    cfg = _config(controls={"gt_frame": object_clip.dense_gt.frame})
    with pytest.raises(ValueError, match="coord_kind"):
        run_offline(object_clip, Mixed(0), cfg, out_root=tmp_path)


@pytest.mark.parametrize("field", ["tile_world", "tile_origin"])
def test_run_rejects_drift_from_frame_zero_placement(object_clip, tmp_path, field):
    class Drift(_ObjectOracle):
        def update(self, frame, mask, timestamp):
            out = super().update(frame, mask, timestamp)
            if timestamp == self.init.timestamp:
                self.origin = out.tile_origin
            elif field == "tile_world":
                out.tile_world *= 2
            else:
                self.origin[0] += 0.01
            out.tile_origin = self.origin
            return out

    cfg = _config(controls={"gt_frame": object_clip.dense_gt.frame})
    with pytest.raises(ValueError, match=rf"{field}.*frame 0.*frame 1"):
        run_offline(object_clip, Drift(0), cfg, out_root=tmp_path)


def test_shared_triplanar_placement_uses_centroid_and_bbox_diagonal():
    from wrap3d.texture import triplanar_placement

    origin, tile_world = triplanar_placement([[0, 0, 0], [3, 4, 0], [0, 0, 0]], repeats=2)
    np.testing.assert_allclose(origin, [1, 4 / 3, 0])
    assert tile_world == 2.5
    origin, tile_world = triplanar_placement(np.empty((0, 3)), repeats=2)
    assert np.isnan(origin).all() and np.isnan(tile_world)
