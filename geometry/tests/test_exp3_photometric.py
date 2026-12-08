"""Task 28: photometric pose refinement (``pnp_photometric``, spec 8.3).

Scene: frame 6 of the 640x480, f = 600 catalog clip ``cylinder_turntable_seed0``
(as ruling R20 does for PnP). The 160x120 tiny turntable cannot resolve rotation
(R20): there, starting from the true pose, the refinement drifts 1.3 deg.

The reference points are the method's own: ``PnPPhotometricMethod.initialize``
with the ``gt_depth`` control (frame-0 pixels in the eroded mask with a finite
model render depth, seeded subsample to 5000).

The perturbation rotates 2 deg about the object's centroid (in ``C_t``) and moves
1 cm. A 2 deg rotation about the camera centre (O = C_0 is 0.54 m from the object,
so ~19 px of image motion) is outside the basin of the 2-level pyramid and
diverges (measured 6.1 deg at frame 6).

Floor: the scene's light is fixed in the world while the object turns, so the
shading changes (signed residual trend of -0.007..+0.025 across the cylinder at
frame 6) and, with no exposure model, the photometric optimum sits ~0.06 deg off
the true pose.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from wrap3d.camera import invert_pose, make_pose, rotation_angle_deg, transform
from wrap3d.data.synthetic import load_synthetic
from wrap3d.methods.photometric import PnPPhotometricMethod, refine_pose_photometric
from wrap3d.runner import RunConfig
from wrap3d.runner.offline import build_init

CLIP = Path(__file__).parents[1] / "data" / "synthetic" / "cylinder_turntable_seed0"
FRAME = 6


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0


@pytest.fixture(scope="module")
def problem():
    if not (CLIP / "scene.json").exists():
        pytest.skip("catalog clip data/synthetic/cylinder_turntable_seed0 not generated")
    clip = load_synthetic(CLIP)
    cfg = RunConfig(experiment="test", mask_source="gt", landmark_source="synthetic",
                    write_videos=False, controls={"gt_depth": clip.dense_gt.frame(0).depth})
    method = PnPPhotometricMethod(depth_source="gt_depth")
    method.initialize(build_init(clip, method, cfg))
    T0 = clip.dense_gt.frame(0).T_cam_obj
    Tt = clip.dense_gt.frame(FRAME).T_cam_obj
    return dict(ref_gray=method._ref_gray, P=method._ref_pts, vals=method._ref_vals,
                gray=_gray(clip.frame(FRAME)), K=method._K,
                T_true=Tt @ invert_pose(T0))                 # T_{C_t <- C_0}


def _rot_err(T, T_true):
    return rotation_angle_deg(T[:3, :3].T @ T_true[:3, :3])


def test_refine_reduces_rotation_error(problem):
    p = problem
    assert len(p["P"]) == 5000
    axis = np.array([1.0, 2.0, 0.5]) / np.linalg.norm([1.0, 2.0, 0.5])
    R = cv2.Rodrigues(np.radians(2.0) * axis)[0]
    c = transform(p["T_true"], p["P"]).mean(0)               # object centroid in C_t
    shift = 0.01 * np.array([1.0, -1.0, 1.0]) / np.sqrt(3)  # 1 cm
    T_init = make_pose(R, c - R @ c + shift) @ p["T_true"]
    err0 = _rot_err(T_init, p["T_true"])
    assert err0 == pytest.approx(2.0, abs=1e-6)
    T, info = refine_pose_photometric(p["ref_gray"], p["P"], p["vals"], p["gray"], p["K"], T_init)
    err1 = _rot_err(T, p["T_true"])
    assert info["accepted"] and info["residual_after"] <= info["residual_before"]
    assert info["iters_run"] >= 1
    assert err1 < 0.5 * err0, f"rotation error {err0:.3f} -> {err1:.3f} deg"


def test_refine_no_worse_when_exact(problem):
    p = problem
    T, info = refine_pose_photometric(p["ref_gray"], p["P"], p["vals"], p["gray"], p["K"],
                                      p["T_true"])
    assert _rot_err(T, p["T_true"]) < 0.1
    assert np.isfinite(info["residual_before"]) and np.isfinite(info["residual_after"])


def test_photometric_tiny_scene_smoke(tiny_scene, tmp_path):
    # Final review item 5: runs without the gitignored catalog clip. The tiny scene cannot
    # resolve rotation (R20), so this only checks that the method runs end to end and
    # reports its photometric diagnostics on every frame.
    import json

    from wrap3d.runner import run_offline

    clip = tiny_scene("cylinder", "turntable")
    cfg = RunConfig(experiment="test", mask_source="gt", landmark_source="synthetic",
                    write_videos=False, controls={"gt_depth": clip.dense_gt.frame(0).depth})
    run_dir = run_offline(clip, PnPPhotometricMethod(depth_source="gt_depth"), cfg, out_root=tmp_path)
    rows = [json.loads(line) for line in (run_dir / "per_frame.jsonl").read_text().splitlines()]
    assert len(rows) == clip.n_frames
    keys = {"photometric_accepted", "photometric_residual_before", "photometric_residual_after",
            "photometric_iters", "photometric_delta_deg"}
    for r in rows:
        assert keys <= set(r["diagnostics"]), r["t"]
        assert "photometric" in r["diagnostics"]["timings_ms"]
    assert any(r["diagnostics"]["photometric_accepted"] is not None for r in rows[1:])
