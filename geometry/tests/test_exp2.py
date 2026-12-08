"""Experiment 2 harness: geometry and mapping scored at true poses (tracking held out)."""
import json

import numpy as np
import pytest

from wrap3d.depth import DepthResult
from wrap3d.mesh import Mesh


@pytest.fixture(scope="module")
def cyl(tiny_scene):
    return tiny_scene("cylinder", "turntable")


@pytest.fixture(scope="module")
def gt_mesh(cyl):
    from wrap3d.exp2.harness import build_geometry

    mesh, info = build_geometry("gt_mesh", cyl, cyl.K)
    return mesh


LAST = 11  # 60 deg into the tiny turntable


def test_gt_mesh_projection_zero_error(cyl, gt_mesh):
    from wrap3d.exp2.harness import evaluate_view

    for k in (3, LAST):
        r = evaluate_view(gt_mesh, cyl, cyl.K, k, "projection", scale_aligned=True)
        assert r["n_scored"] > 100
        assert r["uv_err_median"] < 1e-3
        assert r["coverage_gt"] > 0.98


def test_scale_alignment_recovers(cyl, gt_mesh):
    from wrap3d.exp2.harness import evaluate_view

    big = Mesh(gt_mesh.vertices * 1.3, gt_mesh.faces)  # about the camera centre
    # an 11 deg turn: at 60 deg the unaligned copy swings clear of the true silhouette
    aligned = evaluate_view(big, cyl, cyl.K, 2, "projection", scale_aligned=True)
    raw = evaluate_view(big, cyl, cyl.K, 2, "projection", scale_aligned=False)
    assert aligned["scale"] == pytest.approx(1 / 1.3, rel=1e-4)
    assert raw["scale"] == 1.0
    assert aligned["uv_err_median"] < 1e-3
    assert raw["n_scored"] > 100
    assert raw["uv_err_median"] > 0.05


def test_unseen_surface_invalid_under_projection(cyl, gt_mesh):
    from wrap3d.exp2.harness import evaluate_view

    gt = cyl.dense_gt.frame(LAST)
    unseen = gt.visible & ~np.isfinite(gt.uv_ref).all(-1)
    assert unseen.sum() > 20  # the turn reveals surface hidden at frame 0
    proj = evaluate_view(gt_mesh, cyl, cyl.K, LAST, "projection", scale_aligned=True)
    tri = evaluate_view(gt_mesh, cyl, cyl.K, LAST, "triplanar", scale_aligned=True)
    assert not proj["maps"]["valid"][unseen].any()
    assert tri["maps"]["valid"][unseen].mean() > 0.99
    assert proj["excluded_px"] == int(unseen.sum())


def test_replacement_target_zero_for_gt(cyl, gt_mesh):
    from wrap3d.exp2.harness import MAPPINGS, evaluate_view

    for mapping in MAPPINGS:
        r = evaluate_view(gt_mesh, cyl, cyl.K, LAST, mapping, scale_aligned=True)
        assert r["n_scored"] > 100, mapping
        assert r["replacement_l1_covered"] < 1e-6, mapping
        assert r["replacement_l1_full"] < 1e-6, mapping


def test_replacement_full_counts_uncovered_pixels(cyl, gt_mesh):
    """A geometry covering half the object is exact where it exists, but the composite
    shows the original frame on the other half: only the full-coverage error sees that."""
    from wrap3d.exp2.harness import MAPPINGS, evaluate_view

    cx = gt_mesh.vertices[gt_mesh.faces].mean(axis=1)[:, 0]
    half = Mesh(gt_mesh.vertices, gt_mesh.faces[cx < np.median(cx)])
    for mapping in MAPPINGS:
        r = evaluate_view(half, cyl, cyl.K, 3, mapping, scale_aligned=False)
        assert 0.2 < r["coverage_gt"] < 0.8, mapping
        if mapping == "projection":  # triplanar's frame comes from the half cloud, so not exact
            assert r["replacement_l1_covered"] < 1e-4
        assert r["replacement_l1_full"] > r["replacement_l1_covered"] + 0.01, mapping
        assert r["replacement_psnr_full"] < r["replacement_psnr_covered"], mapping
        assert r["n_full"] > r["n_scored"], mapping


def _fake_depth(clip):
    """Depth models replaced by the true frame-0 depth (background at 1.2 m)."""
    Z = np.nan_to_num(clip.dense_gt.frame(0).depth, nan=1.2).astype(np.float32)

    def depth_fn(c, model_name, t):
        assert t == 0
        if model_name == "dav2_rel_small":
            return DepthResult(1.0 / Z, "relative_inverse", "fake/rel", None, "cpu", 0.0)
        return DepthResult(Z, "metric_Z", f"fake/{model_name}", float(c.K.fx), "cpu", 0.0)

    return depth_fn


def test_controls_tagged(cyl, tmp_path):
    from wrap3d.exp2.harness import run_exp2

    run_exp2(cyl, [3], tmp_path, options=["gt_mesh", "dav2_rel_oracle_mesh", "depthpro_mesh"],
             mappings=["projection"], depth_fn=_fake_depth(cyl))
    clip_dir = tmp_path / "exp2" / cyl.id.replace("/", "__")
    runs = {}
    for f in clip_dir.glob("*/*/run.json"):
        doc = json.loads(f.read_text())
        assert doc["status"] == "complete"
        assert (f.parent / "metrics.json").is_file()
        runs[f.parents[1].name] = doc
    assert set(runs) == {f"{o}__projection__{m}" for o in
                         ("gt_mesh", "dav2_rel_oracle_mesh", "depthpro_mesh")
                         for m in ("aligned", "raw")}
    for m in ("aligned", "raw"):
        assert runs[f"gt_mesh__projection__{m}"]["controls_used"] == ["gt_mesh"]
        assert runs[f"dav2_rel_oracle_mesh__projection__{m}"]["controls_used"] == ["gt_depth"]
        assert runs[f"depthpro_mesh__projection__{m}"]["controls_used"] == []
        assert runs[f"gt_mesh__projection__{m}"]["control"] is True
    oracle = runs["dav2_rel_oracle_mesh__projection__aligned"]["geometry"]
    assert "oracle" in oracle["conversion"]
