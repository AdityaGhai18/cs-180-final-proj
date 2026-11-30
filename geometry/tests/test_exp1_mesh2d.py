import json

import numpy as np

from wrap3d.methods.mesh2d import Mesh2DMethod, face_validity
from wrap3d.methods.raster2d import rasterize_2d, signed_areas
from wrap3d.runner import RunConfig, run_offline


def _grid_mesh():
    verts = np.array([[2, 2], [20, 3], [4, 22], [21, 24], [12, 12]], float)
    faces = np.array([[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]])
    return verts, faces


def test_rasterize_affine_attr_exact():
    verts, faces = _grid_mesh()
    attrs = np.stack([0.5 * verts[:, 0] - 0.25 * verts[:, 1] + 3.0,
                      -0.1 * verts[:, 0] + 0.7 * verts[:, 1]], axis=1)
    amap, tri = rasterize_2d(verts, faces, attrs, 30, 30)
    ys, xs = np.nonzero(tri >= 0)
    assert len(ys) > 200
    exp0 = 0.5 * xs - 0.25 * ys + 3.0
    exp1 = -0.1 * xs + 0.7 * ys
    assert np.abs(amap[ys, xs, 0] - exp0).max() < 1e-5
    assert np.abs(amap[ys, xs, 1] - exp1).max() < 1e-5
    assert np.isnan(amap[tri < 0]).all()


def test_rasterize_no_cross_triangle_bleed():
    # Two triangles sharing the edge x == y with constant, different attributes.
    verts = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    # per-triangle constants need duplicated vertices
    verts2 = verts[faces.ravel()]
    faces2 = np.arange(6).reshape(2, 3)
    attrs2 = np.repeat(np.array([[1.0], [2.0]]), 3, axis=0)
    amap, tri = rasterize_2d(verts2, faces2, attrs2, 11, 11)
    assert (tri >= 0).all()  # shared edge pixels belong to exactly one triangle
    assert set(np.unique(amap)) == {1.0, 2.0}
    assert np.array_equal(amap[..., 0], np.where(tri == 0, 1.0, 2.0))
    # a face marked not ok leaves its pixels empty
    ok = np.array([True, False])
    amap, tri = rasterize_2d(verts2, faces2, attrs2, 11, 11, face_ok=ok)
    assert (tri[tri >= 0] == 0).all() and np.isnan(amap[tri < 0]).all()
    assert (tri < 0).any()


def test_foldover_invalidates_face():
    verts, faces = _grid_mesh()
    now = verts.copy()
    now[4] = [2.0, 2.5]  # centre vertex pushed outside: faces around it flip
    alive = np.ones(5, bool)
    ok, n_fold = face_validity(verts, now, faces, alive)
    assert n_fold >= 1 and not ok.all()
    flipped = np.sign(signed_areas(now, faces)) != np.sign(signed_areas(verts, faces))
    assert np.array_equal(ok, ~flipped)
    ok, n_fold = face_validity(verts, verts, faces, alive)
    assert ok.all() and n_fold == 0
    alive[1] = False
    ok, _ = face_validity(verts, verts, faces, alive)
    assert np.array_equal(ok, [False, False, True, True])


def test_mesh2d_cylinder_turntable_runs(tiny_scene, tmp_path):
    clip = tiny_scene("cylinder", "turntable")
    cfg = RunConfig(experiment="test", mask_source="gt", landmark_source="synthetic",
                    write_videos=False)
    run_dir = run_offline(clip, Mesh2DMethod(), cfg, tmp_path)
    rows = [json.loads(l) for l in (run_dir / "per_frame.jsonl").read_text().splitlines()]
    cov = [r["coverage"] for r in rows]
    assert cov[0] > 0.3
    assert cov[-1] < cov[0]
    assert (run_dir / "metrics.json").exists()
