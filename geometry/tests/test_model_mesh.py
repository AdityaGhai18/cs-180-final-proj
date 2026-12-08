import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wrap3d import mesh as meshes
from wrap3d.camera import Intrinsics, invert_pose, transform
from wrap3d.data.synthetic import PngSequence, load_synthetic
from wrap3d.depth import MODEL_IDS, DepthResult
from wrap3d.groundtruth.mesh_projection import REL_TOL, depth_test
from wrap3d.methods import pnp
from wrap3d.methods.base import validate_output
from wrap3d.render import Open3DRaycastRenderer
from wrap3d.runner import RunConfig, run_offline
from wrap3d.runner.offline import build_init
from wrap3d.synthetic.generate import object_mesh
from wrap3d.texture import Placement


@pytest.fixture(scope="module")
def r20_clip():
    path = Path(__file__).parents[1] / "data" / "synthetic" / "cylinder_turntable_seed0"
    if not (path / "scene.json").exists():
        pytest.skip("catalog clip data/synthetic/cylinder_turntable_seed0 not generated")
    clip = load_synthetic(path)
    assert (clip.K.width, clip.K.height) == (640, 480)
    n = 30
    return replace(clip, frames=PngSequence(clip.frames.paths[:n]), timestamps=clip.timestamps[:n],
                   masks={k: PngSequence(v.paths[:n], "mask") for k, v in clip.masks.items()})


def _config(controls):
    return RunConfig(experiment="test", mask_source="gt", landmark_source="synthetic",
                     write_videos=False, controls=controls)


def test_uv_ref_attr_matches_projection(r20_clip):
    clip = r20_clip
    gt0 = clip.dense_gt.frame(0)
    placement = clip.dense_gt.placement
    source = meshes.mesh_from_depth(gt0.depth, gt0.visible, clip.K)
    mesh = meshes.attach_uv_ref(source, placement, clip.K)
    np.testing.assert_allclose(mesh.attributes["uv_ref"],
                               placement.uv_of_pixels(source.attributes["pixel"]), atol=1e-12)
    assert "uv_ref" not in source.attributes

    renderer = Open3DRaycastRenderer()
    frame0_from_obj = invert_pose(gt0.T_cam_obj)
    max_error = 0.0
    for t, mask in enumerate(clip.masks["gt"]):
        pose = clip.dense_gt.frame(t).T_cam_obj @ frame0_from_obj
        rendered = renderer.render(mesh, pose, clip.K, ["uv_ref"])
        hit = rendered.hit & mask
        uv = placement.uv_from_points(clip.K, rendered.obj_xyz[hit])
        errors = np.linalg.norm(rendered.attrs["uv_ref"][hit] - uv, axis=1)
        assert np.isfinite(errors).all(), f"non-finite UV error at frame {t}"
        max_error = max(max_error, errors.max())
    # Linear interpolation across 3D triangles differs from perspective projection.
    # R20 measured a maximum L2 error of 2.65e-5 tiles over about 1.10M masked hits.
    assert max_error < 4e-5


def test_with_vertices_keeps_uv_and_new_uid():
    vertices = np.array([[0, 0, 1], [3, 0, 1], [0, 4, 1]])
    mesh = meshes.Mesh(vertices, [[0, 1, 2]], {"uv_ref": np.array([[0, 0], [1, 0], [0, 1]])})
    moved = mesh.with_vertices(vertices + [0, 1, 1])
    assert moved.uid != mesh.uid
    np.testing.assert_array_equal(moved.vertices, [[0, 1, 2], [3, 1, 2], [0, 5, 2]])
    np.testing.assert_array_equal(mesh.vertices, vertices)
    np.testing.assert_array_equal(moved.faces, mesh.faces)
    np.testing.assert_array_equal(moved.attributes["uv_ref"], mesh.attributes["uv_ref"])
    K = Intrinsics.guess_hfov60(16, 12)
    retained = meshes.attach_uv_ref(moved, Placement((0, 0), 1), K)
    np.testing.assert_array_equal(retained.attributes["uv_ref"], mesh.attributes["uv_ref"])


def test_reference_diagonal_uses_the_mesh_extent():
    mesh = meshes.Mesh([[0, 0, 1], [3, 0, 1], [0, 4, 1]], [[0, 1, 2]])
    assert meshes.reference_diagonal(mesh) == 5


def test_fixed_surface_builder_matches_pnp_and_rescales_model_depth(tiny_scene):
    clip = tiny_scene("cylinder", "turntable")
    method = pnp.PnPMethod()
    init = build_init(clip, method, _config({}))
    depth0 = clip.dense_gt.frame(0).depth
    init.depth = DepthResult(depth=2 * depth0, kind="metric_Z", model_id=MODEL_IDS["depthpro"],
                             focal_px=2 * init.K.fx, device="cpu", ms=0.0)

    mesh = pnp.build_fixed_surface(init)
    assert len(mesh.vertices) > 0
    x, y = mesh.attributes["pixel"].astype(int).T
    np.testing.assert_array_equal(mesh.vertices[:, 2], depth0[y, x])
    np.testing.assert_allclose(mesh.attributes["uv_ref"],
                               init.placement.uv_of_pixels(mesh.attributes["pixel"]), atol=1e-12)
    method.initialize(init)
    np.testing.assert_array_equal(mesh.vertices, method._mesh.vertices)
    np.testing.assert_array_equal(mesh.faces, method._mesh.faces)


@pytest.mark.parametrize("mapping", ["projection", "triplanar"])
def test_pnp_render_validity_by_mapping(tiny_scene, mapping):
    clip = tiny_scene("cylinder", "turntable")
    gt0 = clip.dense_gt.frame(0)
    cylinder = object_mesh("cylinder")
    mesh = meshes.Mesh(transform(gt0.T_cam_obj, cylinder.vertices), cylinder.faces)
    renderer = Open3DRaycastRenderer()
    config = _config({"gt_mesh": mesh})
    kwargs = {} if mapping == "projection" else {"mapping": mapping}
    method = pnp.PnPMethod(depth_source="gt_mesh", renderer=renderer, **kwargs)
    init = build_init(clip, method, config)
    method.initialize(init)
    r0 = renderer.render(mesh, np.eye(4), init.K)
    depth0 = np.where(r0.hit & init.mask, r0.depth, np.nan)
    assert "uv_ref" in method._mesh.attributes and "uv_ref" not in mesh.attributes
    assert method.name == ("pnp" if mapping == "projection" else "pnp_tri")

    newly_visible = 0
    for t, mask in enumerate(clip.masks["gt"]):
        out = method.update(clip.frame(t), mask, float(t))
        assert not out.lost
        validate_output(out, mask)
        r = renderer.render(mesh, out.pose, init.K)
        hits = r.hit & mask & np.isfinite(r.normal_obj).all(axis=-1)
        _, _, visible0 = depth_test(init.K, r.obj_xyz[hits], depth0, REL_TOL)
        newly_visible += np.count_nonzero(~visible0)
        if mapping == "projection":
            valid = hits.copy()
            valid[hits] = visible0
            assert out.coord_kind == "uv"
            np.testing.assert_array_equal(out.valid, valid)
            expected_uv = init.placement.uv_from_points(init.K, r.obj_xyz[valid]).astype(np.float32)
            np.testing.assert_array_equal(out.uv[valid], expected_uv)
        else:
            assert out.coord_kind == "obj"
            np.testing.assert_array_equal(out.valid, hits)
            np.testing.assert_array_equal(out.obj_xyz[hits], r.obj_xyz[hits])
            np.testing.assert_array_equal(out.normals_obj[hits], r.normal_obj[hits])
            assert out.tile_world == np.linalg.norm(np.ptp(mesh.vertices, axis=0)) / 4
            np.testing.assert_array_equal(out.tile_origin, mesh.vertices.mean(axis=0))
            assert np.isnan(out.uv).all()
    assert newly_visible > 0


def test_pnp_triplanar_obj_coords(r20_clip, tmp_path):
    clip = r20_clip
    method = pnp.PnPMethod(depth_source="gt_depth", mapping="triplanar")
    config = _config({"gt_depth": clip.dense_gt.frame(0).depth})
    run_dir = run_offline(clip, method, config, out_root=tmp_path)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["lost_frac"] == 0.0
    assert metrics["slip"]["median"] < 0.02
    assert metrics["image_slip_px"] is None


def test_pnp_triplanar_keeps_object_output_through_permanent_loss(tiny_scene):
    class LostHookPnP(pnp.PnPMethod):
        def _on_lost(self, frame, mask, timestamp, diagnostics):
            out = super()._on_lost(frame, mask, timestamp, diagnostics)
            out.events.append(f"loss:{timestamp:g}")
            return out

    clip = tiny_scene("cylinder", "turntable")
    method = LostHookPnP(depth_source="gt_depth", mapping="triplanar")
    init = build_init(clip, method, _config({"gt_depth": clip.dense_gt.frame(0).depth}))
    method.initialize(init)
    good = method.update(init.frame, init.mask, 0.0)
    assert not good.lost and good.valid.any()
    origin0 = good.tile_origin.copy()
    good.tile_origin[:] = 0
    empty = np.zeros_like(init.mask)
    for t, mask in ((1, empty), (2, init.mask)):
        out = method.update(init.frame, mask, float(t))
        validate_output(out, mask)
        assert out.lost and not out.valid.any()
        assert out.coord_kind == "obj" and out.tile_world == good.tile_world
        np.testing.assert_array_equal(out.tile_origin, origin0)
        assert np.isnan(out.obj_xyz).all() and np.isnan(out.normals_obj).all()
        assert out.events == [f"loss:{t}"]


@pytest.mark.parametrize("empty_mask", [True, False])
def test_pnp_triplanar_empty_reference_starts_lost(tiny_scene, empty_mask):
    clip = tiny_scene("cylinder", "turntable")
    method = pnp.PnPMethod(depth_source="gt_depth", mapping="triplanar")
    depth = clip.dense_gt.frame(0).depth.copy()
    if not empty_mask:
        # Adjacent rows exceed the mesh's depth jump limit while LK still has depth.
        depth[::2] *= 2
    init = build_init(clip, method, _config({"gt_depth": depth}))
    if empty_mask:
        init = replace(init, mask=np.zeros_like(init.mask))
    method.initialize(init)
    assert method.init_info["mesh_faces"] == 0
    if not empty_mask:
        assert method.init_info["n_features"] > 20

    out = method.update(init.frame, init.mask, 0.0)
    validate_output(out, init.mask)
    assert out.coord_kind == "obj" and out.lost and not out.valid.any()
    assert out.diagnostics["triplanar_placement_fallback"]
    assert out.diagnostics["init"]["triplanar_placement_fallback"]
