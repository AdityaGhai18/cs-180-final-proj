import cv2
import numpy as np
import open3d as o3d
import pytest


def test_open3d_raycast_single_triangle():
    assert o3d.__version__ == "0.20.0"
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(
        np.array([[-1, -1, 2], [1, -1, 2], [0, 1, 2]], dtype=np.float32))
    mesh.triangle.indices = o3d.core.Tensor(np.array([[0, 1, 2]], dtype=np.uint32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    rays = o3d.core.Tensor([[0, 0, 0, 0, 0, 1]], dtype=o3d.core.Dtype.Float32)
    t_hit = scene.cast_rays(rays)["t_hit"].numpy()[0]
    assert t_hit == pytest.approx(2.0)


def test_cv2_version():
    assert cv2.__version__.startswith("5.1")
