"""Reader of the image-to-3D pre-pass cache (Exp 10 Task X1).

An isolated environment (SAM 3D Objects) runs once per (clip, mask source) and writes
``<CACHE_ROOT_IMG3D>/<model>/<clip id "/" -> "__">/<mask source>/``:

- ``mesh.npz``: ``vertices (V,3) float32``, ``faces (F,3) int32``, in the model's own frame;
- ``meta.json``: model, versions, seed, ``build_ms``, ``pose_available``, ``finished_at`` (ISO time);
- ``pose.json`` (optional): ``R (3,3)``, ``t (3)``, ``s`` and a ``convention`` string, model -> camera;
- ``error.json`` (a failed attempt): ``error`` text and ``at`` (ISO time).

``load_prediction`` returns a ``Prediction`` or a ``BuildFailure``. A method that gets a
``BuildFailure`` reports "failed (build)" and loses every frame; there is no fallback and nothing
is repaired. ``BuildFailure.reason`` is always exactly ``"failed (build)"``; ``detail["cause"]``
says why: ``missing_cache``, ``error_json``, ``unreadable_cache``, ``empty_mesh``,
``nonfinite_mesh``, ``bad_mesh``, ``bad_pose`` (also carries ``detail["reason"]``) or
``pose_missing`` (``meta.json`` says ``pose_available: true`` but there is no ``pose.json``).

``error.json`` beside a complete cache (``mesh.npz`` and ``meta.json``): the cache wins only when
``meta.json``'s ``finished_at`` is later than ``error.json``'s ``at`` (a rerun that succeeded after
an earlier failure). Otherwise, including when either timestamp is missing or unreadable, the
result is a ``BuildFailure`` with cause ``error_json`` (the failed attempt is the latest news).

Meshes above ``max_faces`` are decimated (Open3D quadric) to at most ``max_faces`` faces;
``n_faces_raw`` keeps the cache's count. The reader reads only the model's cache: no ground truth.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .mesh import Mesh
from .prepass import CACHE_ROOT

CACHE_ROOT_IMG3D = CACHE_ROOT / "img3d"
PREDICTED_MAX_FACES = 50_000
FAILED_BUILD = "failed (build)"
_ROT_TOL = 1e-3


@dataclass
class Prediction:
    mesh: Mesh
    pose: np.ndarray | None          # 4x4 similarity model -> camera, or None
    pose_convention: str | None
    meta: dict
    n_faces_raw: int
    decimated: bool


@dataclass
class BuildFailure:
    reason: str
    detail: dict = field(default_factory=dict)


def cache_dir(model: str, clip_id: str, mask_source: str, root: Path = CACHE_ROOT_IMG3D) -> Path:
    return Path(root) / model / clip_id.replace("/", "__") / mask_source


def _fail(cause: str, **detail) -> BuildFailure:
    return BuildFailure(FAILED_BUILD, {"cause": cause, **detail})


def _time(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        t = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _read_json(path: Path):
    return json.loads(path.read_text())


def _similarity(pose: dict) -> tuple[np.ndarray | None, str | None]:
    """``(T, None)`` or ``(None, why)``: T[:3,:3] = s R, T[:3,3] = t."""
    try:
        R = np.asarray(pose["R"], np.float64)
        t = np.asarray(pose["t"], np.float64)
        s = float(pose["s"])
    except (KeyError, TypeError, ValueError) as e:
        return None, f"pose.json needs numeric R, t and s ({type(e).__name__}: {e})"
    if R.shape != (3, 3) or t.shape != (3,):
        return None, f"R is {R.shape} and t is {t.shape}; expected (3, 3) and (3,)"
    if not (np.isfinite(R).all() and np.isfinite(t).all()):
        return None, "R or t is not finite"
    if not (np.isfinite(s) and s > 0):
        return None, f"scale s={s!r} is not finite and positive"
    if np.abs(R @ R.T - np.eye(3)).max() > _ROT_TOL:
        return None, "R is not orthonormal"
    if abs(np.linalg.det(R) - 1.0) > _ROT_TOL:
        return None, f"det(R)={np.linalg.det(R):.4f}, not +1 (a reflection or a bad matrix)"
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T, None


def _decimate(vertices: np.ndarray, faces: np.ndarray, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices.astype(np.float64)),
                                  o3d.utility.Vector3iVector(faces.astype(np.int32)))
    m = m.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices), np.asarray(m.triangles)


def load_prediction(model: str, clip_id: str, mask_source: str, root: Path = CACHE_ROOT_IMG3D,
                    max_faces: int = PREDICTED_MAX_FACES) -> Prediction | BuildFailure:
    d = cache_dir(model, clip_id, mask_source, root)
    mesh_path, meta_path, pose_path, err_path = (d / n for n in
                                                 ("mesh.npz", "meta.json", "pose.json", "error.json"))
    complete = mesh_path.is_file() and meta_path.is_file()
    meta: dict = {}
    if complete:
        try:
            meta = _read_json(meta_path)
            if not isinstance(meta, dict):
                raise ValueError("meta.json is not an object")
        except (OSError, ValueError) as e:
            return _fail("unreadable_cache", file="meta.json", error=f"{type(e).__name__}: {e}")
    if err_path.is_file():
        try:
            err = _read_json(err_path)
        except (OSError, ValueError) as e:
            err = {"error": f"unreadable error.json ({type(e).__name__}: {e})"}
        if not isinstance(err, dict):
            err = {"error": str(err)}
        t_err, t_done = _time(err.get("at")), _time(meta.get("finished_at"))
        if not (complete and t_err is not None and t_done is not None and t_done > t_err):
            return _fail("error_json", error=err.get("error"), error_json=err, dir=str(d))
    elif not complete:
        return _fail("missing_cache", dir=str(d))

    try:
        with np.load(mesh_path) as z:
            vertices, faces = np.asarray(z["vertices"]), np.asarray(z["faces"])
    except Exception as e:  # noqa: BLE001 - any unreadable file is a build failure with a cause
        return _fail("unreadable_cache", file="mesh.npz", error=f"{type(e).__name__}: {e}")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        return _fail("bad_mesh", vertices=list(vertices.shape), faces=list(faces.shape))
    if len(vertices) == 0 or len(faces) == 0:
        return _fail("empty_mesh", n_vertices=len(vertices), n_faces=len(faces))
    if not np.isfinite(vertices).all():
        return _fail("nonfinite_mesh", n_nonfinite=int((~np.isfinite(vertices)).sum()))
    if not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(vertices):
        return _fail("bad_mesh", reason="face index outside the vertex array")

    pose, convention = None, None
    if pose_path.is_file():
        try:
            pj = _read_json(pose_path)
            if not isinstance(pj, dict):
                raise ValueError("pose.json is not an object")
        except (OSError, ValueError) as e:
            return _fail("bad_pose", reason=f"unreadable pose.json: {type(e).__name__}: {e}")
        pose, why = _similarity(pj)
        if pose is None:
            return _fail("bad_pose", reason=why)
        conv = pj.get("convention")
        convention = conv if isinstance(conv, str) else None
    elif meta.get("pose_available") is True:
        return _fail("pose_missing", reason="meta.json says pose_available but there is no pose.json",
                     dir=str(d))

    n_raw = len(faces)
    decimated = n_raw > max_faces
    if decimated:
        try:
            vertices, faces = _decimate(vertices, faces, max_faces)
        except Exception as e:  # noqa: BLE001
            return _fail("bad_mesh", reason=f"decimation failed: {type(e).__name__}: {e}")
        if len(faces) == 0 or len(faces) > max_faces or not np.isfinite(vertices).all():
            return _fail("bad_mesh", reason=f"decimation left {len(faces)} faces")
    return Prediction(Mesh(vertices, faces), pose, convention, meta, n_raw, decimated)
