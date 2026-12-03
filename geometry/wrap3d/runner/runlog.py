"""Run directories, provenance and JSON logging for runner output."""
from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import math
import platform
import secrets
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

RUNS_DIR = Path(__file__).parents[2] / "runs"
REPO_DIR = Path(__file__).parents[3]


def new_run_id() -> str:
    """``YYYYmmdd-HHMMSS-<6 hex>``."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def make_run_dir(out_root: Path, experiment: str, clip_id: str, method_name: str) -> Path:
    """``<out_root>/<experiment>/<clip_id with "/" -> "__">/<method_name>/<run_id>/``."""
    path = Path(out_root) / experiment / clip_id.replace("/", "__") / method_name / new_run_id()
    path.mkdir(parents=True, exist_ok=False)
    return path


def git_info(repo: Path = REPO_DIR) -> dict:
    """Commit hash and dirty flag of ``repo``; ``None`` for each if git cannot answer."""
    def run(*args):
        r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
        return r.stdout if r.returncode == 0 else None

    head = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"git_commit": head.strip() if head is not None else None,
            "git_dirty": bool(status.strip()) if status is not None else None}


def _dist_version(name: str) -> str | None:
    """Installed version of a distribution, without importing it; ``None`` if absent."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def package_versions() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "open3d": _dist_version("open3d"),
        "torch": _dist_version("torch"),
        "transformers": _dist_version("transformers"),
    }


def jsonable(obj, where: str = "value", *, max_array_size: int | None = None):
    """Convert to JSON-safe types: numpy scalars/arrays to Python, NaN/inf to ``None``.

    Raises TypeError naming ``where`` for anything else (no silent ``repr``).
    With a size limit, reject arrays before expanding them into Python lists.
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        if max_array_size is not None and obj.size > max_array_size:
            raise ValueError(f"{where}: ndarray has {obj.size} elements (limit {max_array_size}); "
                             "store large per-frame arrays in WrapOutput.aux")
        return jsonable(obj.tolist(), where, max_array_size=max_array_size)
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return jsonable({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}, where,
                        max_array_size=max_array_size)
    if isinstance(obj, dict):
        return {str(k): jsonable(v, f"{where}[{k!r}]", max_array_size=max_array_size)
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v, f"{where}[{i}]", max_array_size=max_array_size)
                for i, v in enumerate(obj)]
    raise TypeError(f"{where}: cannot log object of type {type(obj).__name__} as JSON")


def write_json(path: Path, obj, where: str | None = None) -> None:
    Path(path).write_text(json.dumps(jsonable(obj, where or Path(path).name), indent=2,
                                     allow_nan=False))


class JsonlWriter:
    """Append one JSON object per line, flushed per row so partial runs stay readable."""

    def __init__(self, path: Path):
        self._f = open(path, "w")

    def write(self, row: dict, *, max_array_size: int | None = None) -> None:
        data = jsonable(row, "per_frame row", max_array_size=max_array_size)
        self._f.write(json.dumps(data, allow_nan=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
