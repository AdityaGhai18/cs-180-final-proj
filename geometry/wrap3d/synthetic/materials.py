"""Procedural materials and the replacement texture for synthetic scenes.

Materials are RGB uint8 square images that tile seamlessly (``lookup`` wraps
one tile = the whole image): every shape is drawn at the 9 wrap offsets.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from ..texture import checkerboard

log = logging.getLogger(__name__)

TEXTURES_DIR = Path(__file__).parents[3] / "data" / "textures"


def _wrapped(img: np.ndarray, draw) -> None:
    size = img.shape[0]
    for dy in (-size, 0, size):
        for dx in (-size, 0, size):
            draw(dx, dy)


def _color(rng) -> tuple[int, int, int]:
    return tuple(int(c) for c in rng.integers(0, 256, 3))


def _textured(rng: np.random.Generator, size: int) -> np.ndarray:
    img = np.empty((size, size, 3), np.uint8)
    img[:] = rng.integers(150, 236, 3)
    k = size / 1024
    for _ in range(70):  # coloured ellipses
        c = rng.uniform(0, size, 2)
        axes = rng.uniform(12, 70, 2) * k
        ang, col = float(rng.uniform(0, 180)), _color(rng)
        _wrapped(img, lambda dx, dy: cv2.ellipse(
            img, (int(c[0] + dx), int(c[1] + dy)), (int(axes[0]), int(axes[1])), ang, 0, 360,
            col, -1, cv2.LINE_AA))
    for _ in range(45):  # line strokes
        p = rng.uniform(0, size, 2)
        d = rng.uniform(-150, 150, 2) * k
        th, col = max(1, int(rng.integers(2, 9) * k)), _color(rng)
        _wrapped(img, lambda dx, dy: cv2.line(
            img, (int(p[0] + dx), int(p[1] + dy)), (int(p[0] + d[0] + dx), int(p[1] + d[1] + dy)),
            col, th, cv2.LINE_AA))
    for _ in range(45):  # corners: filled rectangles and triangles
        c = rng.uniform(0, size, 2)
        r = rng.uniform(10, 45, 2) * k
        col = _color(rng)
        if rng.random() < 0.5:
            pts = np.array([[-r[0], -r[1]], [r[0], -r[1]], [r[0], r[1]], [-r[0], r[1]]])
        else:
            pts = np.array([[-r[0], r[1]], [r[0], r[1]], [rng.uniform(-r[0], r[0]), -r[1]]])
        a = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        poly = pts @ R.T + c
        _wrapped(img, lambda dx, dy: cv2.fillPoly(
            img, [np.round(poly + [dx, dy]).astype(np.int32)], col, cv2.LINE_AA))
    return img


def _lowtexture(rng: np.random.Generator, size: int) -> np.ndarray:
    c0 = rng.uniform(90, 200, 3)
    c1 = rng.uniform(90, 200, 3)
    kx, ky = [(1, 0), (0, 1), (1, 1)][int(rng.integers(0, 3))]
    y, x = np.mgrid[0:size, 0:size] / size
    w = 0.5 - 0.5 * np.cos(2 * np.pi * (kx * x + ky * y))  # periodic, so it tiles
    img = c0 * (1 - w[..., None]) + c1 * w[..., None]
    img += rng.normal(0.0, 1.5, img.shape)  # faint noise
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def make_material(kind: str, seed: int, size: int = 1024) -> np.ndarray:
    """``textured``: seeded coloured ellipses, line strokes and corners.
    ``lowtexture``: a smooth two-colour gradient plus faint noise.
    ``checkerboard``: a seed-independent periodic black and white pattern."""
    if kind == "checkerboard":
        return checkerboard(size=size)
    rng = np.random.default_rng([int(seed), 101])
    if kind == "textured":
        return _textured(rng, size)
    if kind == "lowtexture":
        return _lowtexture(rng, size)
    raise ValueError(f"unknown material kind {kind!r}")


def make_background_material(seed: int, size: int = 1024) -> np.ndarray:
    """Textured, but lower contrast than the object material."""
    tex = make_material("textured", int(seed) + 1000, size).astype(np.float32)
    return np.rint(0.45 * tex + 0.25 * 255).astype(np.uint8)


def load_replacement(name: str) -> np.ndarray:
    """Replacement texture as RGB uint8. ``name`` is a file path or the stem of
    ``data/textures/procedural_<name>.png``; falls back to a generated texture."""
    path = Path(name)
    if not path.is_file():
        path = TEXTURES_DIR / f"procedural_{name}.png"
    img = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.is_file() else None
    if img is None:
        log.warning("replacement texture %r not found at %s; using a generated texture", name, path)
        return make_material("textured", 9999, 512)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
