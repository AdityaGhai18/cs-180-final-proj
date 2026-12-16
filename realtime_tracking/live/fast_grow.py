"""Fast surface growth for the live 3D wrap: new sides of the object get geometry and
texture within a few frames of coming into view.

Why the Exp 12 path (``coreml_exp12.RelativeDepthFit``) leaves new surface bare: a growth
job starts every 5 frames, renders the model again, aligns the update depth with ICP and
gates on its fitness (>= 0.6). On the turning car (car-roundabout, DA-V2 at Find) every
job scored 0.33-0.51, so nothing was ever added and coverage fell to 50%.

What this does instead (``FastGrowMethod``), every frame after PnP:

0. **(At Find) the camera's focal length** (``LiveFastGrow``): a given field of view, not Depth
   Pro's per-frame guess; all depth is rescaled to it. A wrong focal stretches the shape
   front-to-back, and the tracker then measures turns too small (see the README).

1. **Ask for depth only when there is something to add.** ``uncovered`` = mask pixels the
   model does not reach (slivers along the outline opened away). When it is >= 4% of the
   mask and the object has turned >= 6 degrees since the last request (or >= 15% is
   uncovered), the frame goes to the depth thread (``depth_service.AsyncDepth``) together with
   a snapshot of that frame's pose and rendered model depth. Tracking never waits for it.
2. **Stitch the new depth onto the model at the seam.** When the depth comes back (~0.1 s
   with DepthPro2-S), fit ``z_model ~ a * z_new + b`` on model pixels within
   ``SEAM_BAND_PX`` of the new region (trimmed least squares: a monocular depth map's
   scale and shift are free per frame), then spread the remaining residual from the seam
   into the new region with a normalized Gaussian, so the new piece meets the old surface
   without a step. No ICP and no fitness gate: PnP owns the pose, and the fit's own
   residual is the check (``MAX_FIT_RES_FRAC`` of the model's size).
3. **Mesh the new pixels and merge.** The new region (dilated 2 px under the old surface
   so there is no crack) is meshed at stride 2 in camera coordinates and moved into object
   coordinates with the snapshot pose. Texture is triplanar in object coordinates, so the
   new piece is textured as soon as it exists, continuous with the old one.
4. **Fill the thin gaps for display.** Pixels within ``FILL_PX`` of the model (the outline
   ring, and the new region in the ~0.1-0.2 s before its mesh lands) get object
   coordinates extrapolated to first order from the nearest model pixel.
5. **Wrap the texture along the surface** (``surface_uv``): every vertex has 2D coordinates
   measured along the surface (the first surface flattened conformally; each grown piece
   flattened the same way and placed on the old coordinates where they overlap), so the
   pattern follows the object's shape instead of being projected through it. Growth skips
   surface seen nearly edge-on (``GROW_MIN_COS``): it just came round the outline and its
   depth is the worst; it is added a few frames later, facing the camera more.
6. **Draw the texture cleanly** (``live_texture``): mipmaps, and the edge-on rim of the
   depth skirt redrawn by the gap fill; on the GPU with the GL renderer.

With the GPU renderer (``wrap3d.gl.GLRenderer``) a merge is one buffer upload; with
Open3D the ray-casting scene is rebuilt (tens of ms per merge at 100k+ faces).
"""
from __future__ import annotations

import dataclasses
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from wrap3d.camera import Intrinsics, invert_pose, rotation_angle_deg, transform
from wrap3d.depth import DepthResult, match_depth_to_K
from wrap3d.mesh import Mesh, mesh_from_depth
from wrap3d.methods.base import InitData, WrapOutput
from wrap3d.methods.memory import MemoryMethod, _keyframe_from_render
from wrap3d.methods.pnp import PnPMethod, build_fixed_surface
from wrap3d.texture import Placement, triplanar

from live_texture import GLTriplanar, MipTexture, edge_on_outline, smooth_normals, triplanar_layer
from flow_atlas import FlowAtlas, facing_trust
from surface_uv import face_uv, fade_from_seam, fit_rigid_2d, grid_uv, pixel_uv, rescale_to_area

GROW_MIN_FRAC = 0.04        # launch a depth request when this share of the mask is uncovered
GROW_MIN_PX = 150           # ... and at least this many pixels
GROW_MIN_TURN_DEG = 6.0     # ... and the object turned this much since the last request (new surface
                            # only comes into view by turning; a still object kept adding specks at the
                            # outline, and a turning one a sliver every 2 frames: 40 pieces, and their
                            # seams, on a mug in 12 s) ...
GROW_BIG_FRAC = 0.15        # ... unless this much is uncovered (a jump, a re-found pose)
GROW_MIN_INTERVAL_S = 0.12  # at most ~8 requests a second (the depth model shares the GPU)
EDGE_ERODE_PX = 2           # mask-edge pixels mix object and background depth: not meshed
SLIVER_OPEN_PX = 2          # uncovered strips thinner than ~2x this are left to the gap fill
MIN_COMPONENT_PX = 60
SEAM_BAND_PX = 40           # model pixels this close to the new region drive the depth fit
SEAM_SIGMA_PX = 12.0        # spread of the seam residual into the new region
SEAM_DILATE_PX = 2          # new pieces overlap the old surface by this much
FIT_MIN_PX = 150
FIT_MAX_SAMPLES = 20_000
SCALE_RANGE = (0.25, 4.0)   # reject a depth map whose scale against the model is outside this
MAX_FIT_RES_FRAC = 0.25     # ... or whose fit residual on the seam band (median) exceeds this x size
DEPTH_BAND_FRAC = 0.35      # new pixels must lie within the model's depth range +- this x size
GROW_STRIDE = 2
GROW_MIN_COS = 0.3          # grow only surface facing the camera within ~72 degrees
GROW_BACKOFF_S = 0.4        # after a request found only edge-on surface, wait this long
MAX_MODEL_FACES = 600_000
FILL_PX = 12
FILL_MAX_STEP_FRAC = 0.05   # cap on how far the gap fill extrapolates (x model size)
KEYFRAME_MIN_DEG = 10.0     # a new relocalization keyframe when the view turned this much,
KEYFRAME_IDLE_S = 1.0       # ... or this long since the last one and it turned >= KEYFRAME_IDLE_DEG
KEYFRAME_IDLE_DEG = 4.0
REANCHOR_AFTER_S = 0.3      # lost this long with the object still in view: rebuild the shell here (the
                            # texture carries through a rebuild, so sooner is better: less is carried
                            # on flow alone; each rebuild pauses ~250 ms for depth)
REANCHOR_MIN_PX = 400
SMOOTH_SIGMA_PX = 2.0       # depth smoothing inside the mask before meshing (per-pixel depth
                            # noise becomes face-normal noise, which streaks the triplanar blend)
PIECE_SEAM_FRAC = 0.05      # a grown piece's seam mismatch fades out over this x model size
DEFAULT_HFOV_DEG = 60.0     # camera's horizontal field of view when not told (a typical laptop webcam)
TILE_REPEATS = 3            # texture tiles across the object's robust size (fewer = bigger pattern)
LOGO_REPEATS = 3.6          # a single image (logo, photo): one copy, about 45% of the object's width, centred


def fit_affine(src: np.ndarray, dst: np.ndarray, iters: int = 4, trim: float = 0.8,
               max_samples: int = FIT_MAX_SAMPLES, seed: int = 0) -> tuple[float, float, float]:
    """Trimmed least squares ``dst ~ a * src + b``: (a, b, median |residual|)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if len(src) > max_samples:
        idx = np.random.default_rng(seed).choice(len(src), max_samples, replace=False)
        src, dst = src[idx], dst[idx]
    keep = np.ones(len(src), bool)
    a, b = 1.0, 0.0
    for _ in range(iters):
        A = np.column_stack([src[keep], np.ones(int(keep.sum()))])
        a, b = np.linalg.lstsq(A, dst[keep], rcond=None)[0]
        r = np.abs(a * src + b - dst)
        keep = r <= np.quantile(r, trim)
    return float(a), float(b), float(np.median(np.abs(a * src + b - dst)))


OBJECT_CROP = 2.5   # depth runs on a square crop this many times the object's size, zoomed in ...
CROP_PX = 512       # ... to this many pixels. A small object (a mug 70 px across) is too small in
                    # the whole frame for the depth model to see its shape: on the full frame a mug
                    # came out as a tilted board, once 2x too far; zoomed in, round and consistent.
                    # A tighter crop (1.5x) loses the surroundings the model judges depth from.


def object_crop(frame: np.ndarray, mask: np.ndarray, zoom: float = OBJECT_CROP, out: int = CROP_PX):
    """(crop image, 2x3 affine taking frame pixels to crop pixels, scale), or None when the
    object is already big in the frame (nothing to gain)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    side = max(np.ptp(ys), np.ptp(xs), 1) * zoom
    if side >= 0.8 * max(frame.shape[:2]):
        return None
    sc = out / side
    x0 = (xs.min() + xs.max()) / 2 - side / 2
    y0 = (ys.min() + ys.max()) / 2 - side / 2
    A = np.float32([[sc, 0, -x0 * sc], [0, sc, -y0 * sc]])
    img = cv2.warpAffine(frame, A, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return img, A, float(sc)


def uncrop_depth(res: DepthResult, A: np.ndarray, sc: float, K: Intrinsics) -> DepthResult:
    """Depth predicted on an ``object_crop`` as full-frame depth for ``K`` (NaN outside the
    crop). The crop is the same camera zoomed in: focal K.fx * sc."""
    h, w = np.asarray(res.depth).shape[:2]
    Kc = Intrinsics(K.fx * sc, K.fy * sc, K.cx * sc + float(A[0, 2]), K.cy * sc + float(A[1, 2]), w, h,
                    source=K.source)
    d = match_depth_to_K(res, Kc)
    z = cv2.warpAffine(np.asarray(d.depth, np.float32), A, (K.width, K.height),
                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=float("nan"))
    return dataclasses.replace(d, depth=z, focal_px=float(K.fx), note=d.note + f"; object crop x{sc:.2f}")


def smooth_depth(z: np.ndarray, mask: np.ndarray, sigma: float = SMOOTH_SIGMA_PX) -> np.ndarray:
    """Gaussian smoothing of ``z`` that only averages finite pixels inside ``mask``."""
    ok = mask & np.isfinite(z) & (z > 0)
    if sigma <= 0 or not ok.any():
        return z
    num = cv2.GaussianBlur(np.where(ok, z, 0).astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, num / den, np.nan).astype(np.float32)


def fit_scale(z_new: np.ndarray, z_model: np.ndarray, near: np.ndarray, overlap: np.ndarray
              ) -> tuple[float, float, float]:
    """Map new depth onto the model's depth: ``z_model ~ a * z_new + b``. Returns
    (a, b, median |residual| on ``near``).

    Two candidates, the one with the smaller residual on the seam band ``near`` wins:
    - scale only, ``a = median(z_model / z_new)`` on ``near``: always well conditioned
      (DepthPro2's metric scale drifts from frame to frame with its focal estimate, so a
      scale is always needed; a shift mostly is not);
    - scale and shift, trimmed least squares on the whole ``overlap`` (a seam band alone
      spans too little depth to fix a slope: on the turning car its slope came out
      negative), kept only if its scale is within 2x of the ratio's.
    The seam correction in ``stitch_depth`` removes what is left at the seam.
    """
    zn, zm = z_new[near].astype(np.float64), z_model[near].astype(np.float64)
    a0 = float(np.median(zm / zn))
    best = (a0, 0.0, float(np.median(np.abs(a0 * zn - zm))))
    if overlap.sum() >= FIT_MIN_PX:
        a1, b1, _ = fit_affine(z_new[overlap], z_model[overlap])
        if np.isfinite(a1) and 0.5 * a0 <= a1 <= 2 * a0:
            r1 = float(np.median(np.abs(a1 * zn + b1 - zm)))
            if r1 < best[2]:
                best = (a1, b1, r1)
    return best


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def uncovered_region(mask: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Mask pixels the model misses, minus the outline ring, thin strips and specks."""
    m = cv2.erode(mask.astype(np.uint8), _disk(EDGE_ERODE_PX))
    unc = (m > 0) & ~covered
    if not unc.any():
        return unc
    unc = cv2.morphologyEx(unc.astype(np.uint8), cv2.MORPH_OPEN, _disk(SLIVER_OPEN_PX))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(unc, connectivity=8)
    if n <= 1:
        return unc.astype(bool)
    big = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= MIN_COMPONENT_PX)
    big = big[big > 0]
    return np.isin(lab, big)


def wants_growth(uncovered_px: int, mask_px: int, turned_deg: float | None) -> bool:
    """Is enough of the object uncovered, and has it turned enough since the last depth request
    (``turned_deg`` None: no request yet), to be worth asking depth for a new piece?"""
    if uncovered_px < GROW_MIN_PX or uncovered_px < GROW_MIN_FRAC * mask_px:
        return False
    return turned_deg is None or turned_deg >= GROW_MIN_TURN_DEG or uncovered_px >= GROW_BIG_FRAC * mask_px


def stitch_depth(z_new: np.ndarray, z_model: np.ndarray, hit: np.ndarray, mask: np.ndarray,
                 size: float) -> tuple[np.ndarray | None, np.ndarray, dict]:
    """Align a new depth map to the model at the seam.

    ``z_model``/``hit``: the model rendered at the new frame's pose. Returns
    ``(z, region, info)``: the aligned depth (None if rejected) and the pixels to mesh.
    """
    info: dict = {}
    hit = hit & np.isfinite(z_model)
    unc = uncovered_region(mask, hit)
    info["uncovered_px"] = int(unc.sum())
    if not unc.any():
        info["skip"] = "nothing new"
        return None, unc, info
    z_new = smooth_depth(z_new, mask)
    ok_new = np.isfinite(z_new) & (z_new > 0)
    inner = cv2.erode((hit & mask).astype(np.uint8), _disk(EDGE_ERODE_PX)) > 0
    overlap = inner & ok_new
    dist = cv2.distanceTransform((~unc).astype(np.uint8), cv2.DIST_L2, 3)
    near = overlap & (dist <= SEAM_BAND_PX)
    if near.sum() < FIT_MIN_PX:
        near = overlap
    info["fit_px"] = int(near.sum())
    if near.sum() < FIT_MIN_PX:
        info["skip"] = "too little overlap"
        return None, unc, info
    a, b, res = fit_scale(z_new, z_model, near, overlap)
    info.update(fit_a=a, fit_b=b, fit_res_frac=res / size)
    if not (np.isfinite(a) and SCALE_RANGE[0] <= a <= SCALE_RANGE[1] and res <= MAX_FIT_RES_FRAC * size):
        info["skip"] = "fit"
        return None, unc, info
    with np.errstate(invalid="ignore"):
        z = (a * z_new + b).astype(np.float32)
    # seam: spread the leftover residual at the model's edge into the new region
    w = near.astype(np.float32)
    r = np.where(near, z_model - z, 0).astype(np.float32)
    rb = cv2.GaussianBlur(r, (0, 0), SEAM_SIGMA_PX)
    wb = cv2.GaussianBlur(w, (0, 0), SEAM_SIGMA_PX)
    corr = rb / np.maximum(wb, 1e-6) * np.clip(wb / 0.15, 0.0, 1.0)
    z = z + corr
    region = (mask & cv2.dilate(unc.astype(np.uint8), _disk(SEAM_DILATE_PX)).astype(bool)
              & np.isfinite(z) & (z > 0))
    zr = z_model[hit & mask]
    lo = np.percentile(zr, 2) - DEPTH_BAND_FRAC * size
    hi = np.percentile(zr, 98) + DEPTH_BAND_FRAC * size
    with np.errstate(invalid="ignore"):
        region &= (z >= lo) & (z <= hi)
    info["region_px"] = int(region.sum())
    return z, region, info


def facing_cos(z: np.ndarray, K: Intrinsics, where: np.ndarray, blur_px: float = 1.5) -> np.ndarray:
    """|cos| of the angle between each pixel's viewing ray and the surface normal of depth
    ``z`` (from finite differences of the back-projected points); 0 outside ``where``."""
    out = np.zeros(z.shape, np.float32)
    if not where.any():
        return out
    rows, cols = np.flatnonzero(where.any(1)), np.flatnonzero(where.any(0))
    y0, y1 = max(rows[0] - 2, 0), min(rows[-1] + 3, z.shape[0])
    x0, x1 = max(cols[0] - 2, 0), min(cols[-1] + 3, z.shape[1])
    zc = np.nan_to_num(z[y0:y1, x0:x1].astype(np.float32))
    if blur_px > 0:
        zc = cv2.GaussianBlur(zc, (0, 0), blur_px)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    P = np.dstack([(xx - K.cx) / K.fx * zc, (yy - K.cy) / K.fy * zc, zc]).astype(np.float32)
    dx = cv2.Sobel(P, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(P, cv2.CV_32F, 0, 1, ksize=3)
    n = np.cross(dx, dy)
    c = np.abs((n * P).sum(-1)) / np.maximum(np.linalg.norm(n, axis=-1) * np.linalg.norm(P, axis=-1), 1e-12)
    out[y0:y1, x0:x1] = np.where(where[y0:y1, x0:x1], c, 0)
    return out


def new_surface_mesh(z: np.ndarray, region: np.ndarray, K: Intrinsics, pose: np.ndarray,
                     room: int, stride: int = GROW_STRIDE) -> Mesh | None:
    """Mesh ``region`` of camera depth ``z`` and move it into object coordinates."""
    while room > 1 and stride <= 8:
        cam = mesh_from_depth(z, region, K, erode_px=0, stride=stride)
        if len(cam.faces) <= room:
            if not len(cam.faces):
                return None
            v = transform(invert_pose(pose), cam.vertices)
            attrs = dict(cam.attributes)
            attrs["uv_ref"] = np.full((len(v), 2), np.nan)
            attrs["obj_ref"] = v.copy()
            return Mesh(v, cam.faces, attrs)
        stride += 1
    return None


def fill_gaps(obj: np.ndarray, nrm: np.ndarray | None, valid: np.ndarray, mask: np.ndarray,
              size: float, px: int = FILL_PX) -> np.ndarray:
    """Give mask pixels within ``px`` of a valid pixel first-order extrapolated coordinates
    ``obj`` (any number of channels; object or surface coordinates) and the nearest normal.
    Edits ``obj``/``nrm`` in place; returns the filled pixels."""
    gap = mask & ~valid
    if not gap.any() or not valid.any():
        return np.zeros_like(valid)
    H, W = valid.shape
    # the band around the gap is enough to search; crop to it for speed
    ys, xs = np.nonzero(gap)
    y0, y1 = max(ys.min() - px - 2, 0), min(ys.max() + px + 3, H)
    x0, x1 = max(xs.min() - px - 2, 0), min(xs.max() + px + 3, W)
    v = valid[y0:y1, x0:x1]
    if not v.any():
        return np.zeros_like(valid)
    dist, lab = cv2.distanceTransformWithLabels((~v).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    fill = gap[y0:y1, x0:x1] & (dist <= px)
    if not fill.any():
        return np.zeros_like(valid)
    vy, vx = np.nonzero(v)
    lut = np.zeros(int(lab.max()) + 1, np.int64)
    lut[lab[vy, vx]] = vy * (x1 - x0) + vx
    fy, fx = np.nonzero(fill)
    src = lut[lab[fy, fx]]
    sy, sx = src // (x1 - x0), src % (x1 - x0)
    o = obj[y0:y1, x0:x1]

    def grad(axis):  # one-sided where a neighbour is missing; 0 where both are
        fwd = np.roll(o, -1, axis) - o
        bwd = o - np.roll(o, 1, axis)
        g = np.where(np.isfinite(fwd), fwd, bwd)
        g = np.where(np.isfinite(g), g, 0.0)
        return g
    gx, gy = grad(1)[sy, sx], grad(0)[sy, sx]
    step = gx * (fx - sx)[:, None] + gy * (fy - sy)[:, None]
    cap = FILL_MAX_STEP_FRAC * size
    n = np.linalg.norm(step, axis=1, keepdims=True)
    step *= np.minimum(1.0, cap / np.maximum(n, 1e-12))
    o[fy, fx] = o[sy, sx] + step
    if nrm is not None:
        nr = nrm[y0:y1, x0:x1]
        nr[fy, fx] = nr[sy, sx]
    out = np.zeros_like(valid)
    out[y0:y1, x0:x1] = fill
    return out


class FastGrowMethod(MemoryMethod):
    """PnP + keyframe relocalization (Exp 5) with ``stitch_depth`` surface growth."""

    def __init__(self, depth, **pnp_kwargs):
        super().__init__("keyframes", schedule=None, depth_source="depthpro", **pnp_kwargs)
        self.name = "fastgrow"
        self.depth = depth
        self.stats = {"grow_requests": 0, "grows": 0, "grow_rejected": 0, "faces_added": 0}
        self._last_request = -1e9
        self._last_request_pose = None
        self.crop_depth = False  # LiveFastGrow turns on depth on a zoomed-in crop
        self._kf_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="keyframe")
        self._kf_jobs: list = []
        self._last_r = None

    def _model(self, init: InitData):
        z = np.asarray(init.depth.depth, np.float64)
        # (the first surface keeps its edge-on rim: without it the texture stops short of the
        # outline and loses the curve that makes it look wrapped)
        return build_fixed_surface(init, depth=z), z, {"depth_source": init.depth.model_id}

    def initialize(self, init: InitData) -> None:
        super().initialize(init)
        v = np.asarray(self._mesh.vertices, float)
        if len(self._mesh.faces) < 20:
            raise ValueError("too little of the object has depth to build a surface")
        lo, hi = np.percentile(v, 1, axis=0), np.percentile(v, 99, axis=0)
        self.size = max(float(np.linalg.norm(hi - lo)), 1e-3)
        self._kf_pose = np.eye(4)
        self._kf_time = time.perf_counter()
        # texture placement from the robust extent: the bounding box is inflated by a few
        # background-depth vertices along the outline, which makes the tiles far too big
        self._tile_origin = np.median(v, axis=0)
        self._tile_world = self.size / getattr(self, "tile_repeats", TILE_REPEATS)
        # surface coordinates (``surface_uv``): the frame-0 surface flattened, one unit = one
        # unit of length along the surface; x, y of frame 0 fix its rotation and position
        t0 = time.perf_counter()
        m = self._mesh
        uv = grid_uv(v, m.faces, m.attributes["pixel"], v[:, :2])
        uv = rescale_to_area(uv, v, m.faces, center=np.median(v[:, :2], axis=0))
        m.attributes["wrap_uv"] = uv
        self._uv_origin = np.array([*np.median(uv, axis=0), 0.0])
        self.stats["uv_init_ms"] = round((time.perf_counter() - t0) * 1e3)

    def _render_output(self, r, mask, T, diag) -> WrapOutput:
        self._last_r = r
        out = PnPMethod._render_output(self, r, mask, T, diag)  # no secondary uv: unused live
        fuv = self._face_uvs()
        if fuv is not None:
            out.aux["wrap_uv"] = pixel_uv(fuv, r.tri_id, r.bary, out.valid)
        return out

    def _face_uvs(self):
        """Per-face corner surface coordinates of the current mesh (rebuilt when it changes)."""
        m = self._mesh
        if "wrap_uv" not in m.attributes:
            return None
        if getattr(self, "_fuv_mesh", None) is not m:
            self._fuv, self._fuv_mesh = face_uv(m.attributes["wrap_uv"], m.faces), m
        return self._fuv

    def _piece_uv(self, ext: Mesh, uv_model: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """Surface coordinates of a new piece. Flattened on its own like the first surface
        (conformal, from the view that saw it, one unit = one unit of surface), then placed on
        the old surface's coordinates by the rotation + shift that best matches them on the
        vertices the two share (the piece overlaps the old surface by 2 px), and the leftover
        mismatch faded out from the seam. (Solving the piece with the seam pinned extends a
        conformal map from a thin strip, which is unstable: the texture blew up away from it.)"""
        px = np.rint(ext.attributes["pixel"]).astype(int)
        H, W = uv_model.shape[:2]
        inside = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        on_old = np.zeros(len(px), bool)
        on_old[inside] = np.isfinite(uv_model[px[inside, 1], px[inside, 0]]).all(-1)
        anchors = np.flatnonzero(on_old)
        anchor_uv = uv_model[px[anchors, 1], px[anchors, 0]].astype(np.float64)
        cam = transform(pose, ext.vertices)
        uv = grid_uv(ext.vertices, ext.faces, ext.attributes["pixel"], cam[:, :2])
        uv = rescale_to_area(uv, ext.vertices, ext.faces)
        if len(anchors) >= 3:
            R, t = fit_rigid_2d(uv[anchors], anchor_uv)
            uv = uv @ R.T + t
            uv += fade_from_seam(anchor_uv - uv[anchors], ext.vertices[anchors], ext.vertices,
                                 PIECE_SEAM_FRAC * self.size)
        else:  # touches nothing: keep its shape, centred where the old surface's trend puts it
            old_v, old_uv = self._mesh.vertices, self._mesh.attributes["wrap_uv"]
            ok = np.isfinite(old_uv).all(1)
            A = np.column_stack([old_v[ok], np.ones(ok.sum())])
            coef, *_ = np.linalg.lstsq(A, old_uv[ok], rcond=None)
            c = np.append(ext.vertices.mean(0), 1.0) @ coef
            uv += c - uv.mean(0)
        return uv

    # --- growth -------------------------------------------------------------------

    def _integrate(self, index: int, out: WrapOutput) -> bool:
        changed = False
        for key, res, ms in self.depth.poll():
            if not isinstance(key, dict) or key.get("owner") is not self:
                continue  # requested before the last Find (another model): stale
            if isinstance(res, BaseException):
                out.events.append(f"depth_error:{type(res).__name__}")
                continue
            t0 = time.perf_counter()
            if key.get("crop") is not None:
                z_new = np.asarray(uncrop_depth(res, *key["crop"], self._K).depth, np.float32)
            else:
                z_new = np.asarray(match_depth_to_K(res, self._K).depth, np.float32)
            z, region, info = stitch_depth(z_new, key["z_model"], key["hit"], key["mask"], self.size)
            ext = None
            if z is not None and region.any():
                # surface seen nearly edge-on (it just came round the outline) has the worst
                # depth: leave it to a later frame, when it faces the camera more
                facing = facing_cos(z, self._K, region) >= GROW_MIN_COS
                info["oblique_px"] = int((region & ~facing).sum())
                region = region & facing
                if region.sum() < MIN_COMPONENT_PX:
                    region[:] = False
                    info["skip"] = "edge-on"
                    self._last_request = time.perf_counter() + GROW_BACKOFF_S - GROW_MIN_INTERVAL_S
            if z is not None and region.any():
                room = MAX_MODEL_FACES - len(self._mesh.faces)
                ext = new_surface_mesh(z, region, self._K, key["pose"], room)
            if ext is not None and "wrap_uv" in self._mesh.attributes:
                t1 = time.perf_counter()
                ext.attributes["wrap_uv"] = self._piece_uv(ext, key["uv_model"], key["pose"])
                self.stats["last_uv_ms"] = round((time.perf_counter() - t1) * 1e3)
            if ext is not None:
                self._mesh = Mesh.merged([self._mesh, ext])
                self.stats["grows"] += 1
                self.stats["faces_added"] += len(ext.faces)
                out.events.append(f"surface_extended:{len(ext.faces)}")
                changed = True
            else:
                self.stats["grow_rejected"] += 1
            self.stats.update(last_depth_ms=round(ms), last_stitch_ms=round((time.perf_counter() - t0) * 1e3),
                              last_grow_age_frames=index - key["index"],
                              last_grow=info.get("skip", "ok"),
                              last_fit_res=round(float(info.get("fit_res_frac", float("nan"))), 4),
                              last_fit_a=round(float(info.get("fit_a", float("nan"))), 3),
                              last_fit_px=info.get("fit_px", 0))
        for fut in [f for f in self._kf_jobs if f.done()]:
            self._kf_jobs.remove(fut)
            kf = fut.result() if fut.exception() is None else None
            if kf is not None and len(kf.points_obj) >= 4:
                self.keyframes.add(kf)
                out.events.append("keyframe_added")
        return changed

    def _maybe_keyframe(self, index: int, frame: np.ndarray, mask: np.ndarray, out: WrapOutput) -> None:
        """A relocalization keyframe (SIFT, in the background) once the view has turned enough.

        PnP loses a turning object when its tracks die; relocalization can only come back
        through a stored view of the side now facing the camera, so views are kept often
        (the store keeps the 8 most diverse)."""
        if self._kf_jobs or self._last_r is None or out.pose is None:
            return
        if float(out.diagnostics.get("inlier_ratio", 0.0) or 0.0) < 0.5:
            return  # only from confidently tracked frames
        deg = rotation_angle_deg(out.pose[:3, :3] @ self._kf_pose[:3, :3].T)
        idle = time.perf_counter() - self._kf_time
        if deg < KEYFRAME_MIN_DEG and not (idle >= KEYFRAME_IDLE_S and deg >= KEYFRAME_IDLE_DEG):
            return
        self._kf_pose, self._kf_time = np.asarray(out.pose, float).copy(), time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        self.stats["keyframes"] = self.stats.get("keyframes", 0) + 1
        self._kf_jobs.append(self._kf_pool.submit(
            _keyframe_from_render, index, self._kf_pose, gray, mask.copy(), self._last_r))

    def _maybe_request(self, index: int, frame: np.ndarray, mask: np.ndarray,
                       out: WrapOutput) -> None:
        r = self._last_r
        if r is None or out.lost or out.pose is None:
            return
        n = int(mask.sum())
        unc = uncovered_region(mask, out.valid)
        k = int(unc.sum())
        out.diagnostics["uncovered_frac"] = k / max(n, 1)
        turned = None
        if self._last_request_pose is not None:
            turned = rotation_angle_deg(np.asarray(out.pose, float)[:3, :3] @ self._last_request_pose[:3, :3].T)
            out.diagnostics["turned_since_grow_deg"] = round(float(turned), 1)
        if not wants_growth(k, n, turned):
            return
        now = time.perf_counter()
        if now - self._last_request < GROW_MIN_INTERVAL_S or len(self._mesh.faces) >= MAX_MODEL_FACES:
            return
        key = {"owner": self, "index": index, "pose": np.asarray(out.pose, float).copy(), "mask": mask.copy(),
               "z_model": np.where(r.hit, r.depth, np.nan).astype(np.float32), "hit": r.hit.copy(),
               "frame": frame}
        if "wrap_uv" in self._mesh.attributes:
            key["uv_model"] = pixel_uv(self._face_uvs(), r.tri_id, r.bary, r.hit)
        crop = object_crop(frame, mask) if self.crop_depth else None
        key["crop"] = crop[1:] if crop else None
        if self.depth.submit(key, crop[0] if crop else frame):
            self._last_request = now
            self._last_request_pose = np.asarray(out.pose, float).copy()
            self.stats["grow_requests"] += 1

    def update(self, frame: np.ndarray, mask: np.ndarray, timestamp: float) -> WrapOutput:
        mask = np.asarray(mask, bool)
        out = super().update(frame, mask, timestamp)
        index = self._init.frame_index(timestamp)
        changed = self._integrate(index, out)
        if out.lost:
            return out
        if changed:
            events, diag = list(out.events), dict(out.diagnostics)
            r = self.renderer.render(self._mesh, out.pose, self._K)
            out = self._render_output(r, mask, out.pose, diag)
            out.events.extend(events)
        self._maybe_request(index, frame, mask, out)
        self._maybe_keyframe(index, frame, mask, out)
        return out

    def close(self) -> None:
        self._kf_pool.shutdown(wait=False, cancel_futures=True)


def _renderer():
    """The GPU rasterizer when moderngl and an OpenGL context are available, else Open3D."""
    try:
        from wrap3d.gl import GLRenderer
        r = GLRenderer()
        r._setup()
        return r
    except Exception as e:  # noqa: BLE001 - no GL here: fall back to the CPU ray caster
        print(f"GPU renderer unavailable ({type(e).__name__}: {e}); using Open3D", flush=True)
        from wrap3d.render import Open3DRaycastRenderer
        return Open3DRaycastRenderer()


class LiveFastGrow:
    """Same interface as ``exp5_live.LiveExp5``: ``start``, ``step`` -> RGBA layer, ``status``,
    ``timings``. ``depth`` is an ``AsyncDepth`` (metric depth + focal, e.g. DepthPro2-S)."""

    variant = "fastgrow"

    def __init__(self, depth, fill: bool = True, clean_texture: bool = True,
                 mapping: str = "surface", hfov_deg: float | None = DEFAULT_HFOV_DEG,
                 focal_px: float | None = None, atlas: bool = True, crop_depth: bool = True):
        self.depth = depth
        self.crop_depth = crop_depth  # depth on a zoomed-in crop around the object (``object_crop``)
        # ``flow_atlas``: coordinates carried by optical flow, pulled toward the model where it
        # is trustworthy (surface mapping only)
        self.atlas = FlowAtlas() if atlas else None
        # The camera's focal length, which turns depth into 3D. Depth Pro guesses one per
        # frame, but a wrong guess stretches the object front-to-back by guess/true (2x on
        # the synthetic clips), and a too-deep model makes every turn look smaller to the
        # tracker. So: ``focal_px`` when known, else ``hfov_deg``, else (None) Depth Pro's guess.
        self.focal_px, self.hfov_deg = focal_px, hfov_deg
        self.fill = fill
        # "surface": texture coordinates measured along the surface (``surface_uv``), so the
        # texture wraps around the object; "triplanar": object position seen along 3 axes
        self.mapping = mapping
        self.clean_texture = clean_texture  # live_texture: smooth normals, mipmaps, no edge-on rim
        # logo=True (the page sent a single image, not a repeating pattern): one centred copy,
        # transparent beyond its edges, instead of tiling; size applies from the next Find
        self.logo = False
        self._mip, self._mip_src = None, None
        self._gl_tex = None  # GLTriplanar once the GL renderer is up; False: NumPy layer
        self.lock = threading.Lock()
        self.renderer = None  # made on the first step, on the thread that steps (GL contexts are per thread)
        self.reset()

    def set_atlas(self, on: bool) -> None:
        """Turn the flow atlas on/off (takes effect on the next frame)."""
        if on and self.atlas is None:
            self.atlas = FlowAtlas()
        elif not on:
            self.atlas = None

    def reset(self, keep_atlas: bool = False):
        m = getattr(self, "method", None)
        if m is not None:
            m.close()
        self.status, self.method, self.started, self.timings = "off", None, None, {}
        if not keep_atlas:
            if getattr(self, "atlas", None) is not None:
                self.atlas.reset()
            self._size_tiles = float(TILE_REPEATS)  # the object's size in texture tiles (gap-fill cap)
        # the current model's surface coordinates -> the atlas's (texture tiles): set when a
        # rebuilt model is lined up with the coordinates carried through the rebuild
        self._uv_map = None
        self._realign = False
        self.indices: dict[float, int] = {}
        self.i = 0
        self.lost_since = None
        self.reanchored = 0

    def use_depth(self, name: str) -> None:
        """Kept for the page's depth menu: the depth model is chosen at server start."""
        del name

    def start(self, frame: np.ndarray, mask: np.ndarray, keep_atlas: bool = False) -> None:
        self.reset(keep_atlas)
        self.frame0, self.mask0 = frame.copy(), mask.copy()
        self.status, self.started = "building", time.time()

    def _reanchor(self, frame: np.ndarray, mask: np.ndarray) -> None:
        """Rebuild the shell from this frame. The texture restarts here instead of staying
        off for good; counters carry over. With the flow atlas on, the texture coordinates
        carry through: the new model's layout is lined up with them on its first frame."""
        keep = {k: v for k, v in self.timings.items() if k in ("lost_frames", "refound", "carried_frames", "realigned")}
        n = self.reanchored + 1
        atlas_live = self.atlas is not None and self.atlas.prev_uv is not None
        self.start(frame, mask, keep_atlas=atlas_live)
        self._init()
        self.status = "ready"
        self._realign = atlas_live
        self.reanchored = n
        self.timings.update(keep, reanchored=n)

    def _init(self) -> None:
        t0 = time.perf_counter()
        crop = object_crop(self.frame0, self.mask0) if self.crop_depth else None
        d: DepthResult = self.depth.predict(crop[0] if crop else self.frame0)
        h, w = self.mask0.shape
        guess = float(d.focal_px) if d.focal_px and np.isfinite(d.focal_px) and d.focal_px > 0 else None
        if guess and crop:
            guess /= crop[2]  # the crop is zoomed in: the model's focal guess for the whole frame
        if self.focal_px:
            focal, source = float(self.focal_px), "given"
        elif self.hfov_deg or guess is None:
            focal = float(w / 2 / np.tan(np.radians((self.hfov_deg or DEFAULT_HFOV_DEG) / 2)))
            source = f"{self.hfov_deg or DEFAULT_HFOV_DEG:g} deg view"
        else:
            focal, source = guess, d.model_id
        K = Intrinsics(focal, focal, (w - 1) / 2, (h - 1) / 2, w, h, source=source)
        # depth that assumes this focal (scales with it)
        d = uncrop_depth(d, crop[1], crop[2], K) if crop else match_depth_to_K(d, K)
        d = dataclasses.replace(d, depth=smooth_depth(np.asarray(d.depth, np.float32), self.mask0))
        if self.renderer is None:
            self.renderer = _renderer()
        self.method = FastGrowMethod(self.depth, renderer=self.renderer)
        self.method.crop_depth = self.crop_depth
        self.method.tile_repeats = LOGO_REPEATS if self.logo else TILE_REPEATS
        self.indices[0.0] = 0
        self.method.initialize(InitData(frame=self.frame0, mask=self.mask0, timestamp=0.0, K=K,
                                        placement=Placement.from_mask(self.mask0), depth=d,
                                        clip_id="camera", _frame_indices=self.indices))
        self.method.update(self.frame0, self.mask0, 0.0)
        self.timings.update(method="Fast grow", depth=d.model_id.split("/")[-1],
                            depth_ms=round(d.ms), init_ms=round((time.perf_counter() - t0) * 1e3),
                            renderer=type(self.renderer).__name__,
                            depth_zoom=round(crop[2] * w / CROP_PX, 1) if crop else 1.0,
                            fov=round(float(np.degrees(2 * np.arctan(w / 2 / focal))), 1),
                            fov_guess=round(float(np.degrees(2 * np.arctan(w / 2 / guess))), 1) if guess else None)

    def step(self, frame: np.ndarray, mask: np.ndarray, texture: np.ndarray | None):
        if self.status == "building":
            self._init()
            self.timings["ready_s"] = round(time.time() - self.started, 2)
            self.status = "ready"
        if self.status != "ready" or texture is None or not mask.any():
            if self.atlas is not None and self.status == "ready":
                self.atlas.reset()  # nothing to carry across a gap in the frames
            return None
        self.i += 1
        t = self.i / 30
        self.indices[t] = self.i
        if len(self.indices) > 200:
            for k in sorted(self.indices)[1:-100]:
                del self.indices[k]
        t0 = time.perf_counter()
        out = self.method.update(frame, mask, t)
        t1 = time.perf_counter()
        st = self.method.stats
        self.timings.update(faces=len(self.method._mesh.faces), extended=st["grows"],
                            grow_requests=st["grow_requests"], rejected=st["grow_rejected"],
                            **{k: v for k, v in st.items() if k.startswith("last_") or k == "uv_init_ms"})
        if out.lost or not out.valid.any():
            d = out.diagnostics
            self.timings["lost_frames"] = self.timings.get("lost_frames", 0) + 1
            layer = None
            if self.atlas is not None and self.mapping == "surface" and self.clean_texture:
                layer = self._carried_layer(frame, mask, texture)  # keep the texture on the image's motion
            else:
                self.timings["coverage"] = 0.0
            self.timings.update(lost_tracks=d.get("n_tracks"), lost_inliers=d.get("n_inliers"),
                                lost_reloc=(d.get("relocalization") or {}).get("reason"))
            now = time.perf_counter()
            self.lost_since = self.lost_since or now
            if now - self.lost_since >= REANCHOR_AFTER_S and mask.sum() >= REANCHOR_MIN_PX:
                self._reanchor(frame, mask)  # the object is in view but PnP can't place it: start over here
            return layer
        if "relocalized" in out.events:
            self.timings["refound"] = self.timings.get("refound", 0) + 1
        self.lost_since = None
        v = out.valid
        n_mask = max(int(mask.sum()), 1)
        self.timings["model_coverage"] = round(float((v & mask).sum()) / n_mask, 3)
        obj, nrm = out.obj_xyz, out.normals_obj
        if not self.clean_texture:
            if self.fill:
                obj, nrm = obj.copy(), nrm.copy()
                v = v | fill_gaps(obj, nrm, v, mask, self.method.size)
            self.timings["coverage"] = round(float((v & mask).sum()) / n_mask, 3)
            layer = _triplanar_layer(texture, obj, nrm, v, out.tile_origin, out.tile_world)
        else:
            nrm = smooth_normals(nrm, v)
            surface = self.mapping == "surface" and "wrap_uv" in out.aux
            if surface:  # (u, v, 0): the same layer code then samples one plane
                uv = out.aux["wrap_uv"]
                obj = np.dstack([uv, np.zeros(uv.shape[:2], np.float32)]).astype(np.float64)
                origin = self.method._uv_origin
            else:
                obj, origin = obj.copy(), out.tile_origin
            rim = edge_on_outline(nrm, v, mask, out.pose, self.method._K)
            if rim.any():  # the depth skirt: continue the surface from the interior instead
                v = v & ~rim
                obj[rim] = np.nan
                nrm[rim] = np.nan
            atlas = self.atlas if surface else None  # read once: the server may switch it meanwhile
            tile, size = out.tile_world, self.method.size
            if atlas is not None:  # the atlas works in texture tiles, whatever the model's layout
                ta = time.perf_counter()
                tw = float(out.tile_world)
                model_uv = np.where(v[..., None], (obj[..., :2] - np.asarray(origin, float)[:2]) / tw, np.nan)
                model_uv = model_uv.astype(np.float32)
                if self._uv_map is not None:
                    model_uv = self._uv_map(model_uv)
                trust = facing_trust(nrm, out.pose, self.method._K) * v
                uv = atlas.update(frame, mask, model_uv, trust, 1.0, align=self._realign)
                if self._realign and atlas.last_align is not None:
                    self._uv_map = atlas.last_align
                    self._realign = False
                    self.timings["realigned"] = self.timings.get("realigned", 0) + 1
                v = np.isfinite(uv).all(-1)
                obj = np.dstack([uv, np.zeros(uv.shape[:2], np.float32)]).astype(np.float64)
                origin, tile = np.zeros(3), 1.0
                scale = self._uv_map.scale if self._uv_map is not None else 1.0
                self._size_tiles = size = float(self.method.size) / tw * scale
                self.timings["atlas_ms"] = round((time.perf_counter() - ta) * 1e3, 1)
            if self.fill:
                v = v | fill_gaps(obj, None if surface else nrm, v, mask, size)
            if atlas is not None:
                atlas.keep(np.where(v[..., None], obj[..., :2], np.nan))
            self.timings["coverage"] = round(float((v & mask).sum()) / n_mask, 3)
            self.timings["rim_px"] = int(rim.sum())
            self.timings["mapping"] = "surface" if surface else "triplanar"
            layer = self._layer(texture, obj, None if surface else nrm, v, origin, tile, mask)
        self.timings.update(update_ms=round((t1 - t0) * 1e3, 1),
                            layer_ms=round((time.perf_counter() - t1) * 1e3, 1))
        return layer

    def _carried_layer(self, frame, mask, texture):
        """The pose is lost: carry last frame's texture coordinates on the optical flow alone
        (the object's mask is still tracked), so the texture stays on and moves, even folds,
        with the object until the pose is found again or the model is rebuilt."""
        atlas = self.atlas
        if atlas is None or atlas.prev_uv is None:
            self.timings["coverage"] = 0.0
            return None
        uv = atlas.update(frame, mask, None, None, 1.0)
        v = np.isfinite(uv).all(-1)
        obj = np.dstack([uv, np.zeros(uv.shape[:2], np.float32)]).astype(np.float64)
        if self.fill and v.any():
            v = v | fill_gaps(obj, None, v, mask, self._size_tiles)
        atlas.keep(np.where(v[..., None], obj[..., :2], np.nan))
        self.timings["coverage"] = round(float((v & mask).sum()) / max(int(mask.sum()), 1), 3)
        self.timings["carried_frames"] = self.timings.get("carried_frames", 0) + 1
        if not v.any():
            return None
        return self._layer(texture, obj, None, v, np.zeros(3), 1.0, mask)

    def _layer(self, texture, obj, nrm, valid, origin, tile, mask) -> np.ndarray:
        """The texture layer on the GPU when the renderer is the GL one (same thread and
        context), else in NumPy."""
        if self._gl_tex is None:
            self._gl_tex = False
            if type(self.renderer).__name__ == "GLRenderer":
                try:
                    self._gl_tex = GLTriplanar()
                except Exception as e:  # noqa: BLE001 - fall back to the NumPy layer
                    print(f"GPU texture layer unavailable ({type(e).__name__}: {e})", flush=True)
        self.timings["texture_on"] = "GPU" if self._gl_tex else "CPU"
        if self._gl_tex:
            return self._gl_tex.layer(texture, obj, nrm, valid, origin, tile, mask, logo=self.logo)
        return triplanar_layer(self._mip_for(texture), obj, nrm, valid, origin, tile, mask, logo=self.logo)

    def _mip_for(self, texture: np.ndarray) -> MipTexture:
        if self._mip is None or self._mip_src is not texture:  # the page sent a new texture
            self._mip, self._mip_src = MipTexture(texture), texture
        return self._mip

    def close(self):
        self.reset()


def _triplanar_layer(texture, obj, nrm, valid, origin, tile) -> np.ndarray:
    """RGBA layer: triplanar texture at the valid pixels, transparent elsewhere."""
    q = (obj[valid] - origin) / tile
    n, pad = len(q), (-len(q)) % 1024  # cv2.remap caps each map side at 32767
    qq = np.concatenate([q, np.zeros((pad, 3))]).reshape(-1, 1024, 3)
    nn = np.concatenate([nrm[valid], np.tile([0, 0, 1.0], (pad, 1))]).reshape(-1, 1024, 3)
    layer = np.zeros(valid.shape + (4,), np.uint8)
    layer[valid, :3] = (triplanar(texture, qq, nn).reshape(-1, 3)[:n] * 255).astype(np.uint8)
    layer[valid, 3] = 255
    return layer
