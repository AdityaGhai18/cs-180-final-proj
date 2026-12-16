"""Clean triplanar texture for the live 3D wrap: no shards, no aliasing, no streaky outline.

Three things made the texture look choppy, worst along the object's outline:

1. **Flat per-triangle normals.** Triplanar picks the projection plane from the normal. On a
   mesh built from noisy monocular depth, neighbouring triangles tilt differently, so each
   one shows the pattern from a different plane: a mosaic of shards. ``smooth_normals``
   averages the normals over a few pixels before they set the blend weights.
2. **One texel per pixel.** Where the surface turns away from the camera, one screen pixel
   spans many texture cells, and point sampling aliases into noise. ``MipTexture`` samples
   a box-filtered pyramid at the level that matches each pixel's footprint (trilinear, as a
   GPU does), so those areas fade toward the pattern's average instead.
3. **The depth skirt at the outline.** Monocular depth blurs across the object's edge, so
   the mesh's rim slopes back toward the background and is seen almost edge-on: long
   streaks. ``edge_on_outline`` finds rim pixels seen that obliquely; the caller drops them
   and lets the gap fill continue the surface from the interior.

Everything runs on the pixels of the object's bounding box; about 3-6 ms at 640 px.
"""
from __future__ import annotations

import cv2
import numpy as np

NORMAL_SIGMA_PX = 5.0   # normals averaged over this radius before they pick the projection
TRIPLANAR_K = 12        # blend sharpness: |n|^k
EDGE_ON_COS = 0.35      # rim pixels whose surface faces the camera less than this ...
EDGE_ON_BAND_PX = 8     # ... within this distance of the outline are redrawn from the interior
MIP_BIAS = 0.0          # + blurrier, - sharper (and more aliasing)
FEATHER_PX = 1.0        # soft alpha at the outline
MIN_PLANE_WEIGHT = 0.02  # projections weighted less than this are skipped


def _bbox(valid: np.ndarray, pad: int):
    rows, cols = np.flatnonzero(valid.any(1)), np.flatnonzero(valid.any(0))
    H, W = valid.shape
    return (slice(max(rows[0] - pad, 0), min(rows[-1] + pad + 1, H)),
            slice(max(cols[0] - pad, 0), min(cols[-1] + pad + 1, W)))


def smooth_normals(nrm: np.ndarray, valid: np.ndarray, sigma: float = NORMAL_SIGMA_PX) -> np.ndarray:
    """Unit normals averaged with a Gaussian over valid pixels only (NaN elsewhere)."""
    out = np.full(nrm.shape, np.nan, np.float32)
    if not valid.any():
        return out
    sl = _bbox(valid, int(3 * sigma) + 1)
    v = valid[sl]
    n = np.where(v[..., None], np.nan_to_num(nrm[sl]), 0).astype(np.float32)
    if sigma > 0:  # at half size, two box passes ~ a Gaussian of this sigma; unnormalized:
        # the length is renormalized away
        h, w = v.shape
        small = cv2.resize(n, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
        r = max(int(round(np.sqrt(6 * (sigma / 2) ** 2 + 1))), 2)
        small = cv2.blur(cv2.blur(small, (r, r)), (r, r))
        n = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    length = np.sqrt(np.einsum("...c,...c->...", n, n))[..., None]
    ok = v[..., None] & (length > 1e-6)
    out[sl] = np.where(ok, n / np.maximum(length, 1e-6), np.nan)
    return out


def edge_on_outline(nrm_obj: np.ndarray, valid: np.ndarray, mask: np.ndarray, pose: np.ndarray,
                    K, cos_min: float = EDGE_ON_COS, band_px: int = EDGE_ON_BAND_PX) -> np.ndarray:
    """Valid pixels within ``band_px`` of the mask's outline whose (smoothed) surface faces
    the viewing ray at less than ``cos_min``."""
    if not valid.any():
        return np.zeros_like(valid)
    dist = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    cand = valid & (dist <= band_px)
    if not cand.any():
        return cand
    ys, xs = np.nonzero(cand)
    n_cam = nrm_obj[ys, xs] @ np.asarray(pose, float)[:3, :3].T
    ray = np.stack([(xs - K.cx) / K.fx, (ys - K.cy) / K.fy, np.ones(len(xs))], 1)
    cos = np.abs((n_cam * ray).sum(1)) / np.linalg.norm(ray, axis=1)
    out = np.zeros_like(valid)
    out[ys[cos < cos_min], xs[cos < cos_min]] = True
    return out


class MipTexture:
    """A tileable texture resampled to a power-of-two square and box-filtered down to 1 px.

    Kept as premultiplied RGBA (colour x alpha, alpha) so a texture with transparent parts (a logo
    on a clear background) filters without dark fringes; RGB textures get alpha 1."""

    def __init__(self, texture: np.ndarray):
        h, w = texture.shape[:2]
        n = int(2 ** np.clip(np.round(np.log2(max(h, w))), 2, 10))
        t = _premultiplied(texture)
        t = cv2.resize(t, (n, n), interpolation=cv2.INTER_AREA if n < max(h, w) else cv2.INTER_LINEAR)
        self.levels = [t]
        while self.levels[-1].shape[0] > 1:
            a = self.levels[-1]
            self.levels.append(0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]))
        self.size = n

    def sample(self, uv: np.ndarray, lod: np.ndarray, clamp: bool = False) -> np.ndarray:
        """Trilinear lookup: ``uv`` (N, 2) in tiles (one tile = the whole texture), ``lod``
        (N,) mip level (0 = full size). Returns (N, 4) float32, premultiplied RGBA."""
        top = len(self.levels) - 1
        lod = np.clip(np.nan_to_num(lod, nan=0.0), 0, top).astype(np.float32)
        l0 = np.minimum(lod.astype(np.int32), top - 1) if top else np.zeros(len(lod), np.int32)
        f = np.clip(lod - l0, 0, 1)[:, None]
        # clamp: one copy of the image, transparent outside [0, 1) (a logo), not tiled
        frac = (np.clip(uv, 0.0, 1.0) if clamp else np.mod(uv, 1.0)).astype(np.float32)
        out = np.empty((len(uv), 4), np.float32)
        for lv in np.flatnonzero(np.bincount(l0, minlength=max(top, 1))):  # blend lv and lv + 1
            sel = np.flatnonzero(l0 == lv)
            uvs = frac[sel]
            lo = _remap(self.levels[lv], uvs * self.levels[lv].shape[0] - 0.5)
            hi = _remap(self.levels[lv + 1], uvs * self.levels[lv + 1].shape[0] - 0.5)
            out[sel] = lo + f[sel] * (hi - lo)
        if top == 0:
            out[:] = self.levels[0][0, 0]
        if clamp:
            out[((uv < 0) | (uv >= 1)).any(1)] = 0.0  # premultiplied: fully clear
        return out


def _premultiplied(texture: np.ndarray) -> np.ndarray:
    """(H, W, 4) float32 in [0, 1]: RGB x alpha, alpha (alpha 1 for an RGB texture)."""
    t = np.ascontiguousarray(texture, np.float32) / 255.0
    if t.ndim == 2:
        t = np.dstack([t, t, t])
    a = t[..., 3:4] if t.shape[2] == 4 else np.ones(t.shape[:2] + (1,), np.float32)
    return np.ascontiguousarray(np.dstack([t[..., :3] * a, a]))


def _remap(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    n, c = len(xy), img.shape[2]
    if img.shape[0] == 1:
        return np.broadcast_to(img[0, 0], (n, c))
    pad = (-n) % 1024  # cv2.remap caps each map side at 32767
    m = np.concatenate([xy, np.zeros((pad, 2), np.float32)]).reshape(-1, 1024, 2)
    return cv2.remap(img, m, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).reshape(-1, c)[:n]


def footprint(q: np.ndarray) -> np.ndarray:
    """How far ``q`` (H, W, 3; NaN where invalid) moves per screen pixel: the larger of the
    x and y steps, each the smaller of its two one-sided differences (a crease or a seam
    between merged pieces would otherwise blow the footprint up into a grey line); 0 where a
    pixel has no valid neighbour along an axis."""
    H, W = q.shape[:2]
    rho = np.zeros((H, W), np.float32)
    for axis in (0, 1):
        d = np.diff(q, axis=axis)
        step = np.sqrt(np.einsum("...c,...c->...", d, d))  # between pixel i and i + 1
        pad = [(0, 0), (0, 0)]
        pad[axis] = (1, 0)
        bwd = np.pad(step, pad, constant_values=np.nan)
        pad[axis] = (0, 1)
        fwd = np.pad(step, pad, constant_values=np.nan)
        rho = np.fmax(rho, np.fmin(fwd, bwd))  # fmin / fmax skip a NaN side
    return np.nan_to_num(rho, nan=0.0)


def _pow(x: np.ndarray, k: int) -> np.ndarray:
    """x ** k for a positive integer k by repeated squaring (much faster than ** on floats)."""
    out, base = None, x
    while k:
        if k & 1:
            out = base if out is None else out * base
        k >>= 1
        if k:
            base = base * base
    return out


def triplanar_layer(mip: MipTexture, obj: np.ndarray, nrm: np.ndarray | None, valid: np.ndarray,
                    origin, tile: float, mask: np.ndarray | None = None,
                    k: int = TRIPLANAR_K, bias: float = MIP_BIAS,
                    feather: float = FEATHER_PX, logo: bool = False) -> np.ndarray:
    """RGBA uint8 layer: mip-mapped triplanar texture at the valid pixels, transparent
    elsewhere, with a ``feather``-px soft edge along the outline of ``mask``. With ``nrm``
    None, ``obj`` holds surface coordinates (u, v, 0) and the texture is looked up at (u, v)."""
    layer = np.zeros(valid.shape + (4,), np.uint8)
    if not valid.any():
        return layer
    sl = _bbox(valid, 2)
    v = valid[sl]
    q = ((obj[sl] - np.asarray(origin, float)) / float(tile)).astype(np.float32)
    q[~v] = np.nan
    ys, xs = np.nonzero(v)
    qv = q[ys, xs]
    # one mip level per pixel from the 3D step: the dominant plane sees the surface nearly
    # face-on, so its projected step is about the same
    lod = np.log2(np.maximum(footprint(q)[ys, xs] * mip.size, 1e-6)) + bias
    if nrm is None:  # surface coordinates (u, v, 0): one plane
        w = np.zeros((len(ys), 3), np.float32)
        w[:, 2] = 1.0
    else:
        w = _pow(np.abs(np.nan_to_num(nrm[sl][ys, xs])).astype(np.float32), k)
        w[w <= MIN_PLANE_WEIGHT * w.max(1, keepdims=True)] = 0  # an invisible share: not sampled
        w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    rgba = np.zeros((len(ys), 4), np.float32)  # premultiplied
    for i, (a, b) in enumerate(((1, 2), (0, 2), (0, 1))):  # x-, y-, z-facing planes
        use = np.flatnonzero(w[:, i] > MIN_PLANE_WEIGHT)
        if len(use):
            # logo: coordinates are centred on the object, so shift by half an image to centre it
            rgba[use] += w[use, i, None] * mip.sample(qv[use][:, [a, b]] + (0.5 if logo else 0.0), lod[use], clamp=logo)
    sub = layer[sl]
    tex_a = rgba[:, 3]
    sub[ys, xs, :3] = np.clip(rgba[:, :3] / np.maximum(tex_a, 1e-4)[:, None] * 255 + 0.5, 0, 255).astype(np.uint8)
    alpha = np.ones(len(ys), np.float32)
    if feather > 0 and mask is not None:
        m = np.pad(mask[sl], 1).astype(np.uint8)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)[1:-1, 1:-1][ys, xs]
        alpha = np.clip((dist - 0.5) / feather, 0.25, 1.0)
    sub[ys, xs, 3] = np.clip(255 * alpha * np.clip(tex_a, 0, 1) + 0.5, 0, 255).astype(np.uint8)  # edge x texture
    return layer


# --- the same layer on the GPU -------------------------------------------------------
# One full-screen pass over the object's box: the hardware mipmaps the material and
# filters it anisotropically; the shader supplies the seam-safe derivatives above
# (textureGrad), so the result matches ``triplanar_layer`` up to the filter. ~1-2 ms
# where the NumPy version takes ~10 ms on a large object.

_VS = """
#version 410
in vec2 in_xy;
void main() { gl_Position = vec4(in_xy, 0.0, 1.0); }
"""

_FS = """
#version 410
uniform sampler2D tex;   // material: REPEAT, trilinear mipmaps, anisotropic
uniform sampler2D qv;    // xyz = texture coordinates in tiles, w = 1 where valid
uniform sampler2D nrm;   // xyz = smoothed object normal, w = alpha
uniform float sharp;
uniform float min_w;
uniform int planar;      // 1: qv.xy are surface coordinates, no triplanar blend
uniform int logo;        // 1: one centred copy, clear outside it (a logo), instead of tiling
uniform ivec2 size;
out vec4 o;
const float FAR = 1e18;
vec3 step_(ivec2 p, ivec2 d, vec3 c) {
    vec4 f = texelFetch(qv, clamp(p + d, ivec2(0), size - 1), 0);
    vec4 b = texelFetch(qv, clamp(p - d, ivec2(0), size - 1), 0);
    vec3 df = f.w > 0.5 ? f.xyz - c : vec3(FAR);
    vec3 db = b.w > 0.5 ? c - b.xyz : vec3(FAR);
    vec3 g = dot(df, df) <= dot(db, db) ? df : db;
    return g.x >= FAR ? vec3(0.0) : g;
}
vec4 look(vec2 uv, vec2 gx, vec2 gy) {
    if (logo == 1) {
        uv += 0.5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) return vec4(0.0);
    }
    return textureGrad(tex, uv, gx, gy);
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 c = texelFetch(qv, p, 0);
    if (c.w < 0.5) { o = vec4(0.0); return; }
    vec3 gx = step_(p, ivec2(1, 0), c.xyz);
    vec3 gy = step_(p, ivec2(0, 1), c.xyz);
    vec4 nn = texelFetch(nrm, p, 0);
    if (planar == 1) {
        vec4 t = look(c.xy, gx.xy, gy.xy);  // premultiplied
        o = vec4(clamp(t.rgb / max(t.a, 1e-4), 0.0, 1.0), nn.w * clamp(t.a, 0.0, 1.0));
        return;
    }
    vec3 w = pow(abs(nn.xyz), vec3(sharp));
    w /= max(w.x + w.y + w.z, 1e-12);
    w *= step(min_w * max(w.x, max(w.y, w.z)), w);
    w /= max(w.x + w.y + w.z, 1e-12);
    vec4 col = vec4(0.0);  // premultiplied RGBA: a logo's clear background stays clear
    if (w.x > 0.0) col += w.x * look(c.yz, gx.yz, gy.yz);
    if (w.y > 0.0) col += w.y * look(c.xz, gx.xz, gy.xz);
    if (w.z > 0.0) col += w.z * look(c.xy, gx.xy, gy.xy);
    o = vec4(clamp(col.rgb / max(col.a, 1e-4), 0.0, 1.0), nn.w * clamp(col.a, 0.0, 1.0));
}
"""


class GLTriplanar:
    """``triplanar_layer`` as a fragment shader, in this thread's GL context
    (``wrap3d.gl.context``, shared with the GL renderer)."""

    def __init__(self, anisotropy: float = 8.0):
        import moderngl
        from wrap3d.gl import context
        self.M = moderngl
        self.ctx = ctx = context()
        self.prog = ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        for i, name in enumerate(("tex", "qv", "nrm")):
            self.prog[name].value = i
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32)
        self.vao = ctx.vertex_array(self.prog, [(ctx.buffer(quad.tobytes()), "2f", "in_xy")])
        self.anisotropy = anisotropy
        self._mat, self._mat_src = None, None
        self._size = None

    def _material(self, texture: np.ndarray):
        if self._mat_src is texture:
            return self._mat
        if self._mat is not None:
            self._mat.release()
        h, w = texture.shape[:2]
        rgba = np.clip(_premultiplied(texture) * 255 + 0.5, 0, 255).astype(np.uint8)  # mipmaps filter it cleanly
        t = self.ctx.texture((w, h), 4, rgba.tobytes())
        t.build_mipmaps()
        t.filter = (self.M.LINEAR_MIPMAP_LINEAR, self.M.LINEAR)
        t.anisotropy = self.anisotropy
        t.repeat_x = t.repeat_y = True
        self._mat, self._mat_src = t, texture
        return t

    def _targets(self, H: int, W: int):
        if self._size != (H, W):
            if self._size is not None:
                for o in (self.q_tex, self.n_tex, self.out_tex, self.fbo):
                    o.release()
            ctx = self.ctx
            self.q_tex = ctx.texture((W, H), 4, dtype="f4")
            self.n_tex = ctx.texture((W, H), 4, dtype="f4")
            for t in (self.q_tex, self.n_tex):
                t.filter = (self.M.NEAREST, self.M.NEAREST)
            self.out_tex = ctx.texture((W, H), 4)
            self.fbo = ctx.framebuffer(color_attachments=[self.out_tex])
            self._size = (H, W)

    def layer(self, texture: np.ndarray, obj: np.ndarray, nrm: np.ndarray, valid: np.ndarray,
              origin, tile: float, mask: np.ndarray | None = None, k: int = TRIPLANAR_K,
              feather: float = FEATHER_PX, logo: bool = False) -> np.ndarray:
        H, W = valid.shape
        layer = np.zeros((H, W, 4), np.uint8)
        if not valid.any():
            return layer
        self._targets(H, W)
        sl = _bbox(valid, 2)
        v = valid[sl]
        h, w = v.shape
        x0, y0 = sl[1].start, sl[0].start
        q = np.empty((h, w, 4), np.float32)
        q[..., :3] = (obj[sl] - np.asarray(origin, float)) / float(tile)
        q[..., 3] = v
        q[~v] = 0.0
        n = np.empty((h, w, 4), np.float32)
        n[..., :3] = 0.0 if nrm is None else np.nan_to_num(nrm[sl])
        if feather > 0 and mask is not None:
            dist = cv2.distanceTransform(np.pad(mask[sl], 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
            n[..., 3] = np.clip((dist - 0.5) / feather, 0.25, 1.0)
        else:
            n[..., 3] = 1.0
        vp = (x0, y0, w, h)
        self.q_tex.write(np.ascontiguousarray(q).tobytes(), viewport=vp)
        self.n_tex.write(np.ascontiguousarray(n).tobytes(), viewport=vp)
        self._material(texture).use(0)
        self.q_tex.use(1)
        self.n_tex.use(2)
        self.prog["sharp"].value = float(k)
        self.prog["planar"].value = int(nrm is None)
        self.prog["logo"].value = int(logo)
        mat = self._material(texture)
        mat.repeat_x = mat.repeat_y = not logo  # a logo's edge must not filter in its far side
        self.prog["min_w"].value = float(MIN_PLANE_WEIGHT)
        self.prog["size"].value = (W, H)
        self.fbo.use()
        self.fbo.viewport = vp
        self.ctx.disable(self.M.DEPTH_TEST | self.M.BLEND)
        self.vao.render(self.M.TRIANGLE_STRIP)
        out = np.frombuffer(self.fbo.read(viewport=vp, components=4), np.uint8).reshape(h, w, 4)
        layer[sl] = out
        layer[sl][~v] = 0
        return layer

    def release(self):
        for o in (self._mat, getattr(self, "q_tex", None), getattr(self, "n_tex", None),
                  getattr(self, "out_tex", None), getattr(self, "fbo", None)):
            if o is not None:
                o.release()
        self._size = self._mat = self._mat_src = None
