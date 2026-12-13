"""GPU mesh rendering and texturing (OpenGL 4.1 through moderngl).

Two pieces, both drop-in replacements for the CPU path, selected by ``WRAP3D_GPU=1``:

``GLRenderer`` replaces ``Open3DRaycastRenderer``. It rasterizes the mesh at the pose
instead of casting one ray per pixel, and returns the same ``RenderOutput``: hit, depth,
object-frame hit points, flat face normals facing the camera (object and camera frame),
triangle ids and barycentric weights of vertices 1 and 2. Rasterization tests pixel
centres, as the ray caster does, so the two agree up to float32 rounding and triangle-edge
tie-breaks. Only the image rectangle covered by the mesh's projected bounding box is
read back from the GPU.

``gl_shade_and_composite`` replaces ``runner.offline.shade_and_composite``: triplanar
lookup (``texture.triplanar``), luminance shading (``texture.shade``) and compositing
(``texture.composite``) in one fragment shader over the bounding box of ``valid``.
Pixels outside ``valid`` are copied from the frame on the CPU, so they stay
byte-identical.

Each thread gets its own OpenGL context (a context is bound to the thread that made it),
so background jobs can render too; they get separate GPU caches.
"""
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict

import numpy as np

from .camera import Intrinsics
from .mesh import Mesh
from .render import RenderOutput

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
_TEX_W = 4096                      # row width of the vertex / face lookup textures
_MAX_FACES = 1 << 24               # triangle ids travel as float32 (exact below 2^24)
_local = threading.local()


def gpu_enabled() -> bool:
    """True when ``WRAP3D_GPU`` is set to 1/true/yes."""
    return os.environ.get("WRAP3D_GPU", "").strip().lower() in ("1", "true", "yes")


def context():
    """This thread's standalone OpenGL 4.1 context (created on first use)."""
    ctx = getattr(_local, "ctx", None)
    if ctx is None:
        import moderngl
        ctx = moderngl.create_standalone_context(require=410)
        _local.ctx = ctx
    return ctx


def projection_matrix(K: Intrinsics, near: float, far: float) -> np.ndarray:
    """OpenCV camera frame -> clip space. Pixel (u, v) centre lands on window (u+.5, v+.5);
    window y is not flipped, so read-back row v is image row v."""
    W, H = K.width, K.height
    a = (far + near) / (far - near)
    b = -2.0 * far * near / (far - near)
    return np.array([[2 * K.fx / W, 0, 2 * (K.cx + 0.5) / W - 1, 0],
                     [0, 2 * K.fy / H, 2 * (K.cy + 0.5) / H - 1, 0],
                     [0, 0, a, b],
                     [0, 0, 1, 0]], np.float64)


def _lookup_texture(ctx, data: np.ndarray, components: int, dtype: str):
    """Pack (N, components) rows into a _TEX_W-wide 2D texture read with texelFetch."""
    n = len(data)
    rows = max(1, -(-n // _TEX_W))
    buf = np.zeros((rows * _TEX_W, components), data.dtype)
    buf[:n] = data
    tex = ctx.texture((_TEX_W, rows), components, buf.tobytes(), dtype=dtype)
    import moderngl
    tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    return tex


_GEOM_VS = """
#version 410
uniform mat4 mvp;
in vec3 in_pos;
out vec3 v_obj;
void main() { v_obj = in_pos; gl_Position = mvp * vec4(in_pos, 1.0); }
"""

_GEOM_FS = """
#version 410
uniform sampler2D verts;      // RGB32F, vertex i at (i % W, i / W)
uniform usampler2D faces;     // RGB32UI
uniform vec3 cam_obj;         // camera centre in the object frame
uniform vec4 zrow;            // third row of T_cam_obj
in vec3 v_obj;
layout(location = 0) out vec4 o_pos;    // object point, camera depth
layout(location = 1) out vec4 o_nrm;    // object normal facing the camera, triangle id
layout(location = 2) out vec4 o_bary;   // weights of vertices 1 and 2
ivec2 at(uint i) { return ivec2(int(i % 4096u), int(i / 4096u)); }
void main() {
    uint f = uint(gl_PrimitiveID);
    uvec3 idx = texelFetch(faces, at(f), 0).xyz;
    vec3 a = texelFetch(verts, at(idx.x), 0).xyz;
    vec3 b = texelFetch(verts, at(idx.y), 0).xyz;
    vec3 c = texelFetch(verts, at(idx.z), 0).xyz;
    vec3 e0 = b - a, e1 = c - a, ep = v_obj - a;
    vec3 n = cross(e0, e1);
    float L = length(n);
    n = L > 0.0 ? n / L : vec3(uintBitsToFloat(0x7fc00000u));
    if (dot(n, v_obj - cam_obj) > 0.0) n = -n;
    float d00 = dot(e0, e0), d01 = dot(e0, e1), d11 = dot(e1, e1);
    float d20 = dot(ep, e0), d21 = dot(ep, e1);
    float den = d00 * d11 - d01 * d01;
    float w1 = (d11 * d20 - d01 * d21) / den;
    float w2 = (d00 * d21 - d01 * d20) / den;
    o_pos = vec4(v_obj, dot(zrow.xyz, v_obj) + zrow.w);
    o_nrm = vec4(n, float(f));
    o_bary = vec4(w1, w2, 0.0, 0.0);
}
"""


class _GpuMesh:
    def __init__(self, ctx, prog, mesh: Mesh):
        v = np.ascontiguousarray(mesh.vertices, np.float32)
        f = np.ascontiguousarray(mesh.faces, np.uint32)
        if len(f) >= _MAX_FACES:
            raise ValueError(f"GLRenderer: {len(f)} faces >= {_MAX_FACES}")
        self.n_faces = len(f)
        self.vbo = ctx.buffer(v.tobytes())
        self.ibo = ctx.buffer(f.tobytes())
        self.vao = ctx.vertex_array(prog, [(self.vbo, "3f", "in_pos")], self.ibo)
        self.verts = _lookup_texture(ctx, v, 3, "f4")
        self.faces = _lookup_texture(ctx, f, 3, "u4")
        finite = v[np.isfinite(v).all(1)]
        self.lo = finite.min(0).astype(np.float64) if len(finite) else np.zeros(3)
        self.hi = finite.max(0).astype(np.float64) if len(finite) else np.zeros(3)

    def release(self):
        for o in (self.vao, self.vbo, self.ibo, self.verts, self.faces):
            o.release()


class GLRenderer:
    """Rasterizing drop-in for ``Open3DRaycastRenderer`` (see the module docstring)."""

    def __init__(self, cache_size: int = 8, crop: bool = True):
        self.cache_size = cache_size
        self.crop = crop
        self._ctx = None
        self._cache: OrderedDict[str, _GpuMesh] = OrderedDict()
        self._fbos: dict[tuple[int, int], tuple] = {}
        self._builds = 0

    def _setup(self):
        if self._ctx is None:
            self._ctx = context()
            self._prog = self._ctx.program(vertex_shader=_GEOM_VS, fragment_shader=_GEOM_FS)
            self._prog["verts"].value = 0
            self._prog["faces"].value = 1
        return self._ctx

    def _gpu_mesh(self, mesh: Mesh) -> _GpuMesh:
        g = self._cache.get(mesh.uid)
        if g is not None:
            self._cache.move_to_end(mesh.uid)
            return g
        g = _GpuMesh(self._ctx, self._prog, mesh)
        self._builds += 1
        self._cache[mesh.uid] = g
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)[1].release()
        return g

    def _fbo(self, W: int, H: int):
        key = (W, H)
        if key not in self._fbos:
            ctx = self._ctx
            att = [ctx.texture((W, H), 4, dtype="f4") for _ in range(3)]
            depth = ctx.depth_renderbuffer((W, H))
            self._fbos[key] = (ctx.framebuffer(color_attachments=att, depth_attachment=depth), att)
        return self._fbos[key][0]

    def _window(self, g: _GpuMesh, T: np.ndarray, K: Intrinsics):
        """(near, far, (x0, y0, w, h)) from the projected object bounding box."""
        corners = np.array([[x, y, z] for x in (g.lo[0], g.hi[0]) for y in (g.lo[1], g.hi[1])
                            for z in (g.lo[2], g.hi[2])])
        Pc = corners @ T[:3, :3].T + T[:3, 3]
        z = Pc[:, 2]
        far = max(float(z.max()), 1e-6) * 1.01 + 1e-6
        near = max(float(z.min()) * 0.99, far * 1e-5)
        full = (0, 0, K.width, K.height)
        if not self.crop or z.min() <= near:
            return near, far, full
        u = K.fx * Pc[:, 0] / z + K.cx
        v = K.fy * Pc[:, 1] / z + K.cy
        x0 = int(np.clip(np.floor(u.min()) - 1, 0, K.width))
        x1 = int(np.clip(np.ceil(u.max()) + 2, 0, K.width))
        y0 = int(np.clip(np.floor(v.min()) - 1, 0, K.height))
        y1 = int(np.clip(np.ceil(v.max()) + 2, 0, K.height))
        return near, far, (x0, y0, max(x1 - x0, 0), max(y1 - y0, 0))

    def render(self, mesh: Mesh, T_cam_obj: np.ndarray, K: Intrinsics,
               attributes: list[str] | None = None) -> RenderOutput:
        t0 = time.perf_counter()
        H, W = K.height, K.width
        T = np.asarray(T_cam_obj, np.float64)
        out = _empty_output(H, W)
        attrs: dict[str, np.ndarray] = {}
        for name in attributes or []:
            a = np.asarray(mesh.attributes[name], dtype=float)
            attrs[name] = np.full((H, W) + a.shape[1:], np.nan)
        out.attrs = attrs
        if len(mesh.faces) == 0:
            out.ms = (time.perf_counter() - t0) * 1e3
            return out

        ctx = self._setup()
        g = self._gpu_mesh(mesh)
        near, far, (x0, y0, w, h) = self._window(g, T, K)
        if w == 0 or h == 0:
            out.ms = (time.perf_counter() - t0) * 1e3
            return out

        import moderngl
        fbo = self._fbo(W, H)
        fbo.use()
        fbo.viewport = (0, 0, W, H)
        fbo.scissor = (x0, y0, w, h)
        fbo.clear(0.0, 0.0, 0.0, -1.0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        mvp = projection_matrix(K, near, far) @ T
        self._prog["mvp"].write(mvp.T.astype("f4").tobytes())
        R, t = T[:3, :3], T[:3, 3]
        self._prog["cam_obj"].value = tuple((-R.T @ t).astype(float))
        self._prog["zrow"].value = tuple(T[2].astype(float))
        g.verts.use(0)
        g.faces.use(1)
        g.vao.render(moderngl.TRIANGLES)
        fbo.scissor = None

        def read(i):
            raw = fbo.read(viewport=(x0, y0, w, h), components=4, dtype="f4", attachment=i)
            return np.frombuffer(raw, np.float32).reshape(h, w, 4)

        pos, nrm, bary = read(0), read(1), read(2)
        tri = nrm[..., 3]
        hit = tri >= 0
        h3 = hit[..., None]
        sl = (slice(y0, y0 + h), slice(x0, x0 + w))
        # whole-rectangle writes (misses are cleared to 0 / -1 on the GPU) are much
        # cheaper than boolean scatters
        out.hit[sl] = hit
        out.depth[sl] = np.where(hit, pos[..., 3], np.nan)
        out.obj_xyz[sl] = np.where(h3, pos[..., :3], np.nan)
        n = np.where(h3, nrm[..., :3], np.nan)
        out.normal_obj[sl] = n
        out.normal_cam[sl] = n @ R.T.astype(np.float32)
        out.tri_id[sl] = np.where(hit, tri, -1).astype(np.int32)
        out.bary[sl] = np.where(h3, bary[..., :2], np.nan)
        if attrs:
            tri_i = np.rint(tri[hit]).astype(np.int64)
            faces = mesh.faces[tri_i]
            b = bary[..., :2][hit].astype(np.float64)
            wts = np.column_stack([1.0 - b[:, 0] - b[:, 1], b])
            for name, arr in attrs.items():
                a = np.asarray(mesh.attributes[name], dtype=float)
                arr[sl][hit] = np.einsum("nk,nk...->n...", wts, a[faces])
        out.ms = (time.perf_counter() - t0) * 1e3
        return out


def _empty_output(H: int, W: int) -> RenderOutput:
    return RenderOutput(
        hit=np.zeros((H, W), bool),
        depth=np.full((H, W), np.nan, np.float32),
        obj_xyz=np.full((H, W, 3), np.nan),
        normal_obj=np.full((H, W, 3), np.nan),
        normal_cam=np.full((H, W, 3), np.nan),
        tri_id=np.full((H, W), -1, np.int32),
        bary=np.full((H, W, 2), np.nan))


def make_renderer(cache_size: int = 8):
    """``GLRenderer`` when ``WRAP3D_GPU`` is on, else a new ``Open3DRaycastRenderer``.

    The GL renderer is one shared instance per thread (meshes are cached by their unique
    ``uid``, so sharing is safe), so per-job renderers do not leak GPU buffers.
    """
    if gpu_enabled():
        r = getattr(_local, "renderer", None)
        if r is None:
            r = _local.renderer = GLRenderer(cache_size=max(cache_size, 8))
        return r
    from .render import Open3DRaycastRenderer
    return Open3DRaycastRenderer(cache_size=cache_size)


# --- texture, shading and compositing ---------------------------------------------

_QUAD_VS = """
#version 410
in vec2 in_xy;
out vec2 v_uv;
void main() { v_uv = in_xy * 0.5 + 0.5; gl_Position = vec4(in_xy, 0.0, 1.0); }
"""

_SHADE_FS = """
#version 410
uniform sampler2D tex;        // material, REPEAT + LINEAR
uniform sampler2D coord;      // (u, v, w) or (u, v), NEAREST
uniform sampler2D nrm;        // object normals, NEAREST
uniform sampler2D frame;      // RGB8, NEAREST
uniform int triplanar;
uniform float inv_mean_y;
uniform float sharp;          // triplanar blend exponent k
in vec2 v_uv;
out vec4 o;
vec3 look(vec2 uv) { return clamp(texture(tex, fract(uv)).rgb, 0.0, 1.0); }
void main() {
    vec3 q = texture(coord, v_uv).xyz;
    vec3 layer;
    if (triplanar == 1) {
        vec3 w = pow(abs(texture(nrm, v_uv).xyz), vec3(sharp));
        w /= max(w.x + w.y + w.z, 1e-12);
        layer = w.x * look(q.yz) + w.y * look(q.xz) + w.z * look(q.xy);
    } else {
        layer = look(q.xy);
    }
    vec3 rgb = texture(frame, v_uv).rgb;
    float y = dot(rgb, vec3(0.299, 0.587, 0.114));
    o = vec4(clamp(layer * (y * inv_mean_y), 0.0, 1.0), 1.0);
}
"""


class _Shader:
    def __init__(self):
        import moderngl
        self.ctx = ctx = context()
        self.prog = ctx.program(vertex_shader=_QUAD_VS, fragment_shader=_SHADE_FS)
        for i, name in enumerate(("tex", "coord", "nrm", "frame")):
            self.prog[name].value = i
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32)
        self.vao = ctx.vertex_array(self.prog, [(ctx.buffer(quad.tobytes()), "2f", "in_xy")])
        self.textures: OrderedDict[int, tuple] = OrderedDict()
        self.mode = moderngl

    def material(self, texture: np.ndarray):
        key = id(texture)
        hit = self.textures.get(key)
        if hit is not None and hit[0] is texture:
            return hit[1]
        img = np.ascontiguousarray(texture[..., :3], np.float32) / 255.0
        h, w = img.shape[:2]
        tex = self.ctx.texture((w, h), 3, img.tobytes(), dtype="f4")
        tex.filter = (self.mode.LINEAR, self.mode.LINEAR)
        tex.repeat_x = tex.repeat_y = True
        self.textures[key] = (texture, tex)
        while len(self.textures) > 4:
            self.textures.popitem(last=False)[1][1].release()
        return tex

    def run(self, texture, frame_c, coord_c, nrm_c, inv_mean_y, k):
        ctx, M = self.ctx, self.mode
        h, w = frame_c.shape[:2]
        tri = nrm_c is not None
        ch = coord_c.shape[2]
        tmp = [ctx.texture((w, h), ch, np.ascontiguousarray(coord_c, np.float32).tobytes(),
                           dtype="f4"),
               ctx.texture((w, h), 3, np.ascontiguousarray(nrm_c, np.float32).tobytes(),
                           dtype="f4") if tri else ctx.texture((1, 1), 3, dtype="f4"),
               ctx.texture((w, h), 3, np.ascontiguousarray(frame_c).tobytes())]
        for t in tmp:
            t.filter = (M.NEAREST, M.NEAREST)
        target = ctx.texture((w, h), 4)
        fbo = ctx.framebuffer(color_attachments=[target])
        try:
            fbo.use()
            fbo.viewport = (0, 0, w, h)
            ctx.disable(M.DEPTH_TEST)
            self.material(texture).use(0)
            for i, t in enumerate(tmp, start=1):
                t.use(i)
            self.prog["triplanar"].value = int(tri)
            self.prog["inv_mean_y"].value = float(inv_mean_y)
            self.prog["sharp"].value = float(k)
            self.vao.render(M.TRIANGLE_STRIP)
            raw = fbo.read(components=4, dtype="f4")
            return np.frombuffer(raw, np.float32).reshape(h, w, 4)[..., :3]
        finally:
            for o in (*tmp, target, fbo):
                o.release()


def _shader() -> _Shader:
    s = getattr(_local, "shader", None)
    if s is None:
        s = _local.shader = _Shader()
    return s


def gl_shade_and_composite(texture, frame, mask, coord, valid, normals=None, k: int = 4):
    """GPU version of ``runner.offline.shade_and_composite``; same inputs and outputs.

    Returns ``(image, render_ms, composite_ms)``. ``render_ms`` covers the lookup and
    shading (uploads, draw, read-back); ``composite_ms`` the CPU paste into the frame.
    """
    mask = np.asarray(mask, bool)
    valid = np.asarray(valid, bool)
    if not mask.any() or not valid.any():
        return frame.copy(), None, None
    t0 = time.perf_counter()
    rows = np.flatnonzero(valid.any(1))
    cols = np.flatnonzero(valid.any(0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    rgb = frame[mask]
    rgb = rgb.astype(np.float32) / 255.0 if rgb.dtype == np.uint8 else rgb.astype(np.float32)
    mean_y = max(float((rgb @ _LUMA).mean()), 1e-6)
    sl = (slice(y0, y1), slice(x0, x1))
    v_c = valid[sl]
    c = np.asarray(coord)[sl]
    c = np.where(v_c[..., None] & np.isfinite(c), c, 0.0)
    n = None
    if normals is not None:
        n = np.asarray(normals)[sl]
        n = np.where(v_c[..., None] & np.isfinite(n), n, 0.0)
    f_c = np.ascontiguousarray(frame[sl])
    if f_c.dtype != np.uint8:
        f_c = (np.clip(f_c, 0, 1) * 255).astype(np.uint8)
    shaded = _shader().run(texture, f_c, c, n, 1.0 / mean_y, k)
    t1 = time.perf_counter()
    out = frame.copy()
    region = out[sl]
    region[v_c] = (np.clip(shaded[v_c], 0.0, 1.0) * 255).astype(np.uint8)
    t2 = time.perf_counter()
    return out, (t1 - t0) * 1e3, (t2 - t1) * 1e3
