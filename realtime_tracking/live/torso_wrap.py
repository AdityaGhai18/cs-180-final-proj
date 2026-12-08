"""Torso wrap: an elliptical-cylinder template fitted to the shirt mask, reshaped by per-frame depth.

Template: like the bottle's cylinder (axis, width, ends read off the mask every frame, spin from
optical flow), but with an elliptical cross-section (depth = 0.6 x width, roughly a torso), so
the sides and back have texture coordinates before they are seen.

Depth: Depth Anything V2 Metric-Indoor Small (~20 ms at 350 x 266, fp16, on an M3 Pro) gives
depth Z in metres. A depth difference dZ at distance Z appears as dZ * f / Z pixels, so the
model's overall scale error cancels; f comes from an assumed ~60 degree webcam field of view.
Only the offset is fitted (so the measured surface sits on the template on average). The visible
surface is moved to the measured depth (clamped, smoothed over time); the back stays the
template. (The relative model was tried first: fitting its unknown scale to the template by
least squares failed, because across a body the depth varies mostly with pose and lean, not the
torso's curvature, so the fitted scale came out random or negative.)

Turning: from body pose, not from the clothing. MediaPipe Pose (full model, ~12 ms on the CPU)
gives 3D shoulder positions; the shoulder line's angle in the ground plane is how far the torso
has turned, whether the jacket is patterned or plain. (Optical flow alone saw almost no motion on
a plain puffer jacket, so the wrap looked like the stretched box.) Flow fills in only while the
pose is not found. Sign: on the dance-twirl clip, flow spin and the shoulder angle's change agree
in 80-83% of turning frames (with the axis fixed to point up the image), hence
spin = yaw - yaw at Find. Flow alone saw only 65-90 of her ~370 degree twirl.

The cross-section is a body-fixed ellipse turned by spin: each pixel gets the body point the
turned ellipse shows there (exact under orthographic projection; on a synthetic turning torso
the pattern error is under 0.1 of a cell up to 120 degrees, versus 1-1.5 cells for the first
version, which slid a face-on ellipse sideways).

Texture coordinates are distances along the surface: across the torso, from the axis outward;
along it, from the middle row. Where depth shows a fold, the surface is steep in the image, so
more surface fits into fewer pixels and the pattern bunches there, as a print on cloth would.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import torch

from shape_wrap import AROUND, UV_SCALE, CylinderWrap

from pathlib import Path
POSE_MODEL = Path(__file__).resolve().parents[1] / "data" / "models" / "pose_landmarker_full.task"
YAW_SMOOTH = 0.6      # weight of the new shoulder angle vs the previous one
LEAN_MAX = 20.0       # degrees: the torso is taken as upright, leaning at most this much...
LEAN_SMOOTH = 0.15    # ...and only slowly following the pose's lean. The mask's long direction
# was not used: a jacket seen close up is about as wide as tall, so its long direction swings
# when the person turns and tipped the texture's rings; the pose's 'up' is noisier frame to
# frame (std 6 vs 3 degrees on dance-twirl), so it is clamped and smoothed.

DEPTH_RATIO = 0.6     # torso front-to-back / side-to-side
MAX_BULGE = 0.4       # measured depth may move the surface at most this x half-width from the template
DEPTH_SMOOTH = 0.5    # weight of the new depth map vs the previous one
DEPTH_HW = (266, 350)  # depth model input (multiples of 14)
HFOV_DEG = 60.0        # assumed webcam horizontal field of view (sets f in pixels)


class DepthModel:
    """Depth Anything V2 Metric-Indoor Small on the GPU, fp16; returns depth in metres."""

    def __init__(self, device: torch.device):
        from transformers import AutoModelForDepthEstimation
        self.device = device
        self.dtype = torch.float16 if device.type in ("mps", "cuda") else torch.float32
        self.model = AutoModelForDepthEstimation.from_pretrained(
            "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf").to(device, self.dtype).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, frame: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
        x = torch.from_numpy(frame).to(self.device).permute(2, 0, 1)[None].float() / 255
        x = torch.nn.functional.interpolate(x, DEPTH_HW, mode="bilinear", align_corners=False)
        d = self.model(pixel_values=((x - self.mean) / self.std).to(self.dtype)).predicted_depth
        d = torch.nn.functional.interpolate(d[None].float(), out_hw, mode="bilinear", align_corners=False)
        return d[0, 0].cpu().numpy()


class ShoulderYaw:
    """How far the torso has turned (radians, unwrapped), from MediaPipe Pose's 3D shoulders."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
            running_mode=vision.RunningMode.VIDEO, num_poses=1))
        self.t_ms = 0
        self.ms = 0.0

    def __call__(self, frame: np.ndarray) -> tuple[float | None, np.ndarray | None]:
        """(turn angle of the shoulder line, or None; torso 'up' direction in the image, or None).

        Up: mid-hips to mid-shoulders when the hips are visible, else perpendicular to the
        shoulder line. Unlike the mask's long direction, neither changes when the person turns."""
        t0 = time.perf_counter()
        self.t_ms += 33  # VIDEO mode needs increasing timestamps
        r = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                   data=np.ascontiguousarray(frame)), self.t_ms)
        self.ms = (time.perf_counter() - t0) * 1000
        if not r.pose_world_landmarks:
            return None, None
        h, w = frame.shape[:2]
        img = r.pose_landmarks[0]
        vis = lambda i: (img[i].visibility or 0)
        px = lambda i: np.array([img[i].x * w, img[i].y * h])
        up = None
        if min(vis(11), vis(12)) >= 0.5:
            if min(vis(23), vis(24)) >= 0.5:
                up = (px(11) + px(12)) / 2 - (px(23) + px(24)) / 2
            else:
                sh = px(11) - px(12)
                up = np.array([sh[1], -sh[0]])
            up = up if up[1] < 0 else -up
            up = up / max(np.linalg.norm(up), 1e-6)
        L, R = r.pose_world_landmarks[0][11], r.pose_world_landmarks[0][12]
        if min(L.visibility or 0, R.visibility or 0) < 0.3:
            return None, up
        return float(np.arctan2(L.z - R.z, L.x - R.x)), up


class TorsoWrap(CylinderWrap):
    def __init__(self, depth: DepthModel | None, pose: ShoulderYaw | None = None):
        super().__init__()
        self.depth_model = depth
        self.use_depth = depth is not None
        self.pose = pose
        self.D = None
        self.depth_ms = 0.0
        self.depth_used = False
        self.yaw = None

    def _upright(self, up: np.ndarray | None) -> np.ndarray:
        """'Up' for the fit: vertical, plus a clamped and smoothed lean from the pose."""
        if up is not None:
            lean = np.clip(np.degrees(np.arctan2(up[0], -up[1])), -LEAN_MAX, LEAN_MAX)
            self.lean = lean if self.lean is None else self.lean + LEAN_SMOOTH * (lean - self.lean)
        r = np.radians(self.lean or 0.0)
        return np.array([np.sin(r), -np.cos(r)])

    def start(self, frame: np.ndarray, mask: np.ndarray) -> None:
        self.lean = None
        y, up = self.pose(frame) if self.pose is not None else (None, None)
        self.axis_hint = self._upright(up)
        super().start(frame, mask)  # the fit uses axis_hint as 'up' when the pose gives one
        self.D = None
        self.yaw0 = self.yaw = y
        self.pose_ok = False

    def step(self, frame: np.ndarray, mask: np.ndarray) -> float:
        y, up = self.pose(frame) if self.pose is not None else (None, None)
        self.axis_hint = self._upright(up)
        t = super().step(frame, mask)  # fit + flow spin (kept only while the pose is missing)
        self.pose_ok = False
        if self.pose is not None and self.state is not None:
            if y is not None:
                if self.yaw is None:  # first sighting: continue from the current spin
                    self.yaw0, self.yaw = y - self.spin, y
                d = (y - self.yaw + np.pi) % (2 * np.pi) - np.pi  # unwrap
                self.yaw = self.yaw + YAW_SMOOTH * d
                self.spin = self.yaw - self.yaw0
                self.pose_ok = True
        if self.use_depth and self.state is not None:
            t0 = time.perf_counter()
            D = self.depth_model(frame, self.grid.shape[:2])
            self.D = D if self.D is None else DEPTH_SMOOTH * D + (1 - DEPTH_SMOOTH) * self.D
            self.mask_g = cv2.resize(mask.astype(np.uint8), self.grid.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            self.depth_ms = (time.perf_counter() - t0) * 1000
        return t

    def uv_map(self, label: bool = False) -> np.ndarray | None:
        if self.state is None:
            return None
        st = self.state
        psi = self.spin  # how far the torso has turned since Find (same sign convention as the flow spin)
        # body-fixed elliptical cross-section: half-width A side to side, B front to back. Turned by
        # psi, its outline's half-width is R = sqrt((A cos psi)^2 + (B sin psi)^2), which is what the
        # mask shows, so A follows from the fitted half-width.
        r_vis = float(st["r"])
        A = r_vis / np.sqrt(np.cos(psi) ** 2 + (DEPTH_RATIO * np.sin(psi)) ** 2)
        B = DEPTH_RATIO * A
        Rv = np.hypot(A * np.cos(psi), B * np.sin(psi))
        self.model = {"kind": "torso", "psi": float(psi), "A": float(A), "B": float(B)}
        delta = np.arctan2(B * np.sin(psi), A * np.cos(psi))
        d = self.grid - st["c"]
        p, s = d @ st["n"], d @ st["a"]
        # body point seen at offset p (body angle t, 0 = chest centre at Find): p = Rv sin(t + delta)
        t = np.arcsin(np.clip(p / Rv, -1, 1)) - delta
        # surface length along the body from the chest centre to t (table of the ellipse arc)
        tt = np.linspace(-2 * np.pi, 2 * np.pi, 2049)
        ds = np.hypot(A * np.cos(tt), B * np.sin(tt))
        E = np.concatenate([[0], np.cumsum((ds[1:] + ds[:-1]) / 2 * np.diff(tt))])
        E -= np.interp(0.0, tt, E)
        u_arc = np.interp(t, tt, E)
        perim = float(np.interp(np.pi, tt, E) - np.interp(-np.pi, tt, E))
        # template height towards the camera of the visible surface (pixels): z of the turned ellipse
        h_t = -A * np.sin(t) * np.sin(psi) + B * np.cos(t) * np.cos(psi)
        h = h_t
        self.depth_used = False
        if self.use_depth and self.D is not None and self.mask_g.sum() > 50:
            m = self.mask_g & (np.abs(p) < 0.9 * Rv)
            if m.sum() > 50:
                f = self.grid.shape[1] * UV_SCALE / 2 / np.tan(np.radians(HFOV_DEG / 2))
                z_ref = float(np.median(self.D[m]))
                hm = (z_ref - self.D) * f / z_ref  # towards the camera, in pixels
                hm += np.median(h_t[m] - hm[m])    # sit on the template on average
                h = np.where(self.mask_g, h_t + np.clip(hm - h_t, -MAX_BULGE * A, MAX_BULGE * A), h_t)
                self.depth_used = True
        # folds: extra surface length of the measured profile over the template's, row by row and
        # column by column, in the torso's own frame (P across, S along)
        step = float(UV_SCALE)
        P = np.arange(-1.3 * Rv, 1.3 * Rv + step, step)
        S = np.arange(st["s0"] * 1.15, st["s1"] * 1.15 + step, step)
        PP, SS = np.meshgrid(P, S)
        X = st["c"] + PP[..., None] * st["n"] + SS[..., None] * st["a"]
        gx = ((X[..., 0] - UV_SCALE / 2) / UV_SCALE).astype(np.float32)
        gy = ((X[..., 1] - UV_SCALE / 2) / UV_SCALE).astype(np.float32)
        ip = ((p - P[0]) / step).astype(np.float32); js = ((s - S[0]) / step).astype(np.float32)
        i0, j0 = np.argmin(np.abs(S)), np.argmin(np.abs(P))

        def arcs(hh):
            hP = cv2.remap(hh.astype(np.float32), gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            aP = np.cumsum(np.sqrt(1 + np.gradient(hP, step, axis=1) ** 2) * step, 1); aP -= aP[:, j0:j0 + 1]
            aS = np.cumsum(np.sqrt(1 + np.gradient(hP, step, axis=0) ** 2) * step, 0); aS -= aS[i0:i0 + 1, :]
            back = lambda g: cv2.remap(g.astype(np.float32), ip, js, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return back(aP), back(aS)

        if self.depth_used:
            (uP, vS), (uP0, _) = arcs(h), arcs(h_t)
            u_arc = u_arc + (uP - uP0)  # only the folds' extra length; turning is already in t
            v_arc = vS
        else:
            v_arc = s.astype(np.float32)
        # s grows up the axis; texture rows grow downwards
        if label:
            u = u_arc / perim
            v = (st["s1"] - s) / max(st["s1"] - st["s0"], 1.0)
        else:
            tile = perim / AROUND
            u, v = u_arc / tile, -v_arc / tile
            self.tile_len = tile  # one tile, in pixels of surface (for scoring)
        return np.stack([u, v], -1).astype(np.float32)


TORSO_WORDS = ("shirt", "t-shirt", "tshirt", "jacket", "hoodie", "sweater", "sweatshirt", "top", "torso",
               "coat", "vest", "jersey", "blouse", "puffer", "cardigan", "polo", "tank", "dress", "body")
