"""Live camera demo: describe an object, SAM 3 (or EfficientSAM3) finds it, EdgeTAM (crop @ 512) follows it, the
browser wraps a texture on the mask.

    python realtime_tracking/live/server.py          # then open http://localhost:8765

The browser sends one JPEG at a time and waits for the answer, so frames never queue up: the
displayed rate is exactly how fast this Mac can track. All GPU work runs on one worker thread
(MPS is not safe to drive from several threads).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # a few resize ops have no MPS kernel
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
from aiohttp import WSMsgType, web

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from sam3_utils import choose_device  # noqa: E402
from tracking.detectors import CropTracker, mask_box  # noqa: E402
from tracking.methods import EdgeTamTracker, Sam3Detector  # noqa: E402
from mesh_wrap import HybridWarp, encode_uv  # noqa: E402
from shape_wrap import CylinderWrap, shape_for  # noqa: E402
from torso_wrap import DepthModel, ShoulderYaw, TorsoWrap  # noqa: E402

KEEP_RECENT = 16  # EdgeTAM uses the last 7 tracked frames; older ones are dropped so memory stays flat


class Engine:
    def __init__(self, size: int, crop: bool, detector: str, wrap3d: bool = False, shapes: bool = False,
                 exp5: bool = False, depthpro: bool = False):
        self.device = choose_device()
        if detector == "auto":
            detector = "efficientsam3" if sys.version_info >= (3, 12) and (HERE.parent / "data" / "es3_weights").exists() else "sam3"
        self.detector_name = "EfficientSAM3" if detector == "efficientsam3" else "SAM 3"
        print(f"loading {self.detector_name} and EdgeTAM@{size}{' crop' if crop else ''} on {self.device} ...", flush=True)
        if detector == "efficientsam3":
            from efficient_sam3 import EfficientSam3Detector
            self.sam3 = EfficientSam3Detector(self.device)
        else:
            self.sam3 = Sam3Detector(self.device)
        self.edgetam = EdgeTamTracker(self.device, size=size)
        self.tracker = CropTracker(self.edgetam) if crop else self.edgetam
        # front-facing default: homography for overall motion + mesh for local bending. Scored on
        # DAVIS with TAP-Vid points (slip in texture tiles, coverage): lab-coat 0.032 / 100%
        # (homography 0.031 / 99%, 2D mesh alone 0.047 / 100%), car-shadow 0.021 / 100%.
        self.mesh = HybridWarp()
        self.mesh.extend = True  # also texture newly visible surface (the page can switch this off)
        # depth once per Find, only to lay the texture out curved (tracking stays 2D): ~20 ms
        self.depth = None
        self.curve = False
        self.shapes = shapes  # experimental per-object shapes (cylinder, turning torso); off = one algorithm
        self.cyl = CylinderWrap()
        # experimental (--shapes): torso template + per-frame depth (~20 ms) + turning from body
        # pose (~12 ms); those two models are only loaded then
        self.torso = TorsoWrap(DepthModel(self.device), ShoulderYaw()) if shapes else None
        self.shape = "none"  # "cylinder" when the prompt names a bottle, can, cup, ...
        self.label = False   # True for photos and gradients: wrap once instead of tiling
        self.texture = None  # RGB uint8, sent by the browser; the 3D wrap samples it here
        self.live3d = None
        # teammates' 3D-shell experiments (Exp 3 / 5 / 12), picked in the page's Wrap menu
        self.method = "exp12"
        if not wrap3d:
            from coreml_exp12 import CoreMLExp12
            self.live3d = CoreMLExp12()
        if wrap3d and (HERE.parent / "data" / "sf3d_venv").exists() and (HERE.parent / "data" / "geometry_ref").exists():
            from wrap3d_live import Live3D
            self.live3d = Live3D()
            print("3D wrap on: after Find, a full mesh is built in the background", flush=True)
        self.frame_idx = 0
        self.tracking = False
        self._warm_up()

    def _warm_up(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[160:320, 240:400] = 200
        with torch.inference_mode():
            self.sam3.detect(frame, "square")
            m = np.zeros(frame.shape[:2], bool)
            m[160:320, 240:400] = True
            self.tracker.start(0, frame, mask=m)
            for i in range(1, 4):
                self.tracker.step(i, frame)
        print("ready", flush=True)

    def find(self, frame: np.ndarray, prompt: str) -> dict:
        """SAM 3 on this frame; the best-scoring instance starts a fresh track."""
        with torch.inference_mode():
            masks, scores, secs = self.sam3.detect(frame, prompt)
            if len(masks) == 0:
                self.tracking = False
                return {"found": False, "sam3_ms": secs * 1000}
            i = int(scores.argmax())
            self.frame_idx = 0
            mask, start_s = self.tracker.start(0, frame, mask=masks[i])
        # one algorithm for every object (the hybrid); the shape templates are opt-in experiments
        self.shape = shape_for(prompt) if self.shapes else "none"
        if self.method == "exp12":
            pass
        elif self.shape in ("cylinder", "torso"):
            self.wrapper.start(frame, mask)
        else:
            t_d = time.perf_counter()
            depth = self.depth(frame, mask.shape) if self.curve else None
            self.depth_ms = (time.perf_counter() - t_d) * 1000
            self.mesh.start(frame, mask, depth)
        if self.live3d is not None and (self.method in ("exp3", "exp5", "exp12") or not hasattr(self.live3d, "variant")):
            if hasattr(self.live3d, "variant"):
                self.live3d.variant = self.method
            self.live3d.start(frame, mask)
        elif self.live3d is not None:
            self.live3d.reset()
        self.tracking = True
        return {"uv": None if self.method == "exp12" else (self.wrapper.uv_map(self.label) if self.shape in ("cylinder", "torso") else self.mesh.uv_map()), "shape": self.shape, "found": True, "score": float(scores[i]), "count": int(len(masks)),
                "sam3_ms": secs * 1000, "start_ms": start_s * 1000, "mask": mask}

    def step(self, frame: np.ndarray) -> dict:
        t0 = time.perf_counter()
        self.frame_idx += 1
        with torch.inference_mode():
            mask, _ = self.tracker.step(self.frame_idx, frame)
        self._trim()
        track_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        depth_ms = 0.0
        res_extra = {}
        if self.method == "exp12":
            uv = None
        elif self.shape in ("cylinder", "torso"):
            self.wrapper.step(frame, mask)
            uv = self.wrapper.uv_map(self.label)
            if self.shape == "torso":
                depth_ms = self.torso.depth_ms if self.torso.depth_used else 0.0
                res_extra = {"pose_ms": round(self.torso.pose.ms) if self.torso.pose else 0,
                             "pose_ok": self.torso.pose_ok,
                             "turn_deg": round(float(np.degrees(self.torso.spin)))}
        else:
            self.mesh.step(frame, mask)
            uv = self.mesh.uv_map()
        model = None  # what the shape model looks like now, for the browser's top view
        if self.shape == "torso" and getattr(self.torso, "model", None):
            model = self.torso.model
        elif self.shape == "cylinder" and self.cyl.state is not None:
            r = float(self.cyl.state["r"])
            model = {"kind": "cylinder", "psi": float(self.cyl.spin), "A": r, "B": r}
        if model is not None:
            st = self.wrapper.state
            model = {**model, "lean": round(float(np.degrees(np.arctan2(st["a"][0], -st["a"][1]))), 1)}
        res_extra["model"] = model
        res = {"mask": mask, "uv": uv, "shape": self.shape, "track_ms": track_ms,
               "mesh_ms": (time.perf_counter() - t1) * 1000, "depth_ms": depth_ms, **res_extra}
        if self.live3d is not None and self.live3d.status != "off":
            t2 = time.perf_counter()
            try:
                res["layer"] = self.live3d.step(frame, mask, self.texture)
            except Exception as e:  # never let the 3D wrap kill tracking
                print(f"3D wrap error: {type(e).__name__}: {e}", flush=True)
                self.live3d.status = "failed"
            res["w3d_ms"] = (time.perf_counter() - t2) * 1000
        return res

    @property
    def wrapper(self):
        return self.torso if self.shape == "torso" else self.cyl

    def _trim(self):
        """The library keeps every tracked frame's memory forever; a live session would grow without
        bound. Keep only the recent ones (prompted frames are stored separately and stay)."""
        s = self.edgetam.session
        for obj in s.output_dict_per_obj.values():
            recent = obj["non_cond_frame_outputs"]
            for k in sorted(recent)[:-KEEP_RECENT]:
                del recent[k]
        for tracked in s.frames_tracked_per_obj.values():
            for k in sorted(tracked)[:-KEEP_RECENT]:
                if k != 0:
                    del tracked[k]


def swap_mb() -> str:
    try:
        import subprocess
        out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        return out.split("used = ")[1].split("M")[0]
    except Exception:
        return "?"


def encode_mask(mask: np.ndarray) -> tuple[str, list[int] | None]:
    """Mask as a PNG with the mask in the alpha channel (canvas can use it directly), plus its box."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., 3] = mask.astype(np.uint8) * 255
    ok, buf = cv2.imencode(".png", rgba, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    box = mask_box(mask)
    return base64.b64encode(buf).decode(), None if box is None else [int(v) for v in box]


def decode_frame(data: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    pool: ThreadPoolExecutor = request.app["pool"]
    loop = asyncio.get_running_loop()
    ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024)
    await ws.prepare(request)
    await ws.send_str(json.dumps({"type": "loading"}))
    async with request.app["engine_lock"]:
        if request.app["engine"] is None:
            try:
                request.app["engine"] = await loop.run_in_executor(pool, lambda: Engine(512, True, "sam3"))
            except Exception as exc:
                await ws.send_str(json.dumps({"type": "error", "message": str(exc)}))
                await ws.close()
                return ws
    engine: Engine = request.app["engine"]
    await ws.send_str(json.dumps({"type": "hello", "detector": engine.detector_name}))
    prompt = None  # set by a "find" message; the next frame goes to SAM 3
    rec = None     # folder while recording: every frame (as sent) + mask + reply, for offline replay
    engine.tracking = False
    async for msg in ws:
        if msg.type == WSMsgType.TEXT:
            cmd = json.loads(msg.data)
            if cmd.get("type") == "find":
                prompt = cmd["prompt"].strip()
            elif cmd.get("type") == "stop":
                prompt, engine.tracking = None, False
                if engine.live3d is not None:
                    engine.live3d.reset()
            elif cmd.get("type") == "record":
                if cmd.get("on"):
                    rec = HERE.parent / "data" / "live_rec" / time.strftime("%Y%m%d-%H%M%S")
                    rec.mkdir(parents=True, exist_ok=True)
                    rec_i = 0
                    print(f"recording to {rec}", flush=True)
                else:
                    print(f"recorded {rec_i if rec else 0} frames to {rec}", flush=True)
                    rec = None
            elif cmd.get("type") == "curve":
                engine.curve = bool(cmd.get("on"))
            elif cmd.get("type") == "depthmodel":  # 3D options' depth at Find: dav2 | depthpro (next Find)
                if engine.live3d is not None and hasattr(engine.live3d, "use_depth"):
                    engine.live3d.use_depth(cmd.get("value", "dav2"))
            elif cmd.get("type") == "method":  # Wrap menu: hybrid | box | exp3 | exp5 | exp12 (next Find)
                engine.method = "exp12"
            elif cmd.get("type") == "extend":
                engine.mesh.extend = bool(cmd.get("on"))
            elif cmd.get("type") == "depth":
                if engine.torso is not None:
                    engine.torso.use_depth = bool(cmd.get("on"))
            elif cmd.get("type") == "texture":
                png = np.frombuffer(base64.b64decode(cmd["png"]), np.uint8)
                engine.texture = cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                engine.label = not cmd.get("tileable", True)
            continue
        if msg.type != WSMsgType.BINARY:
            continue
        t0 = time.perf_counter()
        frame = decode_frame(msg.data)
        if prompt:
            t1 = time.perf_counter()
            res = await loop.run_in_executor(pool, engine.find, frame, prompt)
            find_ms = (time.perf_counter() - t1) * 1000
            print(f"find '{prompt}': decode {(t1 - t0) * 1000:.0f} ms, {engine.detector_name} {res['sam3_ms']:.0f} ms, "
                  f"tracker start {res.get('start_ms', 0):.0f} ms, find total {find_ms:.0f} ms, "
                  f"swap used {swap_mb()} MB", flush=True)
            reply = {"type": "found" if res["found"] else "notfound", "prompt": prompt,
                     "sam3_ms": round(res["sam3_ms"]), "start_ms": round(res.get("start_ms", 0)),
                     "curve_ms": round(getattr(engine, "depth_ms", 0)) if engine.curve else 0}
            if res["found"]:
                reply.update(score=round(res["score"], 3), count=res["count"])
            prompt = None
        elif engine.tracking:
            res = await loop.run_in_executor(pool, engine.step, frame)
            reply = {"type": "track", "track_ms": round(res["track_ms"]), "mesh_ms": round(res["mesh_ms"]),
                     "shape": res.get("shape"), "depth_ms": round(res.get("depth_ms", 0)),
                     **{k: res[k] for k in ("pose_ms", "pose_ok", "turn_deg", "model") if k in res}}
            if engine.live3d is not None:
                l3 = engine.live3d
                reply["w3d"] = {"status": l3.status, "ms": round(res.get("w3d_ms", 0)),
                                "elapsed": round(time.time() - l3.started) if l3.started else 0, **l3.timings}
                if res.get("layer") is not None:
                    ok, buf = cv2.imencode(".png", cv2.cvtColor(res["layer"], cv2.COLOR_RGBA2BGRA),
                                           [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    reply["layer"] = base64.b64encode(buf).decode()
        else:
            res, reply = {}, {"type": "idle"}
        if "mask" in res:
            reply["mask"], reply["box"] = encode_mask(res["mask"])
            reply["area"] = round(float(res["mask"].mean()), 4)
        if res.get("uv") is not None:
            tiles = res.get("shape") in ("cylinder", "torso")  # shape coords are in texture tiles, mesh coords in pixels
            reply["uv"], reply["uv_shape"] = encode_uv(res["uv"], 256 if tiles else 8), list(res["uv"].shape[:2])
            reply["uv_kind"] = "tile" if tiles else "px"
        reply["server_ms"] = round((time.perf_counter() - t0) * 1000)
        if rec is not None:
            (rec / f"{rec_i:05d}.jpg").write_bytes(msg.data)
            meta = {k: v for k, v in reply.items() if k not in ("mask", "uv", "layer")}
            if "mask" in res:
                cv2.imwrite(str(rec / f"{rec_i:05d}_mask.png"), res["mask"].astype(np.uint8) * 255)
            if reply.get("type") in ("found", "notfound"):
                meta["prompt"] = reply.get("prompt")
            (rec / f"{rec_i:05d}.json").write_text(json.dumps(meta))
            rec_i += 1
        await ws.send_str(json.dumps(reply))
    engine.tracking = False
    return ws


async def index(request: web.Request) -> web.FileResponse:
    return web.FileResponse(HERE / "index.html")


async def save_video(request: web.Request) -> web.Response:
    """Save only explicitly recorded browser video to the user's Desktop."""
    origin = request.headers.get("Origin")
    if origin != f"http://{request.host}":
        raise web.HTTPForbidden(text="Recording must come from this page")
    mime = request.content_type.lower()
    suffix = {"video/webm": ".webm", "video/mp4": ".mp4"}.get(mime)
    if suffix is None:
        raise web.HTTPUnsupportedMediaType(text="Unsupported video format")
    data = await request.read()
    if not data:
        raise web.HTTPBadRequest(text="Recording is empty")
    path = Path.home() / "Desktop" / f"texture-recording-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}{suffix}"
    with path.open("xb") as output:
        output.write(data)
    return web.json_response({"filename": path.name})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--size", type=int, default=512, help="EdgeTAM input size (multiple of 256)")
    p.add_argument("--no-crop", action="store_true", help="track on the full frame instead of a crop")
    p.add_argument("--shapes", action="store_true",
                   help="experimental: cylinder for bottles/cups, turning torso template for shirts, instead of the hybrid for all")
    p.add_argument("--depthpro", action="store_true",
                   help="3D options use Depth Pro at Find (~13 s, as the experiments ran) instead of Depth Anything V2 Small")
    p.add_argument("--exp5", action="store_true",
                   help="teammate's Experiment 5: depth shell + PnP + surface memory (Depth Pro after Find)")
    p.add_argument("--sf3d", action="store_true", help="also build a full SF3D mesh after Find (slow, ~60 s)")
    p.add_argument("--detector", choices=["auto", "sam3", "efficientsam3"], default="auto",
                   help="auto = EfficientSAM3 when run from its Python 3.12 env with weights present, else SAM 3")
    args = p.parse_args()
    app = web.Application(client_max_size=300 * 1024 * 1024)
    app["engine"] = None
    app["engine_lock"] = asyncio.Lock()
    app["pool"] = ThreadPoolExecutor(max_workers=1)
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_post("/recording", save_video)
    print(f"open http://localhost:{args.port}", flush=True)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)  # local only


if __name__ == "__main__":
    main()
