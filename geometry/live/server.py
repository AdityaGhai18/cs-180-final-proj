"""Local web server for the live texture-wrapping demo.

Run from the repo root (models load in the background; the page says when it is ready):

    .venv/bin/python geometry/live/server.py            # then open http://localhost:8765

The browser captures the webcam (or plays a demo clip), sends each frame to ``POST /frame``
as a JPEG, and draws the textured JPEG it gets back. Only one frame is in flight at a
time, so a slow frame makes the client skip frames, as a live camera would.
"""
from __future__ import annotations

import os

# set before torch / Open3D / wrap3d load (see geometry/README.md)
os.environ.setdefault("WRAP3D_GPU", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("KMP_INIT_AT_FORK", "FALSE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from flask import Flask, Response, abort, jsonify, request, send_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import GEOMETRY, REPO, Engine  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
DEMO_DIR = GEOMETRY / "data" / "cache" / "live_demo"
DEMO_FRAMES = REPO / "realtime_tracking" / "data" / "ref_davis17" / "JPEGImages" / "480p"
MAX_UPLOAD = 12 * 1024 * 1024

OWNER_TIMEOUT_S = 3.0        # a tab that sent nothing for this long gives up the session

app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
engine: Engine | None = None

# One tab drives the session: two tabs sending frames would interleave two cameras into
# one tracker (and lock on to the other tab's frame). Each page sends a random X-Client id.
_owner = {"id": None, "seen": 0.0}
_owner_lock = threading.Lock()


def _claim(force: bool = False) -> bool:
    """True if this request's client owns (or may take) the session."""
    cid = request.headers.get("X-Client", "")
    now = time.monotonic()
    with _owner_lock:
        cur = _owner["id"]
        if force or cur is None or cur == cid or now - _owner["seen"] > OWNER_TIMEOUT_S:
            changed = cur is not None and cur != cid
            _owner["id"], _owner["seen"] = cid, now
        else:
            return False
    if changed:
        engine.reset()                  # the old tab's tracker does not fit this camera
    return True


def _in_use():
    return jsonify({"error": "This session is being used in another browser tab.",
                    "in_use": True, **_status()}), 409


def _status() -> dict:
    d = engine.status.as_dict()
    d["settings"] = vars(engine.settings)
    d["textures"] = list(engine.textures)
    return d


@app.get("/")
def index():
    return send_file(STATIC / "index.html")


@app.get("/status")
def status():
    return jsonify(_status())


@app.post("/frame")
def frame():
    if not _claim():
        return _in_use()
    t0 = time.perf_counter()
    buf = np.frombuffer(request.get_data(), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR) if len(buf) else None
    if bgr is None:
        abort(400, "body must be a JPEG or PNG image")
    t1 = time.perf_counter()
    out = engine.submit(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    t2 = time.perf_counter()
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 85])
    t3 = time.perf_counter()
    st = _status()
    st["server_ms"] = {"decode": (t1 - t0) * 1e3, "engine": (t2 - t1) * 1e3,
                       "encode": (t3 - t2) * 1e3}
    resp = Response(enc.tobytes(), mimetype="image/jpeg")
    resp.headers["X-Status"] = json.dumps(st)          # ASCII-escaped, safe in a header
    resp.headers["Cache-Control"] = "no-store"
    return resp


def _point(body: dict):
    p = body.get("point")
    if p is None:
        return None
    x, y = float(p[0]), float(p[1])
    if not (0 <= x <= 1 and 0 <= y <= 1):
        abort(400, "point must be normalized (x, y) in [0, 1]")
    return x, y


@app.post("/lock")
def lock():
    if not _claim():
        return _in_use()
    body = request.get_json(force=True, silent=True) or {}
    err = engine.lock(str(body.get("prompt", "")), _point(body))
    return jsonify({"error": err, **_status()}), (400 if err else 202)


@app.post("/select")
def select():
    if not _claim():
        return _in_use()
    body = request.get_json(force=True, silent=True) or {}
    err = engine.select(body.get("index"), _point(body))
    return jsonify({"error": err, **_status()}), (400 if err else 200)


@app.post("/reset")
def reset():
    if not _claim():
        return _in_use()
    engine.reset()
    return jsonify(_status())


@app.post("/claim")
def claim():
    """Take the session over from another tab."""
    _claim(force=True)
    return jsonify(_status())


@app.post("/settings")
def settings():
    body = request.get_json(force=True, silent=True) or {}
    s = engine.settings
    if "texture" in body and body["texture"] in engine.textures:
        s.texture = body["texture"]
    if "scale" in body:
        s.scale = float(np.clip(float(body["scale"]), 0.1, 10.0))
    if "opacity" in body:
        s.opacity = float(np.clip(float(body["opacity"]), 0.0, 1.0))
    if "show_points" in body:
        s.show_points = bool(body["show_points"])
    if "tracker" in body:
        err = engine.set_tracker(str(body["tracker"]))
        if err:
            return jsonify(error=err, **_status()), 400
    if "depth_model" in body:
        err = engine.set_depth_model(str(body["depth_model"]))
        if err:
            return jsonify(error=err, **_status()), 400
    return jsonify(_status())


@app.post("/texture")
def texture():
    f = request.files.get("file")
    if f is None:
        abort(400, "upload an image as 'file'")
    bgr = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        abort(400, "not an image OpenCV can read")
    h, w = bgr.shape[:2]
    s = 1024 / max(h, w)
    if s < 1:
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    name = Path(f.filename or "upload").stem[:40] or "upload"
    engine.textures[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    engine.settings.texture = name
    return jsonify(_status())


@app.get("/demo/<clip>.mp4")
def demo(clip: str):
    """A DAVIS clip as an H.264 loop for trying the demo without a webcam."""
    if not clip.replace("-", "").isalnum():
        abort(404)
    src = DEMO_FRAMES / clip
    out = DEMO_DIR / f"{clip}.mp4"
    if not out.exists():
        if not src.is_dir():
            abort(404, f"no frames for {clip} under {DEMO_FRAMES}")
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "24", "-i",
                        str(src / "%05d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(out)], check=True)
    return send_file(out, mimetype="video/mp4")


@app.get("/demos")
def demos():
    names = sorted(p.name for p in DEMO_FRAMES.iterdir() if p.is_dir()) if DEMO_FRAMES.is_dir() else []
    return jsonify(names)


def main() -> None:
    global engine
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default=None, help="torch device for SAM 3 and the depth model")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    logging.getLogger("wrap3d.keyframes").setLevel(logging.WARNING)   # per-frame relocalization
    engine = Engine(device=a.device)
    print(f"Live texture wrapping: http://localhost:{a.port}", flush=True)
    app.run(host=a.host, port=a.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
