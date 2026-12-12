"""Drive a running live server like the page does, from a DAVIS clip instead of the camera.

    .venv/bin/python realtime_tracking/live/server.py &
    .venv/bin/python realtime_tracking/live/replay_client.py --clip car-roundabout --prompt "a car"

Sends the texture, a Find on the first frame, then one JPEG at a time (each sent when the
previous reply arrives, as the page does), and prints per-frame server timings and 3D status.
The clip is played at the server's own speed (no frames are skipped), so the motion between
frames is the clip's, not the camera's. ``--loops`` repeats the clip forwards and back.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np

from bench_grow import load_clip

ROOT = Path(__file__).resolve().parents[2]


async def main():
    import aiohttp
    p = argparse.ArgumentParser()
    p.add_argument("--clip", default="car-roundabout")
    p.add_argument("--prompt", default="a car")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--wrap", default="fastgrow")
    p.add_argument("--loops", type=int, default=1)
    p.add_argument("--step", type=int, default=1, help="use every n-th frame of the clip")
    p.add_argument("--limit", type=int, default=0, help="at most this many frames")
    p.add_argument("--out", default=None)
    p.add_argument("--idle", type=float, default=0.0,
                   help="seconds of camera frames (the first frame, at ~15 fps) before Find, as a person would")
    p.add_argument("--save", default=None, help="folder for the composited frames (JPEG)")
    p.add_argument("--save-masks", default=None,
                   help="folder for the server's masks (PNG per frame), for bench_grow.py --masks")
    p.add_argument("--texture", default="orange", choices=["orange", "checker"])
    args = p.parse_args()
    frames, _ = load_clip(args.clip, 1, args.width, args.step, args.limit)
    seq = []
    for k in range(args.loops):
        seq += frames if k % 2 == 0 else frames[::-1]
    tex = cv2.imread(str(ROOT / "data" / "textures" / "procedural_orange_peel.png"))
    if args.texture == "checker":  # the page's checker: 4x4 squares of 64 px
        yy, xx = np.mgrid[:256, :256] // 64
        tex = np.where(((xx + yy) % 2 == 1)[..., None], 17, 245).astype(np.uint8).repeat(3, 2)
    ok, png = cv2.imencode(".png", tex)
    rows = []
    for d in (args.save, args.save_masks):
        if d:
            Path(d).mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession() as s:
        t_conn = time.perf_counter()
        async with s.ws_connect(f"http://localhost:{args.port}/ws", max_msg_size=64 * 1024 * 1024) as ws:
            while True:
                r = json.loads((await ws.receive()).data)
                if r["type"] == "hello":
                    print(f"hello after {time.perf_counter() - t_conn:.1f} s: {r}")
                    break
                if r["type"] == "error":
                    raise SystemExit(r["message"])
            await ws.send_str(json.dumps({"type": "texture", "tileable": True, "png": base64.b64encode(png).decode()}))
            await ws.send_str(json.dumps({"type": "method", "value": args.wrap}))
            ok, jpg0 = cv2.imencode(".jpg", cv2.cvtColor(seq[0], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
            t_idle = time.perf_counter()
            while time.perf_counter() - t_idle < args.idle:
                await ws.send_bytes(jpg0.tobytes())
                await ws.receive()
                await asyncio.sleep(1 / 15)
            await ws.send_str(json.dumps({"type": "find", "prompt": args.prompt}))
            t0 = time.perf_counter()
            for i, f in enumerate(seq):
                ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
                ts = time.perf_counter()
                await ws.send_bytes(jpg.tobytes())
                r = json.loads((await ws.receive()).data)
                rtt = (time.perf_counter() - ts) * 1e3
                w = r.get("w3d", {})
                row = {"i": i, "type": r["type"], "rtt": round(rtt), "server_ms": r.get("server_ms"),
                       "track_ms": r.get("track_ms"), "w3d_ms": w.get("ms"), "encode_ms": r.get("encode_ms"),
                       "status": w.get("status"), "coverage": w.get("coverage"),
                       "model_coverage": w.get("model_coverage"), "faces": w.get("faces"),
                       "grown": w.get("extended"), "layer": "layer" in r, "w3d": w}
                if r["type"] in ("found", "notfound"):
                    row.update(sam3_ms=r.get("sam3_ms"), score=r.get("score"))
                rows.append(row)
                if args.save_masks and "mask" in r:
                    m = cv2.imdecode(np.frombuffer(base64.b64decode(r["mask"]), np.uint8), cv2.IMREAD_UNCHANGED)[..., 3]
                    cv2.imwrite(f"{args.save_masks}/{i:05d}.png", m)
                if args.save:
                    out = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
                    if "layer" in r:
                        lay = cv2.imdecode(np.frombuffer(base64.b64decode(r["layer"]), np.uint8), cv2.IMREAD_UNCHANGED)
                        a = lay[..., 3:4].astype(np.float32) / 255
                        out = (out * (1 - a) + lay[..., :3] * a).astype(np.uint8)
                    if "mask" in r:
                        m = cv2.imdecode(np.frombuffer(base64.b64decode(r["mask"]), np.uint8), cv2.IMREAD_UNCHANGED)[..., 3]
                        cs, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(out, cs, -1, (0, 255, 0), 1)
                    cv2.imwrite(f"{args.save}/{i:05d}.jpg", out)
                print(json.dumps(row), flush=True)
            wall = time.perf_counter() - t0
    tr = [r for r in rows if r["type"] == "track"]
    rtts = np.array([r["rtt"] for r in tr[2:]]) if len(tr) > 2 else np.array([np.nan])
    cov = [r["coverage"] for r in tr if r["coverage"] is not None]
    summary = {"frames": len(rows), "wall_s": round(wall, 2), "fps": round(len(rows) / wall, 1),
               "rtt_median": float(np.median(rtts)), "rtt_p95": float(np.percentile(rtts, 95)),
               "track_ms_median": float(np.median([r["track_ms"] for r in tr])),
               "w3d_ms_median": float(np.median([r["w3d_ms"] or 0 for r in tr])),
               "encode_ms_median": float(np.median([r["encode_ms"] or 0 for r in tr])),
               "coverage_mean": float(np.mean(cov)) if cov else None,
               "coverage_last10": float(np.mean(cov[-10:])) if cov else None}
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
