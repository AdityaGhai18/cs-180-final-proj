"""Convert a few Kubric MOVi-E validation scenes into data/kubric/<scene_id>/ (run once).

Runs ONLY in the throwaway environment, never in the project .venv:

    uv venv --python 3.12 data/.kubric_env
    uv pip install --python data/.kubric_env/bin/python tensorflow tensorflow-datasets gcsfs
    data/.kubric_env/bin/python scripts/convert_kubric.py --n 10

Source: the public bucket ``gs://kubric-public/tfds/movi_e/256x256/1.0.0`` (anonymous access).
The validation split is 64 TFRecord shards of about 110 MB holding 3 to 4 videos each (6.98 GB in
all). Shards are fetched one at a time with gcsfs, in order, into ``data/kubric_raw/`` until
``--n`` scenes have been converted; ``--max-gb`` (default 1.5) is a hard cap on the bytes
fetched, and the script stops there with whatever it has converted. Nothing is deleted:
re-running reuses shards already on disk.

Scene selection (``select_instance``): one dynamic instance with at least 5% of the frame in
frame 0 and at least 3% on average, and which moves at least 1 m in the world. Its
segmentation id is ``instance index + 1``.

Output per scene (``scene_id = movi_e_<video_name>``)::

    rgb/{t:06d}.png          8-bit RGB
    mask.npz   mask          (T,H,W) bool, the chosen instance
    depth.npz  depth         (T,H,W) float32 metres along the optical axis (NaN: none); the
                             whole scene, not only the object
    object_coordinates.npz   (T,H,W,3) uint16 Kubric object coordinates of the chosen instance
                             (0 elsewhere); kept as a record, not used by the loader
    K.json                   wrap3d Intrinsics: fx = fy = focal_length / sensor_width * W,
                             principal point at the image centre ((W-1)/2, pixel-centre convention)
    poses.json               4x4 lists per frame: T_cam_obj, T_cam_world (OpenCV axes), T_world_obj
    scene.json               id, n_frames, fps, diameter (3D box diagonal), instance, provenance

Kubric specifics handled here, each checked against the data (the floor of shard 0's scenes
reconstructs to world z = 0 only with these):
  * ``depth`` is uint16 scaled into ``metadata.depth_range`` and is the Euclidean distance to the
    camera centre, so it is divided by sqrt(1 + ((u-cx)/fx)^2 + ((v-cy)/fy)^2) to get Z.
  * Kubric/Blender cameras look down -z with y up; OpenCV's look down +z with y down, so
    T_world_cam_cv = T_world_cam_blender @ diag(1, -1, -1).
  * Quaternions are (w, x, y, z). Instance poses are ``positions`` and ``quaternions``.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

BUCKET = "kubric-public/tfds/movi_e/{res}/1.0.0"
FPS = 12.0
MIN_AREA0, MIN_AREA_MEAN, MIN_TRAVEL_M = 0.05, 0.03, 1.0
ROOT = Path(__file__).resolve().parents[1] / "data"


# ---------------------------------------------------------------- pure helpers (numpy only)

def quat_to_matrix(q) -> np.ndarray:
    """(w, x, y, z) quaternion (normalised here) -> 3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_matrix(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(t, float).reshape(3)
    return T


def inv_pose(T: np.ndarray) -> np.ndarray:
    return pose_matrix(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def opencv_T_cam_world(position, quaternion) -> np.ndarray:
    """World -> camera transform with OpenCV axes from a Kubric (Blender-convention) camera."""
    T_world_cam = pose_matrix(quat_to_matrix(quaternion), position) @ np.diag([1.0, -1.0, -1.0, 1.0])
    return inv_pose(T_world_cam)


def intrinsics_dict(focal_length: float, sensor_width: float, width: int, height: int) -> dict:
    f = float(focal_length) / float(sensor_width) * width
    return {"fx": f, "fy": f, "cx": (width - 1) / 2, "cy": (height - 1) / 2,
            "width": int(width), "height": int(height)}


def decode_depth(raw: np.ndarray, depth_range) -> np.ndarray:
    lo, hi = (float(v) for v in depth_range)
    return lo + raw.astype(np.float64) / 65535.0 * (hi - lo)


def euclidean_to_z(dist: np.ndarray, K: dict) -> np.ndarray:
    """Distance to the camera centre -> distance along the optical axis, for (..., H, W) maps."""
    h, w = dist.shape[-2:]
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    return dist / np.sqrt(1.0 + ((u - K["cx"]) / K["fx"]) ** 2 + ((v - K["cy"]) / K["fy"]) ** 2)


def select_instance(seg: np.ndarray, positions: np.ndarray, is_dynamic: np.ndarray):
    """Index of the largest dynamic instance that is big, in view and moving; else None.

    ``seg`` (T,H,W) holds ids ``index + 1`` (0 = background); ``positions`` (N,T,3) world metres.
    """
    best, best_area = None, 0.0
    for i in range(positions.shape[0]):
        if not is_dynamic[i]:
            continue
        area = (seg == i + 1).mean(axis=(1, 2))
        travel = float(np.linalg.norm(positions[i] - positions[i, 0], axis=1).max())
        if area[0] >= MIN_AREA0 and area.mean() >= MIN_AREA_MEAN and travel >= MIN_TRAVEL_M \
                and area.mean() > best_area:
            best, best_area = i, float(area.mean())
    return best


def _png_bytes(img: np.ndarray) -> bytes:
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def write_pngs(out_dir, rgb: np.ndarray) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for t, img in enumerate(rgb):
        (out_dir / f"{t:06d}.png").write_bytes(_png_bytes(np.ascontiguousarray(img, np.uint8)))


def write_scene(out_dir, *, scene_id: str, rgb, mask, z_depth, object_coordinates, K: dict,
                T_cam_obj, T_cam_world, T_world_obj, info: dict) -> Path:
    """Write one converted scene in the layout the loader reads; returns ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_pngs(out / "rgb", np.asarray(rgb))
    np.savez_compressed(out / "mask.npz", mask=np.asarray(mask, bool))
    np.savez_compressed(out / "depth.npz", depth=np.asarray(z_depth, np.float32))
    if object_coordinates is not None:
        np.savez_compressed(out / "object_coordinates.npz",
                            object_coordinates=np.asarray(object_coordinates, np.uint16))
    (out / "K.json").write_text(json.dumps(
        {**K, "dist": [], "source": "dataset",
         "note": "kubric camera metadata: fx = focal_length / sensor_width * W"}, indent=2))
    (out / "poses.json").write_text(json.dumps({
        "T_cam_obj": np.asarray(T_cam_obj).tolist(),
        "T_cam_world": np.asarray(T_cam_world).tolist(),
        "T_world_obj": np.asarray(T_world_obj).tolist(),
    }))
    (out / "scene.json").write_text(json.dumps(
        {"id": scene_id, "n_frames": int(len(rgb)), **info}, indent=2))
    return out


# ---------------------------------------------------------------- TFDS reading (needs TF)

def convert_example(ex: dict, shard_name: str):
    """One decoded TFDS example -> ``(scene_id, kwargs for write_scene)``, or None if unsuitable."""
    seg = ex["segmentations"][..., 0]
    inst, cam, md = ex["instances"], ex["camera"], ex["metadata"]
    idx = select_instance(seg, inst["positions"], inst["is_dynamic"])
    if idx is None:
        return None
    T, H, W = seg.shape
    K = intrinsics_dict(cam["focal_length"], cam["sensor_width"], W, H)
    z = euclidean_to_z(decode_depth(ex["depth"][..., 0], md["depth_range"]), K).astype(np.float32)
    T_cw = np.stack([opencv_T_cam_world(cam["positions"][t], cam["quaternions"][t]) for t in range(T)])
    T_wo = np.stack([pose_matrix(quat_to_matrix(inst["quaternions"][idx, t]), inst["positions"][idx, t])
                     for t in range(T)])
    T_co = np.einsum("tij,tjk->tik", T_cw, T_wo)
    mask = seg == idx + 1
    corners = inst["bboxes_3d"][idx, 0]
    diameter = float(max(np.linalg.norm(a - b) for a in corners for b in corners))

    # The pose must agree with the depth: every object pixel, taken to the object frame, lies
    # within the object's bounding box (centre to farthest corner is at most the diagonal).
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    worst = 0.0
    for t in (0, T // 2, T - 1):
        m = mask[t] & np.isfinite(z[t])
        Z = z[t][m]
        P = np.stack([(u[m] - K["cx"]) / K["fx"] * Z, (v[m] - K["cy"]) / K["fy"] * Z, Z], 1)
        X = (P - T_co[t][:3, 3]) @ T_co[t][:3, :3]
        worst = max(worst, float(np.linalg.norm(X, axis=1).max()))
    if worst > diameter:
        print(f"  skip: depth and pose disagree (object-frame radius {worst:.2f} > "
              f"diameter {diameter:.2f})")
        return None

    video = md["video_name"].decode() if isinstance(md["video_name"], bytes) else str(md["video_name"])
    scene_id = f"movi_e_{video}"
    oc = np.where(mask[..., None], ex["object_coordinates"], 0).astype(np.uint16)
    info = {
        "fps": FPS, "diameter": diameter, "instance": int(idx), "video_name": video,
        "asset_id": inst["asset_id"][idx].decode() if isinstance(inst["asset_id"][idx], bytes)
        else str(inst["asset_id"][idx]),
        "mask_area_frame0": float(mask[0].mean()), "mask_area_mean": float(mask.mean(axis=(1, 2)).mean()),
        "world_travel_m": float(np.linalg.norm(inst["positions"][idx] - inst["positions"][idx, 0],
                                               axis=1).max()),
        "object_frame_radius_check": worst,
        "source": f"gs://kubric-public/tfds/movi_e/256x256/1.0.0 validation, {shard_name}",
        "depth_note": "z-depth (Euclidean distance divided by sqrt(1 + x^2 + y^2))",
    }
    return scene_id, dict(scene_id=scene_id, rgb=ex["video"], mask=mask, z_depth=z,
                          object_coordinates=oc, K=K, T_cam_obj=T_co, T_cam_world=T_cw,
                          T_world_obj=T_wo, info=info)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=10, help="scenes to convert")
    ap.add_argument("--res", default="256x256", choices=["128x128", "256x256"])
    ap.add_argument("--out", type=Path, default=ROOT / "kubric")
    ap.add_argument("--raw", type=Path, default=ROOT / "kubric_raw")
    ap.add_argument("--max-gb", type=float, default=1.5, help="hard cap on bytes fetched")
    ap.add_argument("--list", action="store_true", help="list validation shard sizes, fetch nothing")
    args = ap.parse_args(argv)

    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import gcsfs
    fs = gcsfs.GCSFileSystem(token="anon")
    base = BUCKET.format(res=args.res)
    shards = sorted((f["name"], f["size"]) for f in fs.ls(base, detail=True)
                    if "-validation.tfrecord-" in f["name"])
    if args.list:
        for name, size in shards:
            print(f"{name.rsplit('/', 1)[1]}  {size}")
        print(f"{len(shards)} validation shards, {sum(s for _, s in shards)} bytes")
        return 0

    import tensorflow_datasets as tfds
    raw = args.raw / "movi_e" / args.res / "1.0.0"
    raw.mkdir(parents=True, exist_ok=True)
    cap = int(args.max_gb * 1e9)
    fetched = sum(p.stat().st_size for p in raw.iterdir() if p.is_file())
    for meta in ("dataset_info.json", "features.json"):
        if not (raw / meta).exists():
            fs.get(f"{base}/{meta}", str(raw / meta))
    builder = tfds.builder_from_directory(str(raw))
    lengths = [int(n) for n in builder.info.splits["validation"].shard_lengths]
    done = []
    args.out.mkdir(parents=True, exist_ok=True)
    start = 0
    for k, (name, size) in enumerate(shards):
        if len(done) >= args.n:
            break
        local = raw / name.rsplit("/", 1)[1]
        if not local.exists():
            if fetched + size > cap:
                print(f"stop: fetching {local.name} ({size} B) would exceed --max-gb {args.max_gb}")
                break
            print(f"fetch {local.name} ({size / 1e6:.0f} MB)", flush=True)
            fs.get(name, str(local))
            fetched += size
        lo, hi = start, start + lengths[k]
        start = hi
        ds = builder.as_dataset(split=f"validation[{lo}:{hi}]",
                                read_config=tfds.ReadConfig(interleave_cycle_length=1))
        for ex in tfds.as_numpy(ds):
            if len(done) >= args.n:
                break
            vid = ex["metadata"]["video_name"]
            res = convert_example(ex, local.name)
            if res is None:
                print(f"  {vid}: no large moving instance")
                continue
            scene_id, kw = res
            write_scene(args.out / scene_id, **kw)
            done.append(scene_id)
            i = kw["info"]
            print(f"  {scene_id}: instance {i['instance']} area0 {i['mask_area_frame0']:.3f} "
                  f"travel {i['world_travel_m']:.1f} m", flush=True)
    print(f"converted {len(done)} scenes; {fetched / 1e6:.0f} MB on disk in {raw}")
    print("ids:", " ".join(done))
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
