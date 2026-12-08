"""Full 3D mesh (back side included) of the masked object, with Stable Fast 3D (SF3D).

Runs in its own environment (data/sf3d_venv; SF3D pins transformers 4.42 and numpy 1.26):

    data/sf3d_venv/bin/python live/sf3d_cli.py frame.png mask.png out.glb
    data/sf3d_venv/bin/python live/sf3d_cli.py --serve    # stays loaded; one "frame mask out" per stdin line

On the CPU: SF3D runs out of GPU memory on an 18 GB Mac even with chunked attention.
About 30 s cold (load + first run) on an M3 Pro.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1] / "data" / "sf3d_repo"
sys.path.insert(0, str(REPO))
from sf3d.system import SF3D  # noqa: E402
from sf3d.utils import resize_foreground  # noqa: E402


def load():
    model = SF3D.from_pretrained("stabilityai/stable-fast-3d", config_name="config.yaml",
                                 weight_name="model.safetensors")
    return model.to("cpu").eval()


def run(model, frame, mask, out):
    img = np.array(Image.open(frame).convert("RGB"))
    m = np.array(Image.open(mask).convert("L")) > 127
    rgba = Image.fromarray(np.dstack([img, (m * 255).astype(np.uint8)]), "RGBA")
    t0 = time.time()
    with torch.no_grad():
        mesh, _ = model.run_image(resize_foreground(rgba, 0.85), bake_resolution=512, remesh="none", vertex_count=-1)
    mesh.export(out + ".tmp.glb", include_normals=True)
    Path(out + ".tmp.glb").rename(out)  # appears only when complete
    print(f"sf3d: {time.time() - t0:.1f}s, {len(mesh.vertices)} vertices -> {out}", flush=True)


def main():
    model = load()
    if sys.argv[1:2] == ["--serve"]:
        print("sf3d ready", flush=True)
        for line in sys.stdin:
            parts = line.split()
            if len(parts) == 3:
                try:
                    run(model, *parts)
                except Exception as e:  # keep serving
                    print(f"sf3d failed: {e}", flush=True)
    else:
        run(model, *sys.argv[1:4])


if __name__ == "__main__":
    main()
