"""Depth Pro on one frame, in its own process (so the ~13 s load + run never stalls tracking).

    python live/depthpro_cli.py frame.png out.npz      # writes depth (H x W, metres) and focal_px
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "geometry_ref" / "geometry"))
from wrap3d.depth import DepthModel  # noqa: E402

t0 = time.time()
frame = np.array(Image.open(sys.argv[1]).convert("RGB"))
r = DepthModel.load("depthpro").predict(frame)
tmp = sys.argv[2] + ".tmp.npz"
np.savez(tmp, depth=r.depth, focal_px=r.focal_px, ms=r.ms)
Path(tmp).rename(sys.argv[2])  # appears only when complete
print(f"depthpro: {time.time() - t0:.1f}s (model {r.ms:.0f} ms), focal {r.focal_px:.0f} px", flush=True)
