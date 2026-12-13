"""EfficientSAM3 (distilled SAM 3, https://github.com/SimonZeng7108/efficientsam3) as the text detector.

Same detection head as SAM 3 but a small image encoder and text encoder; ~1 s per frame on the M3 Pro
vs ~2.3 s for SAM 3, and ~0.5 GB of weights instead of ~1.7 GB. Needs its own Python 3.12
environment and the repo + weights under realtime_tracking/data/ (see README, "Live camera demo").
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
REPO = DATA / "efficientsam3_repo" / "sam3"
WEIGHTS = DATA / "es3_weights"
VARIANTS = {  # name: (backbone_type, model_name, checkpoint)
    "tinyvit": ("tinyvit", "11m", "efficientsam3_tinyvit.pt"),      # best in our first-frame test
    "repvit": ("repvit", "m1.1", "efficientsam3_repvit.pt"),
    "efficientvit": ("efficientvit", "b1", "efficientsam3_efficientvit.pt"),
}


class EfficientSam3Detector:
    """detect(frame, prompt) -> (masks N x H x W bool, scores N, seconds), like Sam3Detector."""

    def __init__(self, device: torch.device, variant: str = "tinyvit", threshold: float = 0.3):
        # The distilled model is less confident than SAM 3; 0.3 found 23/24 clothing items vs 14/24 at 0.5.
        sys.path.insert(0, str(REPO))
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_efficientsam3_image_model

        backbone, name, ckpt = VARIANTS[variant]
        self.device = device
        self.model = build_efficientsam3_image_model(
            checkpoint_path=str(WEIGHTS / ckpt), backbone_type=backbone, model_name=name,
            text_encoder_type="MobileCLIP-S0", text_encoder_context_length=16, load_from_HF=False,
            device=str(device)).to(device).eval()
        self.processor = Sam3Processor(self.model, device=str(device), confidence_threshold=threshold)

    def detect(self, frame: np.ndarray, prompt: str) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        with torch.inference_mode():
            state = self.processor.set_image(Image.fromarray(frame))
            state = self.processor.set_text_prompt(prompt, state)
        masks = state["masks"][:, 0].cpu().numpy().astype(bool)
        scores = state["scores"].float().cpu().numpy()
        if self.device.type == "mps":
            torch.mps.synchronize()
        return masks, scores, time.perf_counter() - t0
