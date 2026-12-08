"""Training samples for accumulated DIS errors and autoregressive rollouts."""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from corrector.data import DavisPairs, letterbox


def torch_backward_warp(mask: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Differentiably sample BCHW masks using BxHxWx2 current-to-previous pixel flow."""
    _, _, h, w = mask.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=mask.device), torch.arange(w, device=mask.device), indexing="ij")
    x = (xs[None] + flow[..., 0]) * (2.0 / max(w - 1, 1)) - 1
    y = (ys[None] + flow[..., 1]) * (2.0 / max(h - 1, 1)) - 1
    return F.grid_sample(mask, torch.stack((x, y), -1), mode="bilinear", padding_mode="zeros", align_corners=True)


class SequenceSamples(Dataset):
    """Samples only from the fitting split; no future annotation becomes a model input."""

    def __init__(self, root: Path, videos: list[str], size: int = 256, mode: str = "accumulated", length: int = 3):
        if mode not in ("accumulated", "recursive") or length < 1:
            raise ValueError("invalid sequence mode or length")
        self.root, self.size, self.mode, self.length = root, size, mode, length
        base = DavisPairs(root, videos, size, role="train")
        self.files = {}
        self.positions = {}
        for video in videos:
            files = sorted((root / "JPEGImages/480p" / video).glob("*.jpg"))
            labels = sorted((root / "Annotations/480p" / video).glob("*.png"))
            self.files[video] = (files, labels)
            self.positions[video] = {p.stem: i for i, p in enumerate(files)}
        self.samples = []
        for video, prev, _, _, _, obj in base.pairs:
            start = self.positions[video][prev.stem]
            if mode == "accumulated" or start + length < len(self.files[video][0]):
                self.samples.append((video, start, obj))
        if not self.samples:
            raise ValueError("No suitable sequence samples")

    def __len__(self):
        return len(self.samples)

    def _load(self, video, idx, obj):
        frames, masks = self.files[video]
        rgb, box = letterbox(np.asarray(Image.open(frames[idx]).convert("RGB")), self.size)
        labels = np.asarray(Image.open(masks[idx]))
        target, _ = letterbox((labels == obj).astype(np.uint8), self.size, is_mask=True)
        void, _ = letterbox((labels == 255).astype(np.uint8), self.size, is_mask=True)
        padding = np.zeros((self.size, self.size), dtype=np.float32)
        top, left, h, w = box
        padding[top:top+h, left:left+w] = 1
        return rgb, target.astype(np.float32), padding * (void == 0), padding

    def __getitem__(self, index):
        cv2.setNumThreads(1)
        video, start, obj = self.samples[index]
        if self.mode == "accumulated":
            # Half of the examples remain clean one-step warps; longer examples use actual DIS errors.
            end = start + 1
            horizon = 1 if np.random.random() < 0.5 else int(np.random.choice([2, 3, 5, 10, 20]))
            start = max(0, end - horizon)
            # If the object was not visible at the proposed start, return to the known-visible previous frame.
            first_labels = np.asarray(Image.open(self.files[video][1][start]))
            if not np.any(first_labels == obj):
                start = end - 1
            length = end - start
        else:
            length = self.length
        previous, initial, _, _ = self._load(video, start, obj)
        initial_rgb = torch.from_numpy(previous.copy()).permute(2, 0, 1).float() / 255
        gray_prev = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
        estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        maps_x, maps_y = np.meshgrid(np.arange(self.size, dtype=np.float32), np.arange(self.size, dtype=np.float32))
        prior = initial.copy()
        rgb_list, flow_list, target_list, valid_list, padding_list = [], [], [], [], []
        for idx in range(start + 1, start + length + 1):
            rgb, target, valid, padding = self._load(video, idx, obj)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            flow = estimator.calc(gray, gray_prev, None)
            prior = cv2.remap(prior, maps_x + flow[..., 0], maps_y + flow[..., 1], cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0) * padding
            rgb_list.append(torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255)
            flow_list.append(torch.from_numpy(flow.copy()))
            target_list.append(torch.from_numpy(target[None].copy()))
            valid_list.append(torch.from_numpy(valid[None].copy()))
            padding_list.append(torch.from_numpy(padding[None].copy()))
            gray_prev = gray
        if self.mode == "accumulated":
            return {"rgb": rgb_list[-1], "prior": torch.from_numpy(prior[None].copy()),
                    "target": target_list[-1], "valid": valid_list[-1], "video": video}
        return {"rgb": torch.stack(rgb_list), "flow": torch.stack(flow_list),
                "target": torch.stack(target_list), "valid": torch.stack(valid_list),
                "padding": torch.stack(padding_list), "initial": torch.from_numpy(initial[None].copy()),
                "initial_rgb": initial_rgb, "video": video}


class NativeSequenceSamples(SequenceSamples):
    """Autoregressive sequences at native DAVIS 480p resolution; use batch size 1."""
    def __init__(self, root: Path, videos: list[str], length: int = 3):
        super().__init__(root, videos, size=256, mode='recursive', length=length)

    def __getitem__(self, index):
        cv2.setNumThreads(1)
        video, start, obj = self.samples[index]
        frames, masks = self.files[video]
        def read(i):
            rgb = np.asarray(Image.open(frames[i]).convert('RGB')).copy()
            labels = np.asarray(Image.open(masks[i]))
            if labels.shape != rgb.shape[:2]: raise ValueError(f'{video}: mismatched dimensions')
            return rgb, labels
        previous, first_label = read(start)
        initial = (first_label == obj).astype(np.float32)
        initial_rgb = torch.from_numpy(previous.copy()).permute(2,0,1).float()/255
        gray_previous = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
        estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        rgbs, flows, targets, valids, paddings = [], [], [], [], []
        for idx in range(start+1,start+self.length+1):
            rgb, labels = read(idx)
            if rgb.shape != previous.shape: raise ValueError(f'{video}: changing dimensions')
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            flow = estimator.calc(gray, gray_previous, None)
            rgbs.append(torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255)
            flows.append(torch.from_numpy(flow.copy()))
            targets.append(torch.from_numpy((labels == obj).astype(np.float32)[None]))
            valids.append(torch.from_numpy((labels != 255).astype(np.float32)[None]))
            paddings.append(torch.ones((1,*labels.shape), dtype=torch.float32))
            gray_previous = gray
        return {'rgb':torch.stack(rgbs), 'flow':torch.stack(flows), 'target':torch.stack(targets),
                'valid':torch.stack(valids), 'padding':torch.stack(paddings),
                'initial':torch.from_numpy(initial[None]), 'initial_rgb':initial_rgb, 'video':video}
