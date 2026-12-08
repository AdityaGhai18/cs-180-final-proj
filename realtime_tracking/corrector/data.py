"""DAVIS 2017 training pairs. DIS is computed on demand at letterboxed resolution."""
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


# All five are official 2017 train videos, withheld at video level from model fitting.
DEV_VIDEOS = ("breakdance-flare", "car-turn", "dog-agility", "dancing", "bmx-bumps")


def split_videos(root: Path) -> tuple[list[str], list[str]]:
    train = (root / "ImageSets/2017/train.txt").read_text().split()
    val = (root / "ImageSets/2017/val.txt").read_text().split()
    if not train or not val or len(train) != len(set(train)) or len(val) != len(set(val)):
        raise ValueError("DAVIS splits must be nonempty and contain no duplicate video names")
    if set(train) & set(val) or not set(DEV_VIDEOS) <= set(train):
        raise ValueError("Invalid DAVIS train/validation split or missing dev videos")
    return [v for v in train if v not in DEV_VIDEOS], list(DEV_VIDEOS)


def letterbox(image: np.ndarray, size: int, is_mask: bool = False):
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.zeros((size, size) + image.shape[2:], dtype=image.dtype)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, (top, left, nh, nw)


def pairs_for_videos(root: Path, videos: list[str]):
    pairs = []
    for video in videos:
        images = sorted((root / "JPEGImages/480p" / video).glob("*.jpg"))
        masks = sorted((root / "Annotations/480p" / video).glob("*.png"))
        if len(images) < 2 or [p.stem for p in images] != [p.stem for p in masks]:
            raise ValueError(f"Missing or mismatched frames/masks for {video}")
        for i in range(1, len(images)):
            labels = np.asarray(Image.open(masks[i - 1]))
            # DAVIS palette index 255 is void, not a foreground instance.
            ids = [int(x) for x in np.unique(labels) if 0 < int(x) < 255]
            pairs.extend((video, images[i - 1], images[i], masks[i - 1], masks[i], obj) for obj in ids)
    return pairs


class DavisPairs(Dataset):
    def __init__(self, root: Path, videos: list[str], size: int = 256, role: str = "train"):
        train, dev = split_videos(root)
        if role not in ("train", "dev"):
            raise ValueError("role must be 'train' or 'dev'")
        allowed = set(train if role == "train" else dev)
        unexpected = set(videos) - allowed
        if unexpected:
            raise ValueError(f"Videos not allowed in {role} split: {sorted(unexpected)}")
        self.pairs = pairs_for_videos(root, videos)
        self.size = size
        self.role = role
        if not self.pairs:
            raise ValueError("No training frame pairs found")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        cv2.setNumThreads(1)
        video, prev_path, cur_path, prev_label_path, cur_label_path, obj = self.pairs[index]
        previous = np.asarray(Image.open(prev_path).convert("RGB"))
        current = np.asarray(Image.open(cur_path).convert("RGB"))
        previous_labels = np.asarray(Image.open(prev_label_path))
        current_labels = np.asarray(Image.open(cur_label_path))
        previous, _ = letterbox(previous, self.size)
        current, box = letterbox(current, self.size)
        previous_mask, _ = letterbox((previous_labels == obj).astype(np.uint8), self.size, is_mask=True)
        target, _ = letterbox((current_labels == obj).astype(np.uint8), self.size, is_mask=True)
        # Current-to-previous flow is in the same coordinate system as all resized inputs.
        prev_gray = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
        curr_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(curr_gray, prev_gray, None)
        x, y = np.meshgrid(np.arange(self.size, dtype=np.float32), np.arange(self.size, dtype=np.float32))
        prior = cv2.remap(previous_mask.astype(np.float32), x + flow[..., 0], y + flow[..., 1],
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = np.zeros((self.size, self.size), dtype=np.float32)
        top, left, h, w = box
        # Ignore unlabeled/void ground truth as well as letterbox padding.
        void, _ = letterbox((current_labels == 255).astype(np.uint8), self.size, is_mask=True)
        valid[top:top+h, left:left+w] = 1
        valid[void != 0] = 0
        return {"rgb": torch.from_numpy(current.copy()).permute(2, 0, 1).float() / 255,
                "prior": torch.from_numpy(prior[None].copy()), "target": torch.from_numpy(target[None].copy()).float(),
                "valid": torch.from_numpy(valid[None]), "video": video}
