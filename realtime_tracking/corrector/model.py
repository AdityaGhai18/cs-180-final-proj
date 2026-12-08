"""Tiny four-channel image/mask segmentation network."""
import torch
from torch import nn
import torch.nn.functional as F


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class TinyCorrector(nn.Module):
    def __init__(self, residual: bool = True, width: int = 16):
        super().__init__()
        self.residual = residual
        self.enc1, self.enc2, self.enc3 = block(4, width), block(width, width * 2), block(width * 2, width * 4)
        self.dec2, self.dec1 = block(width * 6, width * 2), block(width * 3, width)
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, rgb: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        a = self.enc1(F.avg_pool2d(torch.cat((rgb, prior), dim=1), 2))
        b = self.enc2(F.avg_pool2d(a, 2))
        c = self.enc3(F.avg_pool2d(b, 2))
        x = self.dec2(torch.cat((F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b), 1))
        x = self.dec1(torch.cat((F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False), a), 1))
        logits = F.interpolate(self.out(x), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        if self.residual:
            # Finite prior logits can be reversed by the learned residual.
            logits = logits + torch.logit(prior.clamp(0.05, 0.95))
        return logits


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
    probs = logits.sigmoid() * valid
    target = target * valid
    dice = 1 - ((2 * (probs * target).sum((1, 2, 3)) + 1) /
                (probs.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)).mean()
    return bce + dice
