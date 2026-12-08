"""Small, untrained object-conditioned recurrent feature propagator prototype."""
import torch
from torch import nn
import torch.nn.functional as F

from corrector.sequences import torch_backward_warp


class FeaturePropagator(nn.Module):
    """Carry a low-resolution learned feature state and full-resolution soft mask.

    Flow is current-to-previous in full-resolution pixel units (B,H,W,2).
    Frame-0 object and background prototypes remain fixed for the entire rollout.
    """
    def __init__(self, channels: int = 16, stride: int = 4, carry_features: bool = True):
        super().__init__()
        if channels < 1 or stride < 1:
            raise ValueError('channels and stride must be positive')
        self.channels, self.stride, self.carry_features = channels, stride, carry_features
        self.encoder = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1), nn.ReLU(),
                                     nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU())
        self.fuse = nn.Sequential(nn.Conv2d(channels * 4 + 1, channels * 2, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(channels * 2, channels, 3, padding=1), nn.ReLU())
        self.mask_head = nn.Conv2d(channels, 1, 1)
        self.state_head = nn.Conv2d(channels, channels, 1)

    def features(self, rgb):
        return self.encoder(F.avg_pool2d(rgb, self.stride, self.stride))

    def initialize(self, rgb, mask, padding=None):
        feat = self.features(rgb)
        soft = F.avg_pool2d(mask, self.stride, self.stride)
        valid = torch.ones_like(soft) if padding is None else F.avg_pool2d(padding, self.stride, self.stride)
        foreground, background = soft * valid, (1 - soft) * valid
        def average(weights):
            return (feat * weights).sum((2, 3), keepdim=True) / weights.sum((2, 3), keepdim=True).clamp_min(1e-6)
        return feat, (average(foreground), average(background))

    def forward(self, rgb, prior, state, prototypes, backward_flow):
        """Warp prior and state, then return mask logits and next feature state."""
        h, w = prior.shape[-2:]
        hs, ws = state.shape[-2:]
        warped_prior = torch_backward_warp(prior, backward_flow)
        low_flow = F.interpolate(backward_flow.permute(0, 3, 1, 2), size=(hs, ws), mode='bilinear', align_corners=True)
        # Pixel displacements scale with the pixel grid spacing (align_corners=True).
        low_flow = torch.stack((low_flow[:, 0] * ((ws - 1) / max(w - 1, 1)),
                                low_flow[:, 1] * ((hs - 1) / max(h - 1, 1))), dim=-1)
        warped_state = torch_backward_warp(state, low_flow) if self.carry_features else torch.zeros_like(state)
        current = self.features(rgb)
        low_prior = F.avg_pool2d(warped_prior, self.stride, self.stride)
        fg, bg = (p.expand(-1, -1, hs, ws) for p in prototypes)
        fused = self.fuse(torch.cat((current, warped_state, low_prior, fg, bg), dim=1))
        delta = F.interpolate(self.mask_head(fused), size=(h, w), mode='bilinear', align_corners=False)
        logits = torch.logit(warped_prior.clamp(0.05, 0.95)) + delta
        return logits, self.state_head(fused)
