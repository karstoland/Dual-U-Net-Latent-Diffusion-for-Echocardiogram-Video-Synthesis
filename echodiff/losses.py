"""Weighted compound reconstruction loss: L1 + SSIM + gradient difference + perceptual
(image terms), Dice + BCE (LV-mask head) and KL (latent).

Where it is used:
* VAE training: full compound loss, including KL and the mask terms.
* Image U-Net (optional ``aux_x0``): applied to decoded x0 predictions at low
  noise levels only, on top of the standard diffusion MSE.

All image terms expect inputs in [-1, 1] with shape (N, C, H, W). They return
per-sample values, so they can be weighted per timestep. L1, SSIM and GDL can
also be weighted per pixel (``pixel_weight``), e.g. to focus on the ultrasound fan.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def _weighted_mean(v: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """Per-sample mean of (N, C, H, W) values, optionally weighted by an (H, W) map."""
    if weight is None:
        return v.mean(dim=(1, 2, 3))
    w = weight.to(v.device, v.dtype)[None, None]
    return (v * w).sum(dim=(1, 2, 3)) / (w.sum() * v.shape[1]).clamp(min=1e-8)


def ssim(x, y, data_range: float = 2.0, window_size: int = 11, sigma: float = 1.5,
         weight: torch.Tensor | None = None) -> torch.Tensor:
    """Per-sample mean SSIM (valid-region, Gaussian window), optionally weighted per pixel."""
    x, y = x.float(), y.float()
    c = x.shape[1]
    w = _gaussian_window(window_size, sigma, x.device, x.dtype).expand(c, 1, window_size, window_size)
    conv = lambda z: F.conv2d(z, w, groups=c)  # noqa: E731
    mu_x, mu_y = conv(x), conv(y)
    sxx = conv(x * x) - mu_x ** 2
    syy = conv(y * y) - mu_y ** 2
    sxy = conv(x * y) - mu_x * mu_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    r = window_size // 2                                     # SSIM map is the valid region: crop the weight
    return _weighted_mean(s, None if weight is None else weight[r:weight.shape[0] - r, r:weight.shape[1] - r])


def gradient_difference_loss(pred, target, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Mathieu et al. (2016) GDL, alpha=1: penalises blurred / shifted edges."""
    pred, target = pred.float(), target.float()
    dxp = (pred[..., :, 1:] - pred[..., :, :-1]).abs()
    dxt = (target[..., :, 1:] - target[..., :, :-1]).abs()
    dyp = (pred[..., 1:, :] - pred[..., :-1, :]).abs()
    dyt = (target[..., 1:, :] - target[..., :-1, :]).abs()
    wx = wy = None
    if weight is not None:                                   # a gradient counts where both its pixels do
        wx, wy = weight[:, 1:] * weight[:, :-1], weight[1:, :] * weight[:-1, :]
    return _weighted_mean((dxp - dxt).abs(), wx) + _weighted_mean((dyp - dyt).abs(), wy)


class VGGPerceptual(nn.Module):
    """LPIPS-style perceptual distance from ImageNet VGG16 features (relu1_2, relu2_2, relu3_3).

    Features are unit-normalised per position, then compared with squared error, as in
    LPIPS but without its learned per-channel weights. Grayscale frames are repeated to
    3 channels. The network is frozen and always in eval mode. ``pretrained=False`` gives
    random weights (tests only). The ImageNet weights download once to $TORCH_HOME.
    """

    LAYERS = (3, 8, 15)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        net = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None).features[:16]
        self.net = net.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.net.eval()
        return self

    def _features(self, z):
        z = ((z.float() + 1) / 2).expand(-1, 3, -1, -1)
        z = (z - self.mean) / self.std
        out = []
        for i, layer in enumerate(self.net):
            z = layer(z)
            if i in self.LAYERS:
                out.append(z / (z.norm(dim=1, keepdim=True) + 1e-10))
        return out

    def forward(self, pred, target) -> torch.Tensor:
        total = 0.0
        for a, b in zip(self._features(pred), self._features(target)):
            total = total + ((a - b) ** 2).sum(dim=1).mean(dim=(1, 2))
        return total


def soft_dice_loss(logits, target, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits.float())
    t = target.float()
    inter = (p * t).sum(dim=(1, 2, 3))
    denom = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
    return 1 - (2 * inter + eps) / (denom + eps)


def kl_divergence(mu, logvar) -> torch.Tensor:
    mu, logvar = mu.float(), logvar.float()
    return 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).mean(dim=(1, 2, 3))


class CompoundLoss(nn.Module):
    """Weighted sum of the terms above; a weight of 0 switches a term off.

    pixel_weight: optional (H, W) map weighting L1, SSIM and GDL per pixel.
    """

    def __init__(self, l1: float = 1.0, ssim: float = 0.0, gdl: float = 0.0, dice: float = 0.0, kl: float = 0.0,
                 bce: float = 0.0, perceptual: float = 0.0, pixel_weight: torch.Tensor | None = None,
                 perceptual_pretrained: bool = True, **_):
        super().__init__()
        self.w = dict(l1=l1, ssim=ssim, gdl=gdl, dice=dice, kl=kl, bce=bce, perceptual=perceptual)
        self.pixel_weight = pixel_weight
        self.vgg = VGGPerceptual(perceptual_pretrained) if perceptual else None

    def forward(self, pred, target, mask_logits=None, mask=None, has_mask=None, mu=None, logvar=None,
                sample_weight=None):
        w, logs, pw = self.w, {}, self.pixel_weight
        per_sample = torch.zeros(pred.shape[0], device=pred.device)
        if w["l1"]:
            v = _weighted_mean((pred.float() - target.float()).abs(), pw)
            per_sample = per_sample + w["l1"] * v
            logs["l1"] = v.mean().item()
        if w["ssim"]:
            v = 1 - ssim(pred, target, weight=pw)
            per_sample = per_sample + w["ssim"] * v
            logs["ssim_loss"] = v.mean().item()
        if w["gdl"]:
            v = gradient_difference_loss(pred, target, weight=pw)
            per_sample = per_sample + w["gdl"] * v
            logs["gdl"] = v.mean().item()
        if w["perceptual"]:
            v = self.vgg(pred, target)
            per_sample = per_sample + w["perceptual"] * v
            logs["perceptual"] = v.mean().item()
        if sample_weight is not None:
            total = (per_sample * sample_weight).sum() / sample_weight.sum().clamp(min=1e-8)
        else:
            total = per_sample.mean()
        traced = mask_logits is not None and mask is not None and has_mask is not None and has_mask.sum() > 0
        if w["dice"] and traced:
            d = soft_dice_loss(mask_logits, mask)
            d = (d * has_mask).sum() / has_mask.sum()
            total = total + w["dice"] * d
            logs["dice_loss"] = d.item()
        if w["bce"] and traced:
            v = F.binary_cross_entropy_with_logits(mask_logits.float(), mask.float(), reduction="none").mean(dim=(1, 2, 3))
            v = (v * has_mask).sum() / has_mask.sum()
            total = total + w["bce"] * v
            logs["bce"] = v.item()
        if w["kl"] and mu is not None:
            v = kl_divergence(mu, logvar).mean()
            total = total + w["kl"] * v
            logs["kl"] = v.item()
        logs["loss"] = total.item()
        return total, logs
