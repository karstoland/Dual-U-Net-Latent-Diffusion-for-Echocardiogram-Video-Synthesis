"""Building blocks shared by the VAE and the U-Nets.

Spatial blocks (ResBlock, SpatialSelfAttention) operate on (N, C, H, W).
Temporal blocks (TemporalConv, TemporalAttention) receive frames flattened into
the batch, (B*F, C, H, W), plus ``num_frames``, and mix information across
time only. Their output projections are zero-initialised, so inserting them
into a trained image U-Net initially leaves its behaviour unchanged.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of a (N,) tensor of scalars -> (N, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


def normalization(ch: int) -> nn.Module:
    for g in (32, 16, 8, 4, 2, 1):
        if ch % g == 0:
            return GroupNorm32(g, ch)
    raise ValueError(ch)


def zero_module(m: nn.Module) -> nn.Module:
    for p in m.parameters():
        p.detach().zero_()
    return m


def _mha(qkv: torch.Tensor, heads: int) -> torch.Tensor:
    """(N, L, 3C) -> (N, L, C) multi-head attention using PyTorch SDPA."""
    n, l, c3 = qkv.shape
    c = c3 // 3
    q, k, v = qkv.view(n, l, 3, heads, c // heads).permute(2, 0, 3, 1, 4)
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(n, l, c)


class ResBlock(nn.Module):
    """Pre-norm residual block with optional (time + EF) embedding via scale/shift."""

    def __init__(self, in_ch: int, out_ch: int | None = None, emb_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        out_ch = out_ch or in_ch
        self.norm1 = normalization(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, 2 * out_ch) if emb_dim else None
        self.norm2 = normalization(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero_module(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb=None):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h)
        if self.emb_proj is not None and emb is not None:
            scale, shift = self.emb_proj(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
            h = h * (1 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return self.skip(x) + h


class SpatialSelfAttention(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        assert ch % heads == 0, f"channels {ch} not divisible by heads {heads}"
        self.heads = heads
        self.norm = normalization(ch)
        self.qkv = nn.Linear(ch, 3 * ch)
        self.proj = zero_module(nn.Linear(ch, ch))

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = self.norm(x).flatten(2).transpose(1, 2)            # (B, HW, C)
        out = self.proj(_mha(self.qkv(tokens), self.heads))
        return x + out.transpose(1, 2).reshape(b, c, h, w)


def _clip_scale_shift(proj: nn.Module | None, emb, b: int, num_frames: int, hw: int):
    """Per-clip (scale, shift) of shape (b*hw, 2C) from the per-frame embedding, or None.

    The embedding (time + EF) is the same for every frame of a clip, so frame 0's
    copy is projected once per clip and repeated over the spatial positions.
    """
    if proj is None or emb is None:
        return None
    ss = proj(F.silu(emb.view(b, num_frames, -1)[:, 0]))
    return ss.repeat_interleave(hw, dim=0).chunk(2, dim=1)


def rope(x: torch.Tensor, positions: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Rotary position embedding on the last dim of (..., L, D): rotates feature pairs by an angle
    proportional to position.

    The dot product of two rotated vectors depends only on their position difference, so
    attention scores become a function of frame distance rather than frame index.
    """
    half = x.shape[-1] // 2
    freqs = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = positions.float()[:, None] * freqs[None]                       # (L, D/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


TEMPORAL_POS = ("sinusoidal", "rope", "none")


class TemporalAttention(nn.Module):
    """Self-attention across frames, independently at every spatial location.

    The noise level and EF modulate the normalised tokens (scale/shift), since
    EF is a property of the motion these layers generate. ``pos`` selects how
    frame order is encoded: absolute sinusoids added to the tokens, rotary
    embeddings on queries and keys (relative), or nothing. ``ffn`` adds a
    feed-forward layer after the attention (a full temporal transformer block).
    """

    def __init__(self, ch: int, heads: int = 4, emb_dim: int | None = None, pos: str = "sinusoidal",
                 ffn: bool = False):
        super().__init__()
        assert ch % heads == 0
        if pos not in TEMPORAL_POS:
            raise ValueError(f"temporal position encoding must be one of {TEMPORAL_POS}, got {pos!r}")
        self.heads, self.pos = heads, pos
        self.norm = nn.LayerNorm(ch)
        self.emb_proj = nn.Linear(emb_dim, 2 * ch) if emb_dim else None
        self.qkv = nn.Linear(ch, 3 * ch)
        self.proj = zero_module(nn.Linear(ch, ch))
        if ffn:
            self.ffn_norm = nn.LayerNorm(ch)
            self.ffn = nn.Sequential(nn.Linear(ch, 4 * ch), nn.GELU(), zero_module(nn.Linear(4 * ch, ch)))
        else:
            self.ffn = None

    def forward(self, x, emb, num_frames: int):
        bf, c, h, w = x.shape
        b = bf // num_frames
        t = x.view(b, num_frames, c, h, w).permute(0, 3, 4, 1, 2).reshape(b * h * w, num_frames, c)
        frames = torch.arange(num_frames, device=x.device)
        n = self.norm(t + timestep_embedding(frames, c).to(t.dtype)) if self.pos == "sinusoidal" else self.norm(t)
        ss = _clip_scale_shift(self.emb_proj, emb, b, num_frames, h * w)
        if ss is not None:
            n = n * (1 + ss[0][:, None]) + ss[1][:, None]
        q, k, v = self.qkv(n).view(n.shape[0], num_frames, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        if self.pos == "rope":
            q, k = rope(q, frames), rope(k, frames)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n.shape[0], num_frames, c)
        t = t + self.proj(out).to(t.dtype)
        if self.ffn is not None:
            t = t + self.ffn(self.ffn_norm(t)).to(t.dtype)
        return t.view(b, h, w, num_frames, c).permute(0, 3, 4, 1, 2).reshape(bf, c, h, w)


class TemporalConv(nn.Module):
    """Residual 1-D convolution over time (captures local motion between frames).

    Like ResBlock, the time + EF embedding modulates the second normalisation.
    ``padding_mode`` sets what the first and last frames see beyond the clip:
    "zeros", or "replicate" (repeat the edge frame), which keeps edge frames from
    behaving differently. That matters because a chunk's last frames become the
    next chunk's context.
    """

    def __init__(self, ch: int, kernel: int = 3, emb_dim: int | None = None, padding_mode: str = "zeros"):
        super().__init__()
        self.norm1 = normalization(ch)
        self.conv1 = nn.Conv1d(ch, ch, kernel, padding=kernel // 2, padding_mode=padding_mode)
        self.norm2 = normalization(ch)
        self.emb_proj = nn.Linear(emb_dim, 2 * ch) if emb_dim else None
        self.conv2 = zero_module(nn.Conv1d(ch, ch, kernel, padding=kernel // 2, padding_mode=padding_mode))

    def forward(self, x, emb, num_frames: int):
        bf, c, h, w = x.shape
        b = bf // num_frames
        t = x.view(b, num_frames, c, h, w).permute(0, 3, 4, 2, 1).reshape(b * h * w, c, num_frames)
        d = self.norm2(self.conv1(F.silu(self.norm1(t))))
        ss = _clip_scale_shift(self.emb_proj, emb, b, num_frames, h * w)
        if ss is not None:
            d = d * (1 + ss[0][:, :, None]) + ss[1][:, :, None]
        d = self.conv2(F.silu(d))
        t = t + d.to(t.dtype)
        return t.view(b, h, w, c, num_frames).permute(0, 4, 3, 1, 2).reshape(bf, c, h, w)


class Downsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))
