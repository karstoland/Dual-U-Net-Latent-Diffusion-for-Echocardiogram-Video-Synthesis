"""Convolutional VAE that maps 112x112 echo frames to a 4x-downsampled latent.

The encoder is only used on *real* frames, to produce training targets for
the diffusion models. Generation starts from Gaussian noise in latent space,
and the decoder turns the final latents back into pixels.

The decoder has an optional LV-mask head. Training it with a Dice loss on
the traced ED/ES frames pushes the latent to encode LV geometry, which is the
structure EF depends on.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import Downsample, ResBlock, SpatialSelfAttention, Upsample, normalization


class Encoder(nn.Module):
    def __init__(self, in_ch=1, ch=64, ch_mult=(1, 2, 4), num_res=2, z_ch=4):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ch, 3, padding=1)]
        cur = ch
        for lvl, m in enumerate(ch_mult):
            for _ in range(num_res):
                layers.append(ResBlock(cur, ch * m))
                cur = ch * m
            if lvl != len(ch_mult) - 1:
                layers.append(Downsample(cur))
        layers += [ResBlock(cur), SpatialSelfAttention(cur), ResBlock(cur),
                   normalization(cur), nn.SiLU(), nn.Conv2d(cur, 2 * z_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, out_ch=1, ch=64, ch_mult=(1, 2, 4), num_res=2, z_ch=4, mask_head=True):
        super().__init__()
        cur = ch * ch_mult[-1]
        layers = [nn.Conv2d(z_ch, cur, 3, padding=1), ResBlock(cur), SpatialSelfAttention(cur), ResBlock(cur)]
        for lvl in reversed(range(len(ch_mult))):
            for _ in range(num_res + 1):
                layers.append(ResBlock(cur, ch * ch_mult[lvl]))
                cur = ch * ch_mult[lvl]
            if lvl != 0:
                layers.append(Upsample(cur))
        self.body = nn.Sequential(*layers)
        self.out = nn.Sequential(normalization(cur), nn.SiLU(), nn.Conv2d(cur, out_ch, 3, padding=1))
        self.mask_head = nn.Sequential(normalization(cur), nn.SiLU(), nn.Conv2d(cur, cur, 3, padding=1),
                                       nn.SiLU(), nn.Conv2d(cur, 1, 1)) if mask_head else None

    def forward(self, z):
        h = self.body(z)
        return self.out(h), (self.mask_head(h) if self.mask_head is not None else None)


class VAE(nn.Module):
    def __init__(self, in_ch=1, ch=64, ch_mult=(1, 2, 4), num_res=2, z_ch=4, mask_head=True):
        super().__init__()
        self.config = dict(in_ch=in_ch, ch=ch, ch_mult=list(ch_mult), num_res=num_res, z_ch=z_ch, mask_head=mask_head)
        self.z_ch = z_ch
        self.downsample = 2 ** (len(ch_mult) - 1)
        self.encoder = Encoder(in_ch, ch, ch_mult, num_res, z_ch)
        self.decoder = Decoder(in_ch, ch, ch_mult, num_res, z_ch, mask_head)
        # Rescales latents to roughly unit variance for diffusion (set after VAE training).
        self.register_buffer("latent_scale", torch.tensor(1.0))

    def encode(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        return mu, logvar.clamp(-30.0, 20.0)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, sample: bool = True):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        recon, mask_logits = self.decode(z)
        return recon, mask_logits, mu, logvar

    # Diffusion-facing API: scaled latents in, scaled latents out.
    def encode_latent(self, x):
        mu, _ = self.encode(x)
        return mu * self.latent_scale

    def decode_latent(self, z):
        return self.decode(z / self.latent_scale)
