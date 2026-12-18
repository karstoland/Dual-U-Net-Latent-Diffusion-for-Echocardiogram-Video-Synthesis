"""EF-conditioned latent U-Net, used for both the image and the video model.

* Image model (``temporal=False``): input (B, C, h, w). It denoises a single
  latent frame, conditioned on timestep + EF.
* Video model (``temporal=True``): input (B, F, C, h, w) plus ``cond``, a known
  prefix of the clip (see ``prefix_cond``): the first frame when a video is
  started from the image model's output, or the last frames of the previous
  chunk when a video is extended. It has the same spatial layers as the image
  model, plus TemporalConv and TemporalAttention after each block (both
  modulated by time + EF). It is initialised from the trained image model, and
  its spatial layers are frozen and adapted with LoRA.

Each block keeps spatial and temporal layers in separate ``spatial`` and
``temporal`` ModuleLists, so image weights load into the video model by name.

EF conditioning uses classifier-free guidance: during training the EF
embedding is replaced by a learned null embedding with probability p_uncond.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .blocks import (Downsample, ResBlock, SpatialSelfAttention, TemporalAttention, TemporalConv,
                     Upsample, normalization, timestep_embedding, zero_module)


class UNetBlock(nn.Module):
    def __init__(self, spatial, temporal=(), upsample=None):
        super().__init__()
        self.spatial = nn.ModuleList(spatial)
        self.temporal = nn.ModuleList(temporal)
        self.upsample = upsample

    def forward(self, h, emb, num_frames: int):
        for layer in self.spatial:
            h = layer(h, emb) if isinstance(layer, ResBlock) else layer(h)
        for layer in self.temporal:
            h = layer(h, emb, num_frames)
        if self.upsample is not None:
            h = self.upsample(h)
        return h


class UNet(nn.Module):
    def __init__(self, in_ch=4, out_ch=None, cond_ch=0, ch=128, ch_mult=(1, 2, 2), num_res=2,
                 attn_levels=(1, 2), heads=4, dropout=0.0, ef_cond=True, temporal=False,
                 temporal_attn_levels=(0, 1, 2), use_checkpoint=False, cond_noise=False,
                 temporal_padding="zeros", temporal_pos="sinusoidal", temporal_ffn=False, mid_temporal=False):
        super().__init__()
        out_ch = out_ch or in_ch
        self.config = dict(in_ch=in_ch, out_ch=out_ch, cond_ch=cond_ch, ch=ch, ch_mult=list(ch_mult),
                           num_res=num_res, attn_levels=list(attn_levels), heads=heads, dropout=dropout,
                           ef_cond=ef_cond, temporal=temporal,
                           temporal_attn_levels=list(temporal_attn_levels), use_checkpoint=use_checkpoint,
                           cond_noise=cond_noise, temporal_padding=temporal_padding, temporal_pos=temporal_pos,
                           temporal_ffn=temporal_ffn, mid_temporal=mid_temporal)
        self.ch, self.cond_ch, self.temporal, self.ef_cond = ch, cond_ch, temporal, ef_cond
        self.cond_noise = cond_noise
        self.use_checkpoint = use_checkpoint
        emb = ch * 4

        self.time_mlp = nn.Sequential(nn.Linear(ch, emb), nn.SiLU(), nn.Linear(emb, emb))
        if ef_cond:
            self.ef_mlp = nn.Sequential(nn.Linear(ch, emb), nn.SiLU(), nn.Linear(emb, emb))
            self.null_ef = nn.Parameter(torch.zeros(emb))
        if cond_noise:
            # Noise level of the known-prefix latents (noise augmentation). Zero-initialised output,
            # so adding it to an image-initialised video model changes nothing at first.
            self.cond_noise_mlp = nn.Sequential(nn.Linear(ch, emb), nn.SiLU(), zero_module(nn.Linear(emb, emb)))

        def extra(c, lvl, force_attn=False):
            spatial = [SpatialSelfAttention(c, heads)] if (lvl in attn_levels or force_attn) else []
            temp = []
            if temporal:
                temp.append(TemporalConv(c, emb_dim=emb, padding_mode=temporal_padding))
                if lvl in temporal_attn_levels or force_attn:
                    temp.append(TemporalAttention(c, heads, emb_dim=emb, pos=temporal_pos, ffn=temporal_ffn))
            return spatial, temp

        self.conv_in = nn.Conv2d(in_ch + cond_ch, ch, 3, padding=1)
        skip_chs, cur = [ch], ch
        self.down = nn.ModuleList()
        for lvl, mult in enumerate(ch_mult):
            for _ in range(num_res):
                sp, tp = extra(ch * mult, lvl)
                self.down.append(UNetBlock([ResBlock(cur, ch * mult, emb, dropout)] + sp, tp))
                cur = ch * mult
                skip_chs.append(cur)
            if lvl != len(ch_mult) - 1:
                self.down.append(UNetBlock([Downsample(cur)]))
                skip_chs.append(cur)

        last = len(ch_mult) - 1
        sp, tp = extra(cur, last, force_attn=True)
        # mid_temporal gives the second middle block a temporal pair too (it has none by default).
        mid2_temporal = extra(cur, last, force_attn=True)[1] if mid_temporal else ()
        self.mid = nn.ModuleList([
            UNetBlock([ResBlock(cur, cur, emb, dropout)] + sp, tp),
            UNetBlock([ResBlock(cur, cur, emb, dropout)], mid2_temporal),
        ])

        self.up = nn.ModuleList()
        for lvl, mult in reversed(list(enumerate(ch_mult))):
            for i in range(num_res + 1):
                sp, tp = extra(ch * mult, lvl)
                ups = Upsample(ch * mult) if (lvl != 0 and i == num_res) else None
                self.up.append(UNetBlock([ResBlock(cur + skip_chs.pop(), ch * mult, emb, dropout)] + sp, tp, ups))
                cur = ch * mult

        self.out = nn.Sequential(normalization(cur), nn.SiLU(), zero_module(nn.Conv2d(cur, out_ch, 3, padding=1)))

    def _run(self, block, h, emb, f):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(block, h, emb, f, use_reentrant=False)
        return block(h, emb, f)

    def forward(self, x, t, ef=None, cond=None, drop_ef=None, cond_t=None):
        """
        x:       (B, C, h, w) image latents, or (B, F, C, h, w) video latents
        t:       (B,) integer timesteps
        ef:      (B,) ejection fraction in percent, or None for unconditional
        cond:    (B, F, cond_ch, h, w) known-prefix condition from ``prefix_cond`` (video model only)
        drop_ef: (B,) bool, True = use the null EF embedding (classifier-free guidance)
        cond_t:  (B,) diffusion timestep of the noise added to ``cond``'s latents (None = clean)
        """
        if self.temporal:
            if x.ndim != 5:
                raise ValueError("video U-Net expects (B, F, C, h, w)")
            b, f = x.shape[:2]
            x = x.flatten(0, 1)
            if cond is not None:
                if cond.shape[:2] != (b, f):
                    raise ValueError(f"cond must be (B, F, cond_ch, h, w) = ({b}, {f}, ...), got {tuple(cond.shape)}")
                cond = cond.flatten(0, 1)
        else:
            b, f = x.shape[0], 1
        if self.cond_ch:
            if cond is None:
                raise ValueError("this U-Net needs `cond` (see prefix_cond)")
            x = torch.cat([x, cond.to(x.dtype)], dim=1)

        emb = self.time_mlp(timestep_embedding(t, self.ch))
        if self.ef_cond:
            null = self.null_ef.to(emb.dtype).expand(b, -1)
            if ef is None:
                e = null
            else:
                e = self.ef_mlp(timestep_embedding(ef.float() * 10.0, self.ch))  # EF 0-100 -> 0-1000
                if drop_ef is not None:
                    e = torch.where(drop_ef.view(-1, 1).bool(), null, e)
            emb = emb + e
        if self.cond_noise:
            if cond_t is None:
                cond_t = torch.zeros(b, dtype=torch.long, device=x.device)
            emb = emb + self.cond_noise_mlp(timestep_embedding(cond_t, self.ch))
        if self.temporal:
            emb = emb.repeat_interleave(f, dim=0)

        h = self.conv_in(x)
        hs = [h]
        for blk in self.down:
            h = self._run(blk, h, emb, f)
            hs.append(h)
        for blk in self.mid:
            h = self._run(blk, h, emb, f)
        for blk in self.up:
            h = self._run(blk, torch.cat([h, hs.pop()], dim=1), emb, f)
        out = self.out(h)
        return out.view(b, f, *out.shape[1:]) if self.temporal else out


# --------------------------------------------------------------------------- #
# Image -> video U-Net
# --------------------------------------------------------------------------- #
def prefix_cond(known: torch.Tensor, n_known, num_frames: int) -> torch.Tensor:
    """Condition for the video U-Net: the first ``n_known`` frames of the clip are given.

    known:   (B, K, C, h, w) latents; frame i is used where i < n_known (K >= max n_known)
    n_known: int, or (B,) tensor for a different number of known frames per sample
    Returns (B, num_frames, C + 1, h, w): the known latents (zero elsewhere) and a 0/1 mask channel.
    """
    b, k = known.shape[:2]
    if k < num_frames:
        known = torch.cat([known, known.new_zeros(b, num_frames - k, *known.shape[2:])], 1)
    known = known[:, :num_frames]
    n = torch.as_tensor(n_known, device=known.device).reshape(-1, 1)
    mask = (torch.arange(num_frames, device=known.device)[None] < n).to(known.dtype).expand(b, -1)
    mask = mask[:, :, None, None, None]
    return torch.cat([known * mask, mask.expand(-1, -1, 1, *known.shape[3:])], dim=2)


def noisy_context(diffusion, known: torch.Tensor, cond_t) -> tuple[torch.Tensor, torch.Tensor]:
    """Noise augmentation of known-prefix latents (B, K, C, h, w) to diffusion timestep ``cond_t``.

    cond_t: int, or (B,) tensor. Returns (noised latents, cond_t as a (B,) long tensor), ready
    for ``prefix_cond`` and the U-Net's ``cond_t``. Training on randomly noised context and
    sampling with a little noise makes the model rely on the context's structure rather than
    its exact detail, so imperfect generated first frames and chunks are not copied forward.
    """
    t = torch.as_tensor(cond_t, device=known.device, dtype=torch.long).reshape(-1).expand(known.shape[0])
    noised = diffusion.q_sample(known, t, torch.randn_like(known))
    return torch.where((t > 0).view(-1, *[1] * (known.ndim - 1)), noised, known), t


VIDEO_BLOCK_OPTIONS = ("temporal_padding", "temporal_pos", "temporal_ffn", "mid_temporal")


def build_video_unet(image_config: dict, temporal_attn_levels=(0, 1, 2), use_checkpoint=False,
                     **block_options) -> UNet:
    """Video U-Net with the image U-Net's spatial layout plus temporal layers.

    block_options (``video_unet.blocks`` in the config): temporal_padding ("zeros" or
    "replicate"), temporal_pos ("sinusoidal", "rope" or "none"), temporal_ffn (bool),
    mid_temporal (bool). The defaults reproduce the original architecture.
    """
    unknown = set(block_options) - set(VIDEO_BLOCK_OPTIONS)
    if unknown:
        raise ValueError(f"unknown video block options {sorted(unknown)}; expected {VIDEO_BLOCK_OPTIONS}")
    cfg = dict(image_config)
    cfg.update(cond_ch=image_config["in_ch"] + 1, temporal=True,       # known-prefix latents + mask
               temporal_attn_levels=list(temporal_attn_levels), use_checkpoint=use_checkpoint,
               cond_noise=True, **block_options)
    return UNet(**cfg)


def load_image_weights(video: UNet, image_state: dict) -> None:
    """Copy image U-Net weights into a (not yet LoRA-injected) video U-Net.

    The extra conv_in input channels for the known-prefix condition are zero-initialised
    (as are the temporal layers' and the condition-noise embedding's outputs), so before
    training the video model reproduces the image model on every frame.
    """
    sd = dict(image_state)
    w = sd.pop("conv_in.weight")
    new = torch.zeros_like(video.conv_in.weight)
    new[:, : w.shape[1]] = w
    sd["conv_in.weight"] = new
    missing, unexpected = video.load_state_dict(sd, strict=False)
    bad = [k for k in missing if ".temporal." not in k and not k.startswith("cond_noise_mlp.")]
    if unexpected or bad:
        raise RuntimeError(f"Image->video weight mismatch. unexpected={unexpected[:5]} missing={bad[:5]}")


def set_video_trainable(video: UNet, train_conv_in: bool = True) -> tuple[int, int]:
    """Train only temporal layers, LoRA adapters, the condition-noise embedding and (optionally) conv_in."""
    n_train = n_total = 0
    for name, p in video.named_parameters():
        p.requires_grad = ((".temporal." in name) or ("lora_" in name) or name.startswith("cond_noise_mlp.")
                           or (train_conv_in and name.startswith("conv_in.")))
        n_total += p.numel()
        n_train += p.numel() if p.requires_grad else 0
    return n_train, n_total
