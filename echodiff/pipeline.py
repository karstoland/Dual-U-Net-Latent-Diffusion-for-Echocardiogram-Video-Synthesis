"""Checkpoint loading and the full image -> video generation pipeline.

Videos longer than one training clip are generated chunk by chunk: the first
chunk starts from the image model's first frame, and every later chunk is
conditioned on the last ``context_frames`` frames generated so far. The video
model is therefore trained on short clips (which almost every EchoNet video
provides) while generated videos can be as long as needed for >= 3 heartbeats.
"""
from __future__ import annotations

import torch

from .diffusion import GaussianDiffusion
from .lora import inject_lora
from .unet import UNet, noisy_context, prefix_cond
from .utils import EMA, autocast, load_checkpoint
from .vae import VAE


def load_vae(path, device="cpu") -> VAE:
    ck = load_checkpoint(path)
    vae = VAE(**ck["config"])
    vae.load_state_dict(ck["model"])
    return vae.to(device).eval().requires_grad_(False)


def load_image_unet(path, device="cpu", use_ema=True):
    ck = load_checkpoint(path)
    unet = UNet(**ck["config"])
    unet.load_state_dict(ck["model"])
    if use_ema and ck.get("ema"):
        EMA.apply(unet, ck["ema"])
    return unet.to(device).eval().requires_grad_(False), GaussianDiffusion(**ck["diffusion"]), ck


def load_video_unet(path, device="cpu", use_ema=True):
    ck = load_checkpoint(path)
    cfg = dict(ck["config"], use_checkpoint=False)
    unet = UNet(**cfg)
    if ck.get("lora") and ck["lora"].get("rank", 0) > 0:
        inject_lora(unet, **ck["lora"])
    unet.load_state_dict(ck["model"])
    if use_ema and ck.get("ema"):
        EMA.apply(unet, ck["ema"])
    return unet.to(device).eval().requires_grad_(False), GaussianDiffusion(**ck["diffusion"]), ck


@torch.no_grad()
def encode_frames(vae: VAE, video: torch.Tensor, chunk: int = 128) -> torch.Tensor:
    """(B, F, 1, H, W) pixels -> (B, F, z, h, w) scaled latents."""
    b, f = video.shape[:2]
    flat = video.flatten(0, 1)
    z = torch.cat([vae.encode_latent(flat[i:i + chunk]).float() for i in range(0, flat.shape[0], chunk)])
    return z.view(b, f, *z.shape[1:])


@torch.no_grad()
def decode_frames(vae: VAE, z: torch.Tensor, chunk: int = 128) -> torch.Tensor:
    """(B, F, z, h, w) latents -> (B, F, 1, H, W) pixels in [-1, 1]."""
    b, f = z.shape[:2]
    flat = z.flatten(0, 1)
    x = torch.cat([vae.decode_latent(flat[i:i + chunk])[0].float() for i in range(0, flat.shape[0], chunk)])
    return x.clamp(-1, 1).view(b, f, *x.shape[1:])


@torch.no_grad()
def sample_video_latents(video_unet, diffusion, first: torch.Tensor, ef: torch.Tensor, num_frames: int,
                         context_frames: int, total_frames: int, cond_noise_t: int = 0,
                         **ddim_kwargs) -> torch.Tensor:
    """Generate (B, total_frames, C, h, w) latents that start from ``first`` (B, C, h, w).

    Chunks of ``num_frames`` are generated one after another. Each chunk after the
    first is conditioned on the last ``context_frames`` frames so far, and its
    first ``context_frames`` outputs (regenerated context) are dropped. The
    known frames (the first frame, then each context) are noised to timestep
    ``cond_noise_t`` first, matching the noise augmentation used in training;
    the frames kept in the output are never noised.
    """
    if not 0 < context_frames < num_frames:
        raise ValueError(f"need 0 < context_frames ({context_frames}) < num_frames ({num_frames})")
    shape = (first.shape[0], num_frames, *first.shape[1:])

    def chunk(known):
        known, cond_t = noisy_context(diffusion, known, cond_noise_t)
        return diffusion.ddim_sample(video_unet, shape, ef=ef, cond=prefix_cond(known, known.shape[1], num_frames),
                                     cond_t=cond_t, **ddim_kwargs)

    z = chunk(first[:, None])
    while z.shape[1] < total_frames:
        z = torch.cat([z, chunk(z[:, -context_frames:])[:, context_frames:]], dim=1)
    return z[:, :total_frames]


class EchoPipeline:
    def __init__(self, vae, image_unet, image_diffusion, video_unet, video_diffusion,
                 num_frames: int, clip_seconds: float, context_frames: int, image_size: int,
                 device="cpu", amp=True, cond_noise_t: int = 0):
        self.vae, self.image_unet, self.video_unet = vae, image_unet, video_unet
        self.image_diffusion, self.video_diffusion = image_diffusion, video_diffusion
        self.num_frames, self.clip_seconds, self.context_frames = num_frames, clip_seconds, context_frames
        self.cond_noise_t = cond_noise_t
        self.fps = num_frames / clip_seconds
        self.device, self.amp = torch.device(device), amp
        self.latent_hw = image_size // vae.downsample

    @classmethod
    def from_checkpoints(cls, vae_path, image_path, video_path, device="cpu", use_ema=True, amp=True):
        vae = load_vae(vae_path, device)
        img, img_diff, _ = load_image_unet(image_path, device, use_ema)
        vid, vid_diff, vck = load_video_unet(video_path, device, use_ema)
        v = vck["video"]
        return cls(vae, img, img_diff, vid, vid_diff, v["num_frames"], v["clip_seconds"], v["context_frames"],
                   vck["image_size"], device, amp, v.get("cond_noise_t", 0))

    @torch.no_grad()
    def generate(self, ef: torch.Tensor, seconds: float, steps: int = 50, image_guidance: float = 2.0,
                 video_guidance: float = 2.0, eta: float = 0.0, cond_noise_t: int | None = None):
        """ef: (B,) target EF in percent; seconds: video length (at ``self.fps``).

        cond_noise_t overrides the checkpoint's noise level for the known frames.

        Returns dict with first_frame_latent and video in [-1, 1] (B, F, 1, H, W).
        """
        ef = ef.to(self.device).float()
        b, zc, hw = ef.shape[0], self.vae.z_ch, self.latent_hw
        total = max(self.num_frames, int(round(seconds * self.fps)))
        with autocast(self.device, self.amp):
            z0 = self.image_diffusion.ddim_sample(self.image_unet, (b, zc, hw, hw), steps=steps, eta=eta,
                                                  guidance_scale=image_guidance, device=self.device, ef=ef)
            zv = sample_video_latents(self.video_unet, self.video_diffusion, z0, ef, self.num_frames,
                                      self.context_frames, total,
                                      self.cond_noise_t if cond_noise_t is None else cond_noise_t,
                                      steps=steps, eta=eta,
                                      guidance_scale=video_guidance, device=self.device)
            video = decode_frames(self.vae, zv)
        return {"first_frame_latent": z0, "video": video}
