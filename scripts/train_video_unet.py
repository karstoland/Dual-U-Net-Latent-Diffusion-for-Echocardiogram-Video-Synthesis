"""Stage 3: train the video U-Net, initialised from the trained image U-Net.

    python scripts/train_video_unet.py

* Spatial layers: copied from the image U-Net (EMA weights), frozen, adapted with LoRA.
* Temporal layers (TemporalConv + TemporalAttention): new, zero-initialised, trained.
* Conditioning: EF (with CFG dropout) and a known prefix of the clip (clean
  latents + mask, concatenated to every frame's input). With probability
  ``p_extend`` the first ``video.context_frames`` frames are known (learning to
  extend a video), otherwise only the first frame (learning to start one from
  the image model's output). Sampling chains chunks to reach any length.
* Noise augmentation (``cond_aug``): the known frames are noised to a random
  diffusion timestep in [0, max_t], and the model is told the level. At
  sampling time they are noised to ``sample_t``, so imperfect generated first
  frames and chunks look like what the model was trained on.
* Clips are short (``video.clip_seconds``) so that almost every EchoNet video
  can be used; the ">= 3 heartbeats" requirement applies to the generated
  videos (``video.sample_seconds``) instead of the training clips.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml
from torch.utils.data import DataLoader

from echodiff.data import ClipDataset, save_video, to_uint8
from echodiff.diffusion import GaussianDiffusion
from echodiff.lora import inject_lora
from echodiff.pipeline import decode_frames, encode_frames, load_image_unet, load_vae, sample_video_latents
from echodiff.unet import build_video_unet, load_image_weights, noisy_context, prefix_cond, set_video_trainable
from echodiff.utils import (EMA, Logger, autocast, base_parser, get_device, infinite, load_checkpoint, parse,
                            save_checkpoint, save_grid, set_seed, to_device)


def main():
    p = base_parser(__doc__)
    p.add_argument("--resume", default=None)
    args, cfg = parse(p)
    dc, vc, vid = cfg["data"], cfg["video_unet"], cfg["video"]
    set_seed(cfg.get("seed", 0))
    device, amp = get_device(), cfg.get("amp", True)
    out = Path(vc["out"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    vae = load_vae(vc["vae_ckpt"], device)
    image_unet, _, img_ck = load_image_unet(vc["image_ckpt"], "cpu", use_ema=True)
    video = build_video_unet(image_unet.config, vc["temporal_attn_levels"], vc.get("gradient_checkpointing", False),
                             **(vc.get("blocks") or {}))
    load_image_weights(video, image_unet.state_dict())
    del image_unet
    lora_cfg = dict(vc.get("lora") or {"rank": 0})
    if lora_cfg.get("rank", 0) > 0:
        n = len(inject_lora(video, **lora_cfg))
        print(f"Injected LoRA (rank {lora_cfg['rank']}) into {n} spatial layers")
    n_train, n_total = set_video_trainable(video, vc.get("train_conv_in", True))
    print(f"Video U-Net: {n_total / 1e6:.2f}M params, {n_train / 1e6:.2f}M trainable")
    video.to(device)

    diffusion_cfg = img_ck["diffusion"]
    diffusion = GaussianDiffusion(**diffusion_cfg)
    params = [p for p in video.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=vc["lr"], weight_decay=0.0)
    ema = EMA(video, vc["ema"])

    ds_kw = dict(num_frames=vid["num_frames"], clip_seconds=vid["clip_seconds"], image_size=dc["image_size"],
                 cache_dir=dc.get("cache_dir"), max_videos=dc.get("max_videos"))
    ctx = int(vid["context_frames"])
    if not 0 < ctx < vid["num_frames"]:
        raise ValueError("video.context_frames must be between 1 and video.num_frames - 1")
    aug = vc.get("cond_aug") or {}
    aug_max_t, aug_sample_t = int(aug.get("max_t", 0)), int(aug.get("sample_t", 0))
    ds = ClipDataset(dc["root"], "TRAIN", **ds_kw)
    val_ds = ClipDataset(dc["root"], "VAL", random_start=False, **ds_kw)
    nw = dc.get("num_workers", 4)
    dl = DataLoader(ds, vc["batch_size"], shuffle=True, num_workers=nw, drop_last=True,
                    pin_memory=device.type == "cuda", persistent_workers=nw > 0)

    step = 0
    if args.resume:
        ck = load_checkpoint(args.resume)
        video.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]

    def checkpoint_payload():
        return dict(config=video.config, lora=lora_cfg, model=video.state_dict(), ema=ema.state_dict(),
                    opt=opt.state_dict(), diffusion=diffusion_cfg, step=step, image_size=dc["image_size"],
                    video={"num_frames": vid["num_frames"], "clip_seconds": vid["clip_seconds"],
                           "context_frames": ctx, "cond_noise_t": aug_sample_t},
                    image_ckpt=str(vc["image_ckpt"]))

    logger, it = Logger(out), infinite(dl)
    accum = vc.get("grad_accum", 1)
    video.train()
    while step < vc["steps"]:
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(accum):
            b = to_device(next(it), device)
            with torch.no_grad(), autocast(device, amp):
                z = encode_frames(vae, b["video"], vc.get("encode_chunk", 128))   # (B, F, C, h, w)
            drop = torch.rand(z.shape[0], device=device) < vc["p_uncond"]
            extend = torch.rand(z.shape[0], device=device) < vc.get("p_extend", 0.5)
            known, cond_t = noisy_context(diffusion, z, torch.randint(0, aug_max_t + 1, (z.shape[0],), device=device))
            cond = prefix_cond(known, torch.where(extend, ctx, 1), z.shape[1])
            with autocast(device, amp):
                # mask_context_loss: the known frames are given (lightly noised) in `cond`, so leave them out
                loss_mask = (1 - cond[:, :, -1:]) if vc.get("mask_context_loss", False) else None
                loss, _ = diffusion.training_loss(video, z, loss_mask=loss_mask, ef=b["ef"], cond=cond,
                                                  cond_t=cond_t, drop_ef=drop)
            (loss / accum).backward()
            total += loss.item() / accum
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        ema.update(video)
        step += 1

        if step % vc["log_every"] == 0:
            logger.log(step, loss=total, grad_norm=float(gn))
        if (step % vc["sample_every"] == 0 or step == vc["steps"]) and len(val_ds) > 0:
            # Preview: real first frame from a validation clip, two different EF targets, extended
            # chunk by chunk to the full generated length.
            vb = val_ds[0]
            with torch.no_grad(), autocast(device, amp):
                first = encode_frames(vae, vb["video"][None].to(device))[:, 0].expand(2, -1, -1, -1)
            efs = torch.tensor([30.0, 65.0], device=device)
            fps = vid["num_frames"] / vid["clip_seconds"]
            total = max(vid["num_frames"], int(round(vid["sample_seconds"] * fps)))
            video.eval()
            with ema.swapped(video), autocast(device, amp):
                zs = sample_video_latents(video, diffusion, first, efs, vid["num_frames"], ctx, total, aug_sample_t,
                                          steps=vc["sample_steps"], guidance_scale=vc["guidance_scale"], device=device)
                frames = decode_frames(vae, zs)
            video.train()
            for i, ef in enumerate(efs.tolist()):
                u8 = to_uint8(frames[i, :, 0])
                try:                                   # previews are for inspection only
                    save_video(out / f"preview_{step:07d}_ef{int(ef)}.avi", u8, fps)
                    save_grid(out / f"preview_{step:07d}_ef{int(ef)}.png", u8[:: max(1, len(u8) // 16)], nrow=16)
                except OSError as e:
                    print(f"warning: could not save preview ({e})", flush=True)
        if step % vc["save_every"] == 0 or step == vc["steps"]:
            save_checkpoint(out / "video_unet.pt", **checkpoint_payload())
    print(f"Saved {out / 'video_unet.pt'}")


if __name__ == "__main__":
    main()
