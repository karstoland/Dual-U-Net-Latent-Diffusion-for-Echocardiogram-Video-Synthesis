"""Stage 2: train the EF-conditioned latent image U-Net (single frames).

    python scripts/train_image_unet.py

Loss = min-SNR-weighted v-prediction MSE, plus (optionally) ``aux_x0``: the
compound L1/SSIM/GDL/Dice loss on decoded x0 predictions for low-noise
timesteps (t < max_t), ramped down linearly as t grows.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml
from torch.utils.data import DataLoader

from echodiff.data import FrameDataset, to_uint8
from echodiff.diffusion import GaussianDiffusion
from echodiff.losses import CompoundLoss
from echodiff.pipeline import load_vae
from echodiff.unet import UNet
from echodiff.utils import (EMA, Logger, autocast, base_parser, count_params, get_device, infinite,
                            load_checkpoint, parse, save_checkpoint, save_grid, set_seed, to_device)


def main():
    p = base_parser(__doc__)
    p.add_argument("--resume", default=None)
    args, cfg = parse(p)
    dc, ic = cfg["data"], cfg["image_unet"]
    set_seed(cfg.get("seed", 0))
    device, amp = get_device(), cfg.get("amp", True)
    out = Path(ic["out"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    vae = load_vae(ic["vae_ckpt"], device)
    hw = dc["image_size"] // vae.downsample

    aux = ic.get("aux_x0", {}) or {}
    use_aux = aux.get("weight", 0) > 0
    mask_prob = aux.get("mask_prob", 0.3) if use_aux and aux.get("dice", 0) > 0 else 0.0
    ds = FrameDataset(dc["root"], "TRAIN", dc["image_size"], dc.get("cache_dir"), mask_prob=mask_prob,
                      max_videos=dc.get("max_videos"))
    nw = dc.get("num_workers", 4)
    dl = DataLoader(ds, ic["batch_size"], shuffle=True, num_workers=nw, drop_last=True,
                    pin_memory=device.type == "cuda", persistent_workers=nw > 0)

    unet = UNet(in_ch=vae.z_ch, **ic["model"]).to(device)
    diffusion = GaussianDiffusion(**ic["diffusion"])
    ema = EMA(unet, ic["ema"])
    opt = torch.optim.AdamW(unet.parameters(), lr=ic["lr"], weight_decay=0.0)
    aux_loss = CompoundLoss(**{k: aux.get(k, 0.0) for k in ("l1", "ssim", "gdl", "dice")})
    print(f"Image U-Net params: {count_params(unet) / 1e6:.2f}M, latent {vae.z_ch}x{hw}x{hw}")

    step = 0
    if args.resume:
        ck = load_checkpoint(args.resume)
        unet.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]

    logger, it = Logger(out), infinite(dl)
    unet.train()
    while step < ic["steps"]:
        b = to_device(next(it), device)
        with torch.no_grad(), autocast(device, amp):
            z = vae.encode_latent(b["image"]).float()
        drop = torch.rand(z.shape[0], device=device) < ic["p_uncond"]
        with autocast(device, amp):
            loss, info = diffusion.training_loss(unet, z, ef=b["ef"], drop_ef=drop)
            logs = {"mse": loss.item()}
            if use_aux:
                sel = info["t"] < aux["max_t"]
                if sel.any():
                    img, mlog = vae.decode_latent(info["x0_pred"][sel])
                    w_t = 1.0 - info["t"][sel].float() / aux["max_t"]
                    a, alogs = aux_loss(img, b["image"][sel], mlog, b["mask"][sel], b["has_mask"][sel],
                                        sample_weight=w_t)
                    loss = loss + aux["weight"] * a
                    logs.update({f"aux_{k}": v for k, v in alogs.items()})
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        opt.step()
        ema.update(unet)
        step += 1

        if step % ic["log_every"] == 0:
            logger.log(step, loss=loss.item(), grad_norm=float(gn), **logs)
        if step % ic["sample_every"] == 0 or step == ic["steps"]:
            efs = torch.linspace(15, 75, 8, device=device)
            unet.eval()
            with ema.swapped(unet), autocast(device, amp):
                zs = diffusion.ddim_sample(unet, (8, vae.z_ch, hw, hw), steps=ic["sample_steps"],
                                           guidance_scale=ic["guidance_scale"], device=device, ef=efs)
                imgs = vae.decode_latent(zs)[0].float()
            unet.train()
            save_grid(out / f"samples_{step:07d}.png", to_uint8(imgs[:, 0]), nrow=8)
        if step % ic["save_every"] == 0 or step == ic["steps"]:
            save_checkpoint(out / "image_unet.pt", config=unet.config, model=unet.state_dict(),
                            ema=ema.state_dict(), opt=opt.state_dict(), diffusion=ic["diffusion"],
                            step=step, image_size=dc["image_size"])
    print(f"Saved {out / 'image_unet.pt'}")


if __name__ == "__main__":
    main()
