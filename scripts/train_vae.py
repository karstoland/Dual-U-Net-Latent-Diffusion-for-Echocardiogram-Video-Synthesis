"""Stage 1: train the VAE with the weighted compound loss (L1 + SSIM + GDL + Dice + KL).

    python scripts/train_vae.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from echodiff.data import FrameDataset, estimate_fan_mask, to_uint8
from echodiff.losses import CompoundLoss, soft_dice_loss, ssim
from echodiff.utils import (Logger, autocast, base_parser, count_params, get_device, infinite, load_checkpoint,
                            parse, save_checkpoint, save_grid, set_seed, to_device)
from echodiff.vae import VAE


@torch.no_grad()
def evaluate(model, loader, device, amp, max_batches=20):
    model.eval()
    l1 = s = d = nd = n = 0.0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        b = to_device(batch, device)
        with autocast(device, amp):
            recon, mlog, _, _ = model(b["image"], sample=False)
        recon = recon.float().clamp(-1, 1)
        l1 += (recon - b["image"]).abs().mean(dim=(1, 2, 3)).sum().item()
        s += ssim(recon, b["image"]).sum().item()
        n += b["image"].shape[0]
        if mlog is not None and b["has_mask"].sum() > 0:
            hm = b["has_mask"]
            d += ((1 - soft_dice_loss(mlog, b["mask"])) * hm).sum().item()
            nd += hm.sum().item()
    model.train()
    return {"val_l1": l1 / max(n, 1), "val_ssim": s / max(n, 1), "val_dice": d / nd if nd else float("nan")}


def main():
    p = base_parser(__doc__)
    p.add_argument("--resume", default=None)
    args, cfg = parse(p)
    dc, vc = cfg["data"], cfg["vae"]
    set_seed(cfg.get("seed", 0))
    device, amp = get_device(), cfg.get("amp", True)
    out = Path(vc["out"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    common = dict(image_size=dc["image_size"], cache_dir=dc.get("cache_dir"), mask_prob=vc["mask_prob"],
                  max_videos=dc.get("max_videos"))
    train_ds = FrameDataset(dc["root"], "TRAIN", **common)
    val_ds = FrameDataset(dc["root"], "VAL", samples_per_video=1, seed=0, **common)   # same frames every eval
    nw = dc.get("num_workers", 4)
    train_dl = DataLoader(train_ds, vc["batch_size"], shuffle=True, num_workers=nw, drop_last=True,
                          pin_memory=device.type == "cuda", persistent_workers=nw > 0)
    val_dl = DataLoader(val_ds, vc["batch_size"], shuffle=False, num_workers=nw)

    model = VAE(**vc["model"]).to(device)
    print(f"VAE params: {count_params(model) / 1e6:.2f}M, latent downsample x{model.downsample}")
    loss_cfg = dict(vc["loss"])
    pixel_weight = None
    use_fan, outside = loss_cfg.pop("fan_mask", False), float(loss_cfg.pop("fan_outside", 0.1))
    if use_fan:                               # image losses count fully inside the fan, `outside` elsewhere
        fan = estimate_fan_mask(dc["root"], "TRAIN", dc["image_size"], dc.get("cache_dir"))
        pixel_weight = torch.from_numpy(fan + outside * (1 - fan))
        save_grid(out / "fan_mask.png", (fan * 255).astype(np.uint8)[None])
        print(f"Fan mask: {fan.mean():.1%} of pixels inside; weight outside = {outside}")
    loss_fn = CompoundLoss(**loss_cfg, pixel_weight=pixel_weight).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=vc["lr"], betas=(0.9, 0.99), weight_decay=0.0)
    step = 0
    if args.resume:
        ck = load_checkpoint(args.resume)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]

    logger, it = Logger(out), infinite(train_dl)
    model.train()
    while step < vc["steps"]:
        b = to_device(next(it), device)
        with autocast(device, amp):
            recon, mlog, mu, logvar = model(b["image"])
        loss, logs = loss_fn(recon, b["image"], mlog, b["mask"], b["has_mask"], mu, logvar)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % vc["log_every"] == 0:
            logger.log(step, grad_norm=float(gn), **logs)
        if step % vc["save_every"] == 0 or step == vc["steps"]:
            logger.log(step, **evaluate(model, val_dl, device, amp))
            vb = to_device(next(iter(val_dl)), device)
            with torch.no_grad(), autocast(device, amp):
                rec = model(vb["image"][:8], sample=False)[0]
            imgs = torch.cat([vb["image"][:8], rec.float().clamp(-1, 1)])[:, 0]
            save_grid(out / f"recon_{step:07d}.png", to_uint8(imgs), nrow=min(8, imgs.shape[0] // 2))
            save_checkpoint(out / "vae_last.pt", config=model.config, model=model.state_dict(),
                            opt=opt.state_dict(), step=step)

    # Calibrate latent_scale so the diffusion models see ~unit-variance latents.
    model.eval()
    mus = []
    with torch.no_grad():
        for i, batch in enumerate(train_dl):
            if i >= vc.get("scale_batches", 50):
                break
            with autocast(device, amp):
                mus.append(model.encode(batch["image"].to(device))[0].float().cpu())
    std = torch.cat(mus).std().item()
    model.latent_scale.fill_(1.0 / std)
    print(f"Latent std {std:.4f} -> latent_scale {1.0 / std:.4f}")
    save_checkpoint(out / "vae.pt", config=model.config, model=model.state_dict(), step=step)
    print(f"Saved {out / 'vae.pt'}")


if __name__ == "__main__":
    main()
