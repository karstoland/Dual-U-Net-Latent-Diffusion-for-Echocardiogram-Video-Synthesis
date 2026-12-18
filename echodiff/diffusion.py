"""Gaussian diffusion: cosine schedule, v-prediction, min-SNR weighting, DDIM + CFG sampling.

The denoising loss is plain MSE on the prediction target. Image-quality losses
(SSIM, GDL, Dice...) do not apply to noise/velocity predictions. See
``losses.py`` and the optional x0 auxiliary loss in ``train_image_unet.py``.
"""
from __future__ import annotations

import math

import torch


def cosine_alphas_cumprod(T: int, s: float = 0.008) -> torch.Tensor:
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    ac = f / f[0]
    betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


def linear_alphas_cumprod(T: int) -> torch.Tensor:
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    return torch.cumprod(1 - betas, 0).float()


class GaussianDiffusion:
    def __init__(self, T: int = 1000, schedule: str = "cosine", prediction: str = "v", min_snr_gamma: float | None = 5.0):
        assert prediction in ("v", "eps")
        self.T, self.prediction, self.min_snr_gamma = T, prediction, min_snr_gamma
        self.ac = cosine_alphas_cumprod(T) if schedule == "cosine" else linear_alphas_cumprod(T)

    def _coef(self, t: torch.Tensor, x: torch.Tensor):
        ac = self.ac.to(x.device)[t]
        shape = (-1,) + (1,) * (x.ndim - 1)
        return ac.sqrt().view(shape), (1 - ac).sqrt().view(shape)

    def q_sample(self, x0, t, noise):
        a, s = self._coef(t, x0)
        return a * x0 + s * noise

    def split_prediction(self, x_t, t, out):
        """Model output -> (x0, eps)."""
        out = out.float()
        a, s = self._coef(t, x_t)
        if self.prediction == "v":
            return a * x_t - s * out, s * x_t + a * out
        return (x_t - s * out) / a, out

    def training_loss(self, model, x0, t=None, noise=None, loss_mask=None, **model_kwargs):
        """Min-SNR weighted MSE on the prediction target.

        loss_mask: optional tensor broadcastable to x0, 1 where the error counts (e.g. 0 on the
        video model's known context frames, which it can copy from its condition).
        """
        b = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.T, (b,), device=x0.device)
        if noise is None:
            noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        out = model(x_t, t, **model_kwargs)
        if self.prediction == "v":
            a, s = self._coef(t, x0)
            target = a * noise - s * x0
        else:
            target = noise
        err = (out.float() - target.float()) ** 2
        dims = tuple(range(1, x0.ndim))
        if loss_mask is None:
            mse = err.mean(dim=dims)
        else:
            m = loss_mask.to(err.dtype).expand_as(err)
            mse = (err * m).sum(dim=dims) / m.sum(dim=dims).clamp(min=1.0)
        if self.min_snr_gamma:
            ac = self.ac.to(x0.device)[t]
            snr = ac / (1 - ac)
            w = snr.clamp(max=self.min_snr_gamma)
            w = w / (snr + 1) if self.prediction == "v" else w / snr
            mse = mse * w
        x0_pred, _ = self.split_prediction(x_t, t, out)
        return mse.mean(), {"t": t, "x0_pred": x0_pred}

    def _guided(self, model, x, t, guidance_scale, model_kwargs):
        if guidance_scale == 1.0 or model_kwargs.get("ef") is None:
            return model(x, t, **model_kwargs)
        b = x.shape[0]
        kw = {k: (torch.cat([v, v]) if torch.is_tensor(v) else v) for k, v in model_kwargs.items()}
        drop = torch.cat([torch.zeros(b, dtype=torch.bool), torch.ones(b, dtype=torch.bool)]).to(x.device)
        out = model(torch.cat([x, x]), torch.cat([t, t]), drop_ef=drop, **kw).float()
        cond, uncond = out.chunk(2)
        return uncond + guidance_scale * (cond - uncond)

    @torch.no_grad()
    def ddim_sample(self, model, shape, steps: int = 50, eta: float = 0.0, guidance_scale: float = 1.0,
                    device="cpu", clip_x0: float | None = None, **model_kwargs):
        x = torch.randn(shape, device=device)
        ac = self.ac.to(device)
        ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        for i, t in enumerate(ts):
            tt = torch.full((shape[0],), t, device=device, dtype=torch.long)
            out = self._guided(model, x, tt, guidance_scale, model_kwargs)
            x0, eps = self.split_prediction(x, tt, out)
            if clip_x0 is not None:
                x0 = x0.clamp(-clip_x0, clip_x0)
                a, s = self._coef(tt, x)
                eps = (x - a * x0) / s
            a_t = ac[t]
            a_prev = ac[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=device)
            sigma = eta * torch.sqrt((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev))
            x = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0 and i + 1 < len(ts):
                x = x + sigma * torch.randn_like(x)
        return x
