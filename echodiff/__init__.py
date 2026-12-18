"""Latent diffusion for EF-conditioned echocardiogram video generation.

The model classes load lazily, so ``import echodiff.<module>`` for tools that do not need
PyTorch (config, ablation planning) stays fast.
"""
from importlib import import_module

_LAZY = {"GaussianDiffusion": ".diffusion", "CompoundLoss": ".losses", "UNet": ".unet",
         "build_video_unet": ".unet", "VAE": ".vae"}
__all__ = list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        return getattr(import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
