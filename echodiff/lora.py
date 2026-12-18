"""Low-Rank Adaptation (LoRA) for Linear and Conv2d layers.

LoRA adds a trainable low-rank update ``W + (alpha / r) * B @ A`` next to a
frozen pretrained weight ``W``. ``B`` is zero-initialised, so an injected model
starts out identical to the original. In this project LoRA is used to adapt
the frozen spatial layers of the trained image U-Net while the new temporal
layers learn motion. It is not used when training from scratch, where it would
only restrict capacity.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.lora_down = nn.Linear(base.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scale


class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, rank: int = 16, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.lora_down = nn.Conv2d(base.in_channels, rank, base.kernel_size, base.stride,
                                   base.padding, base.dilation, bias=False)
        self.lora_up = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scale


# emb_proj: lets the frozen spatial ResBlocks adjust how they use the time + EF embedding.
DEFAULT_TARGETS = ("conv1", "conv2", "qkv", "proj", "emb_proj")


def inject_lora(model: nn.Module, rank: int = 16, alpha: float = 16.0, dropout: float = 0.0,
                module_types=None, target_attrs=DEFAULT_TARGETS) -> list[str]:
    """Wrap ``target_attrs`` of every module of ``module_types`` with LoRA.

    Defaults to the spatial ResBlocks and SpatialSelfAttention layers, so the
    temporal layers (which are trained fully) are never wrapped.
    """
    from .blocks import ResBlock, SpatialSelfAttention

    module_types = module_types or (ResBlock, SpatialSelfAttention)
    replaced = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, module_types):
            continue
        for attr in target_attrs:
            child = getattr(module, attr, None)
            if isinstance(child, nn.Linear):
                setattr(module, attr, LoRALinear(child, rank, alpha, dropout))
            elif isinstance(child, nn.Conv2d) and child.groups == 1:
                setattr(module, attr, LoRAConv2d(child, rank, alpha, dropout))
            else:
                continue
            replaced.append(f"{name}.{attr}")
    return replaced


def lora_parameters(model: nn.Module):
    return [p for n, p in model.named_parameters() if "lora_" in n]


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    """Fold LoRA updates into the base weights and remove the wrappers (for export)."""
    merged = 0
    for module in list(model.modules()):
        for attr, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                child.base.weight += (child.lora_up.weight @ child.lora_down.weight) * child.scale
            elif isinstance(child, LoRAConv2d):
                up = child.lora_up.weight[:, :, 0, 0]                        # (out, r)
                delta = torch.einsum("or,rikl->oikl", up, child.lora_down.weight)
                child.base.weight += delta * child.scale
            else:
                continue
            setattr(module, attr, child.base)
            merged += 1
    return merged
