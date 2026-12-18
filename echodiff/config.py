"""Config loading (YAML + local.yaml + --set overrides) and command-line parsing.

Kept free of PyTorch and OpenCV so lightweight tools (scripts/ablate.py on a login node)
start quickly; ``echodiff.utils`` re-exports everything here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def _parse_value(s: str):
    v = yaml.safe_load(s)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config entries, e.g. --set image_unet.lr=5e-5 data.root=/data/echonet")
    return p


def _merge(base: dict, over: dict) -> None:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v


def _fill_output_dir(node, output_dir: str):
    if isinstance(node, dict):
        return {k: _fill_output_dir(v, output_dir) for k, v in node.items()}
    if isinstance(node, list):
        return [_fill_output_dir(v, output_dir) for v in node]
    if isinstance(node, str):
        return node.replace("{output_dir}", output_dir)
    return node


def load_config(path, overrides=(), use_local=True) -> dict:
    """Load a YAML config, then ``local.yaml`` from the same folder (if present), then ``overrides``.

    ``local.yaml`` holds machine-specific settings (e.g. an ``output_dir`` outside a
    synced folder) without editing the shared config. Finally every ``{output_dir}``
    in a string value is replaced by ``output_dir`` (default ``runs``).
    """
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    local = path.with_name("local.yaml")
    if use_local and local.exists() and local.resolve() != path.resolve():
        with open(local) as f:
            _merge(cfg, yaml.safe_load(f) or {})
    for item in overrides:
        key, _, value = item.partition("=")
        d = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = _parse_value(value)
    cfg.setdefault("output_dir", "runs")
    return _fill_output_dir(cfg, str(cfg["output_dir"]))


def synthetic_path(cfg: dict, name_or_path) -> Path:
    """A synthetic dataset folder: a bare name means ``<output_dir>/synthetic/<name>``, anything else is a path."""
    p = Path(name_or_path)
    return Path(cfg["output_dir"]) / "synthetic" / p if len(p.parts) == 1 and not p.is_absolute() else p


def parse(parser: argparse.ArgumentParser):
    args = parser.parse_args()
    return args, load_config(args.config, args.set)
