# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Identify the two Comfy-Org releases without loading weights into memory."""

import json
import logging
from pathlib import Path

from safetensors import SafetensorError, safe_open


def discover(root):
    """Match transformers by projection shape and Flash decoders by config."""
    pairs = {}
    decoders = {}
    for folder, decoder in (("VAE", True), ("Stable-diffusion", False)):
        base = Path(root) / folder
        for path in sorted(base.rglob("*.safetensors")):
            if "relayvsr" not in path.relative_to(base).as_posix().lower():
                continue
            try:
                with safe_open(str(path), framework="pt", device="cpu") as state:
                    keys = set(state.keys())
                    if decoder:
                        if {"lr_encoder.layers.0.weight", "condition_encoder.projection.weight"} <= keys:
                            config = json.loads((state.metadata() or {}).get("config", "{}"))
                            factor = config.get("upscale_factor")
                            if factor in (2, 4):
                                decoders.setdefault(factor, path)
                    elif {"positive_conditioning", "blocks.29.self_attn.q.comfy_quant", "lq_proj_in.conv1.weight"} <= keys:
                        shape = state.get_slice("lq_proj_in.conv1.weight").get_shape()
                        factor = {(768, 192, 1, 1): 2, (768, 768, 1, 1): 4}.get(tuple(shape))
                        if factor:
                            pairs[path.relative_to(base).as_posix()] = (path, decoders.get(factor), factor)
            except (OSError, SafetensorError, ValueError, AttributeError):
                logging.getLogger("Neo ImageSR").warning("Cannot read RelayVSR checkpoint header: %s", path)
    return pairs
