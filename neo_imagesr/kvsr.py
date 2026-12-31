# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Kandinsky 6 VSR 2.0 inference with a single GPU and staged weights."""

import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .cache import ModelCache

BF = torch.bfloat16


def discover(root):
    """Find Kandinsky VSR transformers, causal VAEs and latent upscalers by scale."""
    root = Path(root)

    def files(folder, pattern):
        """Map relative dropdown labels to matching checkpoints under a model directory."""
        base = root / folder
        return {p.relative_to(base).as_posix(): p for p in sorted(base.rglob(pattern))}

    models = files("Stable-diffusion", "kandinsky6_vsr_2.0_distilled2steps*.safetensors")
    vaes = files("VAE", "kandinsky_kvae_3d_2.0_t4s16*.safetensors")
    upscalers = {}
    for scale in (2, 4):
        for folder in ("latent_upscale_models", "VAE", "Stable-diffusion"):
            matches = files(folder, f"kandinsky6_sr_latent_upscaler_x{scale}*.safetensors")
            if matches:
                upscalers[scale] = next(iter(matches.values()))
                break
    return models, vaes, upscalers


def cast_to(tensor, dtype, device):
    """Move a tensor to the requested device and precision."""
    return tensor.to(device=device, dtype=dtype, non_blocking=True)


def cast_bias_weight(conv, x=None, *, dtype=None, device=None, **kwargs):
    """Match convolution weights and bias to the input or an explicit device and dtype."""
    if x is not None:
        dtype, device = x.dtype, x.device
    bias = None if conv.bias is None else cast_to(conv.bias, dtype, device)
    return cast_to(conv.weight, dtype, device), bias, None


def apply_rope1(x, rope):
    """Apply rotary position embeddings to adjacent feature pairs."""
    pairs = x.float().unflatten(-1, (-1, 2))
    return (rope * pairs.unsqueeze(-2)).sum(-1).flatten(-2).to(x.dtype)


def dense_attention(q, k, v, heads, **kwargs):
    """Compute scaled dot-product attention and merge the output heads."""
    return F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v))).transpose(1, 2).flatten(2)


def load_dit(path):
    """Construct the CPU transformer and unpack ConvRot weights and sampler settings."""
    from comfy_kitchen.tensor import QuantizedTensor

    from .kvsr_runtime.video.model import KandinskyVSRDiT
    from .reference import _read_convrot_weight

    device = torch.device("cpu")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata()
        model = KandinskyVSRDiT(**json.loads(meta["architecture"]), rope_scale=json.loads(meta["rope_scale"]),
                                attention=json.loads(meta["attention"]), device="meta", dtype=BF, operations=nn)
        model.requires_grad_(False)
        keys = set(f.keys())
        weights = {}
        for name, target in model.named_parameters():
            value = f.get_tensor(name)
            layer = name.removesuffix(".weight")
            marker = layer + ".comfy_quant"
            if name.endswith(".weight") and marker in keys:
                config = json.loads(bytes(f.get_tensor(marker).tolist()))
                value = QuantizedTensor(*_read_convrot_weight(f, layer, value, target.shape, config, device))
            else:
                value = value.to(device=device, dtype=target.dtype)
            weights[name] = value
        model.load_state_dict(weights, assign=True)
    return model.eval(), json.loads(meta["sampler"]), json.loads(meta["sr"])


def load_codec(path):
    """Build the causal video autoencoder and read its latent scaling factor."""
    from .kvsr_runtime.video.kvae import KVAEModel

    with safe_open(str(path), framework="pt") as f:
        config = json.loads(f.metadata()["kandinsky_sr.kvae"])
    model = KVAEModel(config, dtype=BF, device="meta")
    model.load_state_dict(load_file(str(path)), assign=True)
    return model.eval(), config["scaling_factor"]


def load_upscaler(path, scale):
    """Load a latent upscaler after checking that its scale matches the tile plan."""
    from .kvsr_runtime.video.latent_upscaler import LatentUpscalerModel

    with safe_open(str(path), framework="pt") as f:
        config = json.loads(f.metadata()["kandinsky_sr.latent_upscaler"])
    if config["scale"] != scale:
        raise ValueError("The latent upscaler scale does not match the selected scale.")
    model = LatentUpscalerModel(config, dtype=BF, device="meta")
    model.load_state_dict(load_file(str(path)), assign=True)
    return model.eval()


@contextmanager
def staged(model, device):
    """Keep the original CPU parameters intact and release GPU copies after each stage."""
    original = model.state_dict(keep_vars=True)
    try:
        model.load_state_dict({k: v.to(device, non_blocking=True) for k, v in original.items()}, assign=True)
        yield
    finally:
        model.load_state_dict(original, assign=True)


def tile_grid(height, width, side):
    """Compute vertical and horizontal tile origins for the selected KVAE pass."""
    from .tiling import tile_positions

    if side == 28:
        # Fast decoder tiles cover 448 px. Keep at least 48 px of shared context
        # and spread the overlap evenly instead of duplicating a near-edge tile.
        def positions(n):
            """Distribute tile origins evenly while preserving at least three latent pixels of overlap."""
            if n <= side:
                return [0]
            steps = math.ceil((n - side) / (side - 3))
            return [round(i * (n - side) / steps) for i in range(steps + 1)]

        return positions(height), positions(width)
    return tuple(tile_positions(n, side, side * 3 // 4) for n in (height, width))


def spatial_pass(source, side, scale, run, check):
    """Blend overlapping KVAE tiles on the CPU. Input and output use TCHW."""
    from .tiling import boundary_aware_window

    h, w = source.shape[-2:]
    th, tw = min(h, side), min(w, side)
    ys, xs = tile_grid(h, w, side)
    acc = None
    for y in ys:
        for x in xs:
            check()
            tile = run(source[..., y:y+th, x:x+tw]).cpu()
            if len(xs) == len(ys) == 1:
                return tile
            if acc is None:
                acc = torch.zeros(*tile.shape[:2], int(h * scale), int(w * scale))
                weights = torch.zeros_like(acc[0, 0])
            mask = boundary_aware_window(*tile.shape[-2:], top=y == 0, bottom=y == ys[-1],
                                         left=x == 0, right=x == xs[-1], device="cpu")
            rows = slice(int(y * scale), int((y + th) * scale))
            cols = slice(int(x * scale), int((x + tw) * scale))
            acc[..., rows, cols].addcmul_(tile.float(), mask)
            weights[rows, cols].add_(mask)
    return acc.div_(weights.clamp_min_(1e-8))


def encode(codec, video, device, check, side, advance):
    """Encode overlapping RGB tiles into a single temporal latent sequence."""
    from .kvsr_runtime.video.kvae import encode_sizes

    def run(tile):
        """Encode consecutive segments of one tile while preserving causal context."""
        chunks = torch.split(tile.permute(1, 0, 2, 3)[None], encode_sizes(len(tile), 4), dim=2)
        parts = []
        for z in codec.encode_segments((c.to(device).float() / 128 - 1).to(BF) for c in chunks):
            check()
            parts.append(z[0].transpose(0, 1).float().cpu())
            advance(1 / len(chunks))
        return torch.cat(parts)

    with staged(codec.encoder, device):
        return spatial_pass(video, side, 1 / 16, run, check)


def decode(codec, scaling, latent, device, check, side, advance):
    """Decode the latent canvas in tiles with shared half-precision convolution weights."""
    from .kvsr_runtime.video.kvae import SpatialNorm3D, to_uint8

    # Fast KVAE stages causal convolutions in fp16. Only the modulation
    # convolutions run directly on the original bf16 weights.
    norms = nn.ModuleList(m for m in codec.decoder.modules() if isinstance(m, SpatialNorm3D))
    weights = {}

    def run(tile):
        """Decode one tile with its own causal history and return eight-bit RGB frames."""
        z = (tile.transpose(0, 1)[None] / scaling).to(device, BF)
        cache = {"w16": weights}
        parts = []
        for i, chunk in enumerate(z.split(1, dim=2)):
            check()
            out = codec.decoder.forward_fast(chunk, cache, i == 0)
            parts.append(to_uint8(out[0].transpose(0, 1)).cpu())
            advance(1 / z.shape[2])
        return torch.cat(parts)

    with staged(norms, device):
        return spatial_pass(latent.permute(0, 3, 1, 2), side, 16, run, check)


@torch.inference_mode()
def restore(images, paths, scale, seed, offset, device, check, report, small=False, *, mode="Fast", cache=None):
    """Upscale one temporal window and remove spatial and temporal padding."""
    if not (Path(__file__).parent / "kvsr_runtime/revision").is_file():
        raise RuntimeError("Missing Kandinsky VSR runtime. Restart Forge with extension installers enabled.")
    from .kvsr_runtime.video import pipeline, sampler

    if mode not in ("Fast", "Exact"):
        raise ValueError("Select Fast or Exact for Kandinsky VSR.")
    if cache is None:
        cache = ModelCache()
    model_path, vae, up_path = paths
    video = torch.from_numpy(np.stack([np.asarray(im.convert("RGB")) for im in images])).permute(0, 3, 1, 2)
    length = max(9, pipeline.aligned_length(len(images)))
    plan = pipeline.Plan(length, *video.shape[-2:], scale, 0.2)
    if length > len(images):
        video = torch.cat((video, video[-1:].expand(length - len(images), -1, -1, -1)))
    if plan.pre != 1:
        video = pipeline.pre_upscale(video, plan.pre)
    enc_side, dec_side = (384, 16) if small else (512, 28 if mode == "Fast" else 24)
    enc_y, enc_x = tile_grid(*plan.padded, enc_side)
    dec_y, dec_x = tile_grid(*(n * plan.tiling // 16 for n in plan.padded), dec_side)
    total = len(enc_y) * len(enc_x) + 3 * len(plan.tiles) + len(dec_y) * len(dec_x)
    completed = 0

    def advance(count=1):
        """Report completed encoder, upscaler, denoising or decoder work units."""
        nonlocal completed
        completed += count
        report(completed, total)

    report(0, total)
    codec, scaling = cache.load(vae, load_codec, vae)
    latent = encode(codec, pipeline.pad(video, *plan.padded), device, check, enc_side, advance)
    del video
    # Staging already releases the previous model. Reuse its allocator blocks
    # between stages unless we're running the low-memory path.
    if small:
        torch.cuda.empty_cache()
    up = cache.load(up_path, load_upscaler, up_path, plan.tiling)
    starts = []
    h, w = (n // 16 for n in plan.tile)
    with staged(up, device):
        for top, left in plan.tiles:
            check()
            y, x = top // 16, left // 16
            tile = latent[:, :, y:y+h, x:x+w].transpose(0, 1)[None].to(device, BF) * scaling
            starts.append(up(tile)[0].permute(1, 2, 3, 0).float().cpu())
            advance()
    del up, tile, latent
    if small:
        torch.cuda.empty_cache()
    dit, settings, sr = cache.load(model_path, load_dit, model_path)
    kernels = pipeline.dit_kernels(mode.lower(), device)
    results = []
    with staged(dit, device):
        for i, tile in enumerate(starts):
            check()
            start = sampler.degraded_start(tile, seed + i, sr["lq_noise_scale"], sr["lq_noise_type"], first_frame=offset // 4)
            out = sampler.sample_piflow(dit, start.to(device), settings, BF, {"check": check},
                                        callback=lambda: advance(2 / settings["nfe"]), kernels=kernels)
            results.append(out.cpu())
    del dit, starts, out
    if small:
        torch.cuda.empty_cache()
    canvas = pipeline.blend_latents(results, plan, "cpu")
    decoded = decode(codec, scaling, canvas, device, check, dec_side, advance)
    h, w = plan.out_size
    target = tuple(2 * round(n * scale / 2) for n in images[0].size)
    output = []
    for frame in decoded[:len(images)]:
        check()
        image = Image.fromarray(frame[:, :h, :w].permute(1, 2, 0).byte().numpy())
        if image.size != target:
            image = image.resize(target, Image.Resampling.LANCZOS)
        output.append(image)
    return output
