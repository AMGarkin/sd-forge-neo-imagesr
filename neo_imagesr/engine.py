# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Single-image Kandinsky SR, streaming one projection at a time from safetensors."""

import json
import logging
from contextlib import nullcontext
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

from . import reference as ref
from .strength import CREATIVITY_TIMESTEPS
from .tiling import boundary_aware_window, pad_to_min_tile, tile_positions

BF = torch.bfloat16
TIMES = sorted({t for values in CREATIVITY_TIMESTEPS.values() for t in values} | {0.01, 0.02})


@lru_cache(maxsize=4)
def probe_triton(device):
    """Compile and run the fused kernels once per CUDA device."""
    from . import _fused

    with torch.cuda.device(device):
        x = torch.zeros(1, 1, 2560, device=device)
        m = x[0, 0].bfloat16()
        y = _fused.norm(x, m, m)
        _fused.update(x, y, m)
        _fused.update(x, y, m, m.float())
        q = y.view(1, 1, 20, 128)
        n = SimpleNamespace(weight=m[:128], eps=None)
        _fused.norm_rope(q, q, ref._rope(1, 1, device), n, n)
        torch.cuda.synchronize(device)
    return _fused


def select_kernels(mode, device):
    """Choose the requested implementation and allow automatic fallback during initialization."""
    if mode == "PyTorch":
        return None
    try:
        return probe_triton(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        if mode == "Triton":
            raise RuntimeError(f"Triton unavailable: {exc}") from exc
        logging.getLogger(__name__).warning("Using PyTorch because Triton initialization failed: %s", exc)
        return None


def load_vae(path, device):
    """Load a standalone FLUX.1 autoencoder for deterministic latent encoding."""
    from backend.nn.vae import IntegratedAutoencoderKL

    weights = load_file(str(path))
    for prefix in ("first_stage_model.", "vae."):
        if prefix + "decoder.conv_in.weight" in weights:
            weights = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
    if "decoder.conv_in.weight" not in weights or weights["decoder.conv_in.weight"].shape[1] != 16:
        raise ValueError("Select a FLUX.1 VAE (ae.safetensors)")
    with torch.device("meta"):
        model = IntegratedAutoencoderKL(
            block_out_channels=(128, 256, 512, 512),
            layers_per_block=2,
            latent_channels=16,
            use_quant_conv="quant_conv.weight" in weights,
            use_post_quant_conv="post_quant_conv.weight" in weights,
        )
    model.load_state_dict(weights, assign=True)
    return model.eval().to(device=device, dtype=BF, non_blocking=True)


class Projections:
    """Stream floating-point and ConvRot layers from an open safetensors file."""

    def __init__(self, state, device):
        """Cache the checkpoint keys and set the target device for tensor transfers."""
        self.state, self.device = state, device
        self.keys = set(state.keys())

    def get(self, name):
        """Queue immutable checkpoint data on the same stream as its consumer."""
        return self.state.get_tensor(name).to(self.device, non_blocking=True)

    def projection(self, x, name):
        """Load the weight and optional bias for one floating-point or ConvRot projection."""
        weight = self.state.get_tensor(name + ".weight")
        bias = self.get(name + ".bias").to(x.dtype) if name + ".bias" in self.keys else None
        if name + ".comfy_quant" in self.keys:
            from comfy_kitchen.tensor import QuantizedTensor

            marker = json.loads(bytes(self.state.get_tensor(name + ".comfy_quant").tolist()))
            if marker["format"] not in ("int8_tensorwise", ref.W4A8_FORMAT):
                raise ValueError(f"Unknown quantization in {name}")
            weight = QuantizedTensor(
                *ref._read_convrot_weight(self.state, name, weight, (weight.shape[0], x.size(-1)), marker, self.device)
            )
        else:
            weight = weight.to(device=self.device, dtype=x.dtype, non_blocking=True)
        return weight, bias

    def linear(self, x, name):
        """Apply a floating-point or ConvRot projection loaded on demand."""
        return F.linear(x, *self.projection(x, name))


class WeightCache:
    """Retain a stable subset of weights between images in one batch."""

    def __init__(self):
        """Start with an empty cache and no GPU memory budget."""
        self.clear()

    def clear(self):
        """Drop retained tensors and reset the checkpoint identity and byte counters."""
        self.key = None
        self.entries = {}
        self.used = self.limit = 0

    def prepare(self, model, device, pixels, *, reserve=768 << 20):
        """Invalidate stale weights and trim the cache to leave room for the padded output."""
        path = Path(model).resolve()
        stat = path.stat()
        key = (path, stat.st_size, stat.st_mtime_ns, stat.st_ino, device)
        if key != self.key:
            self.clear()
            self.key = key
        # Allow for allocator overhead, streaming a projection, and resolution-dependent
        # activations. Budget 96 bytes per output pixel plus the model-specific margin.
        free, _ = torch.cuda.mem_get_info(device)
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        reserve += pixels * 96
        self.limit = max(0, free + self.used - reserve)
        while self.used > self.limit:
            _, (_, size) = self.entries.popitem()
            self.used -= size

    def load(self, name, loader, *args):
        """Reuse a cached value or retain the loaded tensors if they fit the remaining budget."""
        if name in self.entries:
            return self.entries[name][0]
        value = loader(*args)
        tensors = value if isinstance(value, tuple) else (value,)
        size = sum(t.nbytes for t in tensors if t is not None)
        if self.used + size <= self.limit:
            self.entries[name] = value, size
            self.used += size
        return value


class CachedProjections(Projections):
    """Reuse checkpoint tensors and projections within the shared GPU memory budget."""

    def __init__(self, state, device, cache=None):
        """Initialize the checkpoint reader with an optional batch weight cache."""
        super().__init__(state, device)
        self.cache = cache

    def get(self, name):
        """Reuse individual tensors while leaving projection biases to the projection cache."""
        if self.cache is None or name.endswith(".bias"):
            return super().get(name)
        return self.cache.load((type(self), name), super().get, name)

    def projection(self, x, name):
        """Load or reuse the projection and its bias for the requested activation dtype."""
        if self.cache is None:
            return super().projection(x, name)
        return self.cache.load((type(self), name, x.dtype), super().projection, x, name)


class Transformer(CachedProjections):
    """Run the Flash or standard Kandinsky ImageSR transformer one block at a time."""

    def __init__(self, state, device, factor, creativity, check):
        """Infer the transformer layout and select a calibrated timestep from the checkpoint."""
        super().__init__(state, device)
        self.check = check
        self.flash = "bridge.weight" in self.keys
        self.depth = 47 if self.flash else 50
        meta = state.metadata() or {}
        cfg = json.loads(meta.get("kandinsky-imagesr.transformer_config", meta.get("config", "{}")))
        n = state.get_slice("time_embed_table").get_shape()[0]
        times = cfg.get("baked_timesteps", TIMES if n == 26 else TIMES[-19:])
        self.t = CREATIVITY_TIMESTEPS[factor][creativity]
        if len(times) != n or self.t not in times:
            raise ValueError("Unsupported timestep for this checkpoint. Try 2x or 4x.")
        self.index = times.index(self.t)

    def __call__(self, z):
        """Predict the flow correction for a single latent image."""
        fused = self.fused
        norm = fused.norm if fused else partial(ref._norm, dtype=BF)
        update = fused.update if fused else ref._add
        h, w = z.shape[-2] // 2, z.shape[-1] // 2
        patches = z.reshape(1, 16, h, 2, w, 2).permute(0, 2, 4, 3, 5, 1).reshape(1, h * w, 64)
        x = self.linear(patches.to(BF), "visual_embeddings.in_layer").float()
        rope = ref._rope(h, w, self.device)
        time = self.get("time_embed_table")[self.index].float()
        for i in range(self.depth):
            self.check()
            if self.flash and i == 35:
                x.add_(self.linear(x.to(BF), "bridge").float()).add_(self.get("bridge_bias"))
            base = f"visual_transformer_blocks.{i}."
            if base + "visual_modulation_table" in self.keys:
                m = self.get(base + "visual_modulation_table")[self.index].chunk(6, -1)
            else:
                parts = self.linear(F.silu(time), base + "visual_modulation.out_layer").chunk(9)
                m = parts[:3] + parts[6:]
            a = base + "self_attention."
            u = norm(x, m[0], m[1])
            if self.flash:
                q, k, v = self.linear(u, a + "qkv").chunk(3, -1)
            else:
                q, k, v = (self.linear(u, a + "to_" + key) for key in ("query", "key", "value"))
            del u
            q, k, v = (t.reshape(1, h * w, -1, 128) for t in (q, k, v))
            qn = SimpleNamespace(weight=self.get(a + "query_norm.weight"), eps=None)
            kn = SimpleNamespace(weight=self.get(a + "key_norm.weight"), eps=None)
            if fused:
                q, k = fused.norm_rope(q, k, rope, qn, kn)
            else:
                q, k = ref._rotate(q, qn, rope), ref._rotate(k, kn, rope)
            if self.flash:
                y = ref.neighborhood(*(t.unflatten(1, (h, w)) for t in (q, k, v)))
            else:
                y = F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v))).transpose(1, 2)
            del q, k, v
            update(
                x,
                self.linear(y.reshape(1, h * w, -1), a + "out_layer"),
                m[2],
                self.get(base + "xattn_bias_table")[self.index],
            )
            del y
            ff = base + "feed_forward."
            u = self.linear(norm(x, m[3], m[4]), ff + "in_layer")
            update(x, self.linear(F.gelu(u), ff + "out_layer"), m[5])
            del u
        shift, scale = self.linear(F.silu(time), "out_layer.modulation.out_layer").chunk(2)
        out = self.linear(ref._norm(x, shift, scale, BF), "out_layer.out_layer")
        pred = out.view(1, h, w, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape_as(z)
        return z - self.t * pred.float()


@torch.inference_mode()
def upscale(
    image,
    checkpoint,
    vae_path,
    factor,
    creativity,
    device,
    check=lambda: None,
    progress=lambda i, n: None,
    kernels="PyTorch",
    *,
    cache=None,
):
    """Run a native ImageSR pass and blend overlapping tiles for large outputs."""
    # A single tile has no second pass to benefit from retained weights.
    if cache is not None and cache.single and max(image.size) <= 1024 // factor:
        cache = None

    def build(state):
        """Build the ImageSR transformer and VAE and configure their shared weight budget."""
        model = Transformer(state, device, factor, creativity, check)
        model.fused = select_kernels(kernels, device)
        vae = cache.load("vae", load_vae, vae_path, device) if cache is not None else load_vae(vae_path, device)
        if cache is not None:
            model.cache = cache.load("weights", WeightCache)
            # Leave space for a full 1024² VAE tile, attention and the CUDA allocator.
            model.cache.prepare(checkpoint, device, 0, reserve=2560 << 20)
        return model, vae

    context = (nullcontext(cache.checkpoint(checkpoint)) if cache is not None
               else safe_open(str(checkpoint), framework="pt", device="cpu"))
    with context as state:
        key = (checkpoint, vae_path, factor, creativity, device, kernels)
        # Different native scales use different timesteps but share weights and VAE.
        model, vae = cache.load(key, build, state) if cache is not None else build(state)

        def encode(t):
            """Encode RGB pixels using the scaled posterior mean."""
            z = vae.encoder((t * 2 - 1).to(BF))
            if vae.quant_conv is not None:
                z = vae.quant_conv(z)
            return z[:, :16].float() * 0.3611

        def decode(z):
            """Decode scaled latents into RGB values in the unit interval."""
            return ((vae.decode((z / 0.3611).to(BF)).float() + 1) / 2).clamp_(0, 1)

        src = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None].float() / 255
        side = 1024 // factor
        if model.flash and max(image.size) <= side:
            tile = src.to(device)
            if factor != 1:
                tile = F.interpolate(tile, scale_factor=factor, mode="bicubic", align_corners=False).clamp_(0, 1)
            h, w = tile.shape[-2:]
            padded = F.pad(tile, (0, max(496 - w, (-w) % 16), 0, max(496 - h, (-h) % 16)), mode="replicate")
            progress(0, 1)
            decoded = decode(model(encode(padded)))[..., :h, :w]
            out = ref.wavelet(decoded, tile).cpu()
            progress(1, 1)
            return to_image(out)
        src, h, w = pad_to_min_tile(src, side)
        ys, xs = [tile_positions(n, side, side * 3 // 4) for n in src.shape[-2:]]
        total = len(ys) * len(xs)
        acc = torch.zeros(1, 3, src.size(2) * factor, src.size(3) * factor)
        weights = torch.zeros_like(acc[:, :1])
        for i, (y, x) in enumerate((y, x) for y in ys for x in xs):
            check()
            progress(i, total)
            tile = src[..., y : y + side, x : x + side].to(device)
            if factor != 1:
                tile = F.interpolate(tile, scale_factor=factor, mode="bicubic", align_corners=False).clamp_(0, 1)
            result = decode(model(encode(tile)))
            if model.flash:
                result = ref.wavelet(result, tile)
            win = boundary_aware_window(
                1024, 1024, top=y == 0, bottom=y == ys[-1], left=x == 0, right=x == xs[-1], device="cpu"
            )
            row, col = y * factor, x * factor
            acc[..., row : row + 1024, col : col + 1024].addcmul_(result.cpu(), win)
            weights[..., row : row + 1024, col : col + 1024].add_(win)
        progress(total, total)
        out = acc[..., : h * factor, : w * factor] / weights[..., : h * factor, : w * factor]
        return to_image(out)


def to_image(out):
    """Validate the output tensor and convert it to an eight-bit RGB image."""
    if not torch.isfinite(out).all():
        raise ValueError("ImageSR produced non-finite pixels")
    return Image.fromarray((out[0].permute(1, 2, 0) * 255).round().byte().numpy())
