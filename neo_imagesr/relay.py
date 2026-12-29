"""Single-frame RelayVSR for the Comfy-Org INT8 ConvRot and Flash pairs."""

from contextlib import contextmanager
from inspect import signature
from pathlib import Path
from threading import Timer

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from .engine import BF, Projections


def rotary_grid(h, w, axes, device):
    """The time coordinate is zero for both the reference and the only frame."""
    import comfy_kitchen as ck

    angles = []
    positions = (torch.zeros(1, device=device), torch.arange(h, device=device)[:, None], torch.arange(w, device=device))
    for pos, dim in zip(positions, axes):
        freq = 10000 ** (-torch.arange(0, dim, 2, device=device).float() / dim)
        angles.append((pos[..., None] * freq).expand(1, h, w, -1))
    phase = torch.cat(angles, -1).unsqueeze(-2)
    cos, sin = phase.cos(), phase.sin()

    if phase.is_cuda and hasattr(ck, "apply_rope"):
        # Comfy-Kitchen expects [batch, tokens, 1, pairs, 2, 2].
        matrix = torch.stack((cos, -sin, sin, cos), -1).unflatten(-1, (2, 2))
        return h, w, matrix.flatten(1, 2)
    return h, w, (cos, sin)


def rotate_pair(q, k, grid):
    """Rotate adjacent pairs, including Flash's unequal query and key head counts."""
    _, _, freqs = grid
    if isinstance(freqs, torch.Tensor):
        from comfy_kitchen import apply_rope

        qr, kr = apply_rope(q.flatten(1, 2), k.flatten(1, 2), freqs)
        return qr.view_as(q), kr.view_as(k)

    cos, sin = freqs

    def rotate(x):
        """Apply the interleaved rotation in PyTorch when the fused operation is unavailable."""
        a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).to(x.dtype)

    return rotate(q), rotate(k)


def modulate(x, shift, scale):
    """Apply layer normalization followed by per-feature scaling and shifting."""
    import comfy_kitchen as ck

    if x.is_cuda and hasattr(ck, "adaln"):
        return ck.adaln(x, scale, shift, eps=1e-6)
    return F.layer_norm(x, (3072,), eps=1e-6) * (1 + scale) + shift


# Forge serializes jobs. Only retain weights while waiting for the next image.
_pending = {}


@contextmanager
def batch_cache(batch, more):
    """Release on completion or failure, also expiring abandoned Extras batches."""
    cache = None
    if _pending:
        previous, (slot, timer) = _pending.popitem()
        timer.cancel()
        if previous == batch:
            cache = slot.get("weights")
        slot.clear()
    if more and cache is None:
        cache = WeightCache()
    try:
        yield cache
        if more and cache.entries:
            # An interrupted job or an unreadable last file can skip the final callback.
            slot = {"weights": cache}
            timer = Timer(30, slot.clear)
            timer.daemon = True
            timer.start()
            _pending[batch] = slot, timer
            cache = None
    finally:
        if cache is not None:
            cache.clear()


class WeightCache:
    """Retain a stable subset of Wan weights between images in one batch."""

    def __init__(self):
        """Start with an empty cache and no GPU memory budget."""
        self.clear()

    def clear(self):
        """Drop retained tensors and reset the checkpoint identity and byte counters."""
        self.key = None
        self.entries = {}
        self.used = self.limit = 0

    def prepare(self, model, device, pixels):
        """Invalidate stale weights and trim the cache to leave room for the padded output."""
        path = Path(model).resolve()
        stat = path.stat()
        key = (path, stat.st_size, stat.st_mtime_ns, stat.st_ino, device)
        if key != self.key:
            self.clear()
            self.key = key
        # Allow for allocator overhead, streaming a projection, and resolution-dependent
        # activations. Budget 96 bytes per output pixel plus a fixed 768 MiB margin.
        free, _ = torch.cuda.mem_get_info(device)
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        reserve = (768 << 20) + pixels * 96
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


class Wan(Projections):
    def __init__(self, state, device, cache=None):
        """Initialize the Wan checkpoint reader with an optional batch weight cache."""
        super().__init__(state, device)
        self.cache = cache

    def get(self, name):
        """Reuse individual Wan tensors while leaving projection biases to the projection cache."""
        if self.cache is None or name.endswith(".bias"):
            return super().get(name)
        return self.cache.load(name, super().get, name)

    def projection(self, x, name):
        """Load or reuse the projection and its bias for the requested activation dtype."""
        if self.cache is None:
            return super().projection(x, name)
        return self.cache.load((name, x.dtype), super().projection, x, name)

    def rms(self, x, name):
        """Apply RMS normalization with the named Wan weights in the input dtype."""
        return F.rms_norm(x, (x.size(-1),), self.get(name + ".weight").to(x.dtype), 1e-6)

    def input_projection(self, pixels, noise, factor):
        """Combine low-resolution image features with patch embeddings of the noise."""
        if factor == 4:
            pixels = F.interpolate(pixels, scale_factor=4, mode="bilinear", align_corners=False)
        x = F.pixel_unshuffle(pixels, 4 * factor).to(BF)
        for i in (1, 2):
            prefix = f"lq_proj_in.conv{i}"
            x = F.conv2d(x, self.get(prefix + ".weight").to(BF), self.get(prefix + ".bias").to(BF), i, i - 1)
            x = F.silu(self.rms(x.movedim(1, -1), f"lq_proj_in.norm{i}")).movedim(-1, 1)
        low = self.linear(x.flatten(2).transpose(1, 2), "lq_proj_in.linear")
        patch = F.conv2d(noise, self.get("patch_embedding.weight").squeeze(2).float(),
                         self.get("patch_embedding.bias").float(), stride=2)
        return low + patch.flatten(2).transpose(1, 2).to(BF)

    def attention(self, x, source, name, grid=None):
        """Use windowed self-attention with a rotary grid or global cross-attention without one."""
        from comfy_kitchen import window_attention

        q = self.rms(self.linear(x, name + ".q"), name + ".norm_q")
        k = self.rms(self.linear(source, name + ".k"), name + ".norm_k")
        v = self.linear(source, name + ".v")
        if grid is None:
            heads = [t.view(1, -1, 24, 128).transpose(1, 2) for t in (q, k, v)]
            out = F.scaled_dot_product_attention(*heads).transpose(1, 2)
        else:
            h, w = grid[:2]
            q, k, v = (t.view(1, h, w, 24, 128) for t in (q, k, v))
            q, k = rotate_pair(q, k, grid)
            out = window_attention(q[:, None], k[:, None], v[:, None], (22, 40))
        return self.linear(out.reshape_as(x), name + ".o")

    def ffn_residual(self, x, y, name, gate):
        """Fuse GELU and the gated update for INT8 ConvRot when supported."""
        weight, bias = self.projection(y, name)
        fused = getattr(weight, "linear_input_act", None)
        if y.is_cuda and fused is not None:
            from comfy_kitchen.tensor import TensorWiseINT8Layout

            if weight.layout_cls is TensorWiseINT8Layout and "residual_scale" in signature(fused).parameters:
                out = fused(y, bias, input_act="gelu_tanh", residual=x, residual_scale=gate.reshape(-1))
                if out is not NotImplemented:
                    return out
        return x.addcmul_(F.linear(F.gelu(y, approximate="tanh"), weight, bias), gate)

    def predict(self, pixels, noise, factor, step):
        """Estimate the clean latent from noise and input pixels in one Euler step."""
        h, w = (n // 2 for n in noise.shape[-2:])
        grid = rotary_grid(h, w, (44, 42, 42), self.device)
        x = self.input_projection(pixels, noise, factor)
        # One Euler step from sigma 1 to 0, with Wan's 1000-step time embedding.
        phase = 1000 * 10000 ** (-torch.arange(128, device=self.device).float() / 128)
        t = torch.cat((phase.cos(), phase.sin())).view(1, 1, -1).to(BF)
        t = self.linear(F.silu(self.linear(t, "time_embedding.0")), "time_embedding.2")
        time = self.linear(F.silu(t), "time_projection.1").view(1, 6, 3072)
        text = self.linear(self.get("positive_conditioning")[None].to(BF), "text_embedding.0")
        text = self.linear(F.gelu(text, approximate="tanh"), "text_embedding.2")
        for i in range(30):
            step(i)
            prefix = f"blocks.{i}."
            m = (time + self.get(prefix + "modulation").to(BF)).chunk(6, 1)
            y = modulate(x, m[0], m[1])
            x.addcmul_(self.attention(y, y, prefix + "self_attn", grid), m[2])
            y = F.layer_norm(x, (3072,), self.get(prefix + "norm3.weight").to(BF),
                             self.get(prefix + "norm3.bias").to(BF), 1e-6)
            x.add_(self.attention(y, text, prefix + "cross_attn"))
            y = self.linear(modulate(x, m[3], m[4]), prefix + "ffn.0")
            x = self.ffn_residual(x, y, prefix + "ffn.2", m[5])
        x = modulate(x, *(t + self.get("head.modulation").to(BF)).chunk(2, 1))
        flow = self.linear(x, "head.head").view(1, h, w, 2, 2, 48)
        return noise - flow.permute(0, 5, 1, 3, 2, 4).reshape_as(noise).float()


class Flash(Projections):
    def get(self, name):
        """Load a Flash tensor onto the inference device in bfloat16."""
        return super().get(name).to(BF)

    def norm(self, x, name):
        """Apply RMS normalization over the last dimension using the named Flash weights."""
        return F.rms_norm(x, (x.size(-1),), self.get(name + ".weight"), 1e-5)

    def block(self, x, prefix, grid, reference=None):
        """Run a Flash block and return keys and values for reuse only on the reference pass."""
        from comfy_kitchen import window_attention

        h, w = grid[:2]
        y = self.norm(x, prefix + "attention_norm")
        attn = prefix + "attention."
        source = attn + ("condition_" if reference is None else "")
        q = self.linear(y, attn + "query").view(1, h, w, 8, 64)
        k = self.norm(self.linear(y, source + "key").view(1, h, w, 2, 64), attn + "key_norm")
        v = self.norm(self.linear(y, source + "value").view(1, h, w, 2, 64), attn + "value_norm")
        q, k = rotate_pair(q, k, grid)
        q, k, v = q[:, None], k[:, None], v[:, None]
        windows = [(48, 48)]
        if reference is not None:
            # Both endpoints of the video interval are the same still image.
            k, v = (torch.cat((ref, ref, cur), 1) for ref, cur in zip(reference, (k, v)))
            windows = [(48, 48), (48, 48), (24, 24)]
        y = window_attention(q, k, v, windows, clamp=False)
        x = x + self.linear(y.reshape_as(x), attn + "output")
        y = self.norm(x, prefix + "feed_forward_norm")
        gate, up = self.linear(y, prefix + "feed_forward.gate_up_proj").chunk(2, -1)
        kv = (k, v) if reference is None else None
        return x + self.linear(F.silu(gate) * up, prefix + "feed_forward.down"), kv

    def predict_residual(self, pixels, latent, factor, step):
        """Decode the image and Wan latent into a full-resolution RGB residual."""
        h, w = latent.shape[-2:]
        grid = rotary_grid(h, w, (16, 24, 24), self.device)

        def conv(x, name, stride=1, padding=0):
            """Apply a 2D convolution with the named Flash weights and bias."""
            return F.conv2d(x, self.get(name + ".weight"), self.get(name + ".bias"), stride, padding)

        ref = conv(latent.to(BF), "condition_encoder.projection")
        ref = self.norm(ref.flatten(2).transpose(1, 2), "condition_encoder.norm") + self.get("condition_type_embedding")
        x = pixels.to(BF)
        for i, stride in enumerate((2, 2, 4 // factor)):
            x = F.silu(conv(x, f"lr_encoder.layers.{2*i}", stride, 1))
        x = conv(x, "lr_encoder.layers.6").flatten(2).transpose(1, 2)
        x = self.norm(x, "lr_encoder.norm") + self.get("video_type_embedding")
        for i in range(10):
            step(30 + i)
            prefix = f"backbone.blocks.{i}."
            ref, kv = self.block(ref, prefix, grid)
            x, _ = self.block(x, prefix, grid, kv)
        x = self.linear(F.silu(self.linear(x, "spatial_head.0")), "residual_projection")
        return F.pixel_shuffle(x.transpose(1, 2).reshape(1, 768, h, w), 16)


@torch.inference_mode()
def restore(image, model, vae, factor, seed, device, check, report, detail=1.0, *, cache=None):
    """Retry once without retained weights if the working set exceeds the estimate."""
    device = torch.device(device)
    if cache is not None and detail and device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        width, height = ((n * factor + 31) // 32 * 32 for n in image.size)
        cache.prepare(model, device, width * height)
        try:
            return _restore(image, model, vae, factor, seed, device, check, report, detail, cache)
        except torch.cuda.OutOfMemoryError:
            if not cache.entries:
                raise
            cache.clear()
        check()
        torch.cuda.empty_cache()
    return _restore(image, model, vae, factor, seed, device, check, report, detail, None)


def _restore(image, model, vae, factor, seed, device, check, report, detail, cache):
    """Add the RelayVSR residual scaled by detail to a bicubic upscale of the image."""
    import comfy_kitchen

    if not 0 <= detail <= 1:
        raise ValueError("Detail Strength must be between 0 and 1.")
    if detail and not hasattr(comfy_kitchen, "window_attention"):
        raise RuntimeError("Update Forge's comfy-kitchen to a version with window_attention support.")

    def step(i):
        """Check for cancellation and report progress across both models."""
        check()
        report(i, 40)

    stride = 16 // factor
    w, h = image.size
    pixels = torch.from_numpy(np.array(image.convert("RGB"))).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1
    pixels = F.pad(pixels, (0, -w % (2 * stride), 0, -h % (2 * stride)), mode="replicate")
    if detail:
        shape = (1, 48, pixels.size(2) // stride, pixels.size(3) // stride)
        noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(device)
        with safe_open(str(model), framework="pt", device="cpu") as state:
            latent = Wan(state, device, cache).predict(pixels, noise, factor, step)
        with safe_open(str(vae), framework="pt", device="cpu") as state:
            residual = Flash(state, device).predict_residual(pixels, latent, factor, step)
    result = F.interpolate(pixels, scale_factor=factor, mode="bicubic", align_corners=False)
    if detail:
        result.add_(residual, alpha=detail)
    step(40)
    rgb = result[0, :, :h * factor, :w * factor].permute(1, 2, 0)
    return Image.fromarray(((rgb + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy())
