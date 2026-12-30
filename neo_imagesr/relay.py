# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Image and video RelayVSR for the Comfy-Org INT8 ConvRot and Flash pairs."""

from contextlib import ExitStack
from inspect import signature

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from .engine import BF, CachedProjections, Projections, WeightCache


def rotary_grid(h, w, axes, device, time=0):
    """Wan uses keyframe positions, Flash uses time zero and minus one."""
    import comfy_kitchen as ck

    angles = []
    positions = (torch.full((1,), float(time), device=device), torch.arange(h, device=device)[:, None], torch.arange(w, device=device))
    for pos, dim in zip(positions, axes, strict=True):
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


class Wan(CachedProjections):
    """Predict RelayVSR keyframe latents with optional temporal attention history."""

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

    def text_planes(self, source, name):
        """Project the fixed text conditioning into reusable cross-attention keys and values."""
        # Reuse the open checkpoint and its key index. Bypass the weight cache
        # for these two large matrices because we cache their smaller outputs.
        key = F.linear(source, *Projections.projection(self, source, name + ".k"))
        value = F.linear(source, *Projections.projection(self, source, name + ".v"))
        return self.rms(key, name + ".norm_k"), value

    def attention(self, x, source, name, grid=None, history=None, layer=0, remember=True):
        """Use windowed self-attention with a rotary grid or global cross-attention without one."""
        from comfy_kitchen import window_attention

        q = self.rms(self.linear(x, name + ".q"), name + ".norm_q")
        if grid is None:
            if self.cache is None:
                k, v = self.text_planes(source, name)
            else:
                k, v = self.cache.load((Wan, name, "text"), self.text_planes, source, name)
            heads = [t.view(1, -1, 24, 128).transpose(1, 2) for t in (q, k, v)]
            out = F.scaled_dot_product_attention(*heads).transpose(1, 2)
        else:
            k = self.rms(self.linear(source, name + ".k"), name + ".norm_k")
            v = self.linear(source, name + ".v")
            h, w = grid[:2]
            q, k, v = (t.view(1, h, w, 24, 128) for t in (q, k, v))
            q, k = rotate_pair(q, k, grid)
            if history is None:
                out = window_attention(q[:, None], k[:, None], v[:, None], (22, 40))
            else:
                past = history[layer]
                # Store the three preceding keyframes as scaled INT8 rows in host
                # memory. Only the current layer needs to be on the GPU.
                rows = torch.stack((k, v))
                planes = [
                    data.to(self.device, non_blocking=True).to(BF) * scales.to(self.device, non_blocking=True)
                    for data, scales in past
                ]
                keys, values = torch.stack([*planes, rows], dim=2).unbind(0)
                out = window_attention(q[:, None], keys, values, (22, 40), temporal_window=4)
                if remember:
                    scale = (rows.abs().amax(-1, keepdim=True) / 127).clamp_min_(torch.finfo(rows.dtype).tiny)
                    packed = (rows.float() / scale.float()).round_().clamp_(-127, 127).to(torch.int8)
                    history[layer] = (*past[-2:], (packed.cpu(), scale.cpu()))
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

    def predict(self, pixels, noise, factor, step, position=0, history=None, remember=True):
        """Estimate the clean latent from noise and input pixels in one Euler step."""
        h, w = (n // 2 for n in noise.shape[-2:])
        grid = rotary_grid(h, w, (44, 42, 42), self.device, position)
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
            x.addcmul_(self.attention(y, y, prefix + "self_attn", grid, history, i, remember), m[2])
            y = F.layer_norm(x, (3072,), self.get(prefix + "norm3.weight").to(BF),
                             self.get(prefix + "norm3.bias").to(BF), 1e-6)
            x.add_(self.attention(y, text, prefix + "cross_attn"))
            y = self.linear(modulate(x, m[3], m[4]), prefix + "ffn.0")
            x = self.ffn_residual(x, y, prefix + "ffn.2", m[5])
        x = modulate(x, *(t + self.get("head.modulation").to(BF)).chunk(2, 1))
        flow = self.linear(x, "head.head").view(1, h, w, 2, 2, 48)
        return noise - flow.permute(0, 5, 1, 3, 2, 4).reshape_as(noise).float()


class Flash(CachedProjections):
    """Decode image residuals using keyframe references and preceding frame features."""

    def _weight(self, name):
        """Transfer one Flash checkpoint tensor to the inference device in bfloat16."""
        return self.state.get_tensor(name).to(device=self.device, dtype=BF, non_blocking=True)

    def get(self, name):
        """Cache Flash weights and biases directly in their inference dtype."""
        if self.cache is None:
            return self._weight(name)
        return self.cache.load((Flash, name), self._weight, name)

    def projection(self, x, name):
        """Return the Flash projection matrix and its optional bias."""
        bias = name + ".bias"
        return self.get(name + ".weight"), self.get(bias) if bias in self.keys else None

    def preload(self):
        # Flash runs on every frame. Reserve its ~61 MiB before Wan fills the cache.
        """Give frequently used Flash weights priority in the shared GPU cache."""
        for name in sorted(self.keys):
            if not name.startswith("condition_rgb_projection."):
                self.get(name)

    def norm(self, x, name):
        """Apply RMS normalization over the last dimension using the named Flash weights."""
        return F.rms_norm(x, (x.size(-1),), self.get(name + ".weight"), 1e-5)

    def block(self, x, prefix, grid, reference=None, past=None, past_grid=None):
        """Return condition keys or a video plane positioned for the next frame."""
        from comfy_kitchen import window_attention

        h, w = grid[:2]
        y = self.norm(x, prefix + "attention_norm")
        attn = prefix + "attention."
        source = attn + ("condition_" if reference is None else "")
        q = self.linear(y, attn + "query").view(1, h, w, 8, 64)
        k = self.norm(self.linear(y, source + "key").view(1, h, w, 2, 64), attn + "key_norm")
        v = self.norm(self.linear(y, source + "value").view(1, h, w, 2, 64), attn + "value_norm")
        raw_k = k
        q, k = rotate_pair(q, k, grid)
        q, k, v = q[:, None], k[:, None], v[:, None]
        windows = [(48, 48)]
        kv = (k, v)
        if reference is not None:
            if past_grid is not None:
                previous_k, _ = rotate_pair(raw_k, raw_k, past_grid)
                kv = (previous_k[:, None], v)
            planes = [*reference]
            if past is not None:
                planes.append(past)
            planes.append((k, v))
            k, v = (torch.cat(items, 1) for items in zip(*planes, strict=True))
            windows = [(48, 48)] * 2 + [(24, 24)] * (len(planes) - 2)
        y = window_attention(q, k, v, windows, clamp=False)
        x = x + self.linear(y.reshape_as(x), attn + "output")
        y = self.norm(x, prefix + "feed_forward_norm")
        gate, up = self.linear(y, prefix + "feed_forward.gate_up_proj").chunk(2, -1)
        return x + self.linear(F.silu(gate) * up, prefix + "feed_forward.down"), kv

    def condition(self, latent, grid, step):
        """Build per-layer Flash attention references from a Wan keyframe latent."""
        ref = F.conv2d(latent.to(BF), self.get("condition_encoder.projection.weight"),
                       self.get("condition_encoder.projection.bias"))
        ref = self.norm(ref.flatten(2).transpose(1, 2), "condition_encoder.norm") + self.get("condition_type_embedding")
        layers = []
        for i in range(10):
            step(30 + i)
            ref, kv = self.block(ref, f"backbone.blocks.{i}.", grid)
            layers.append(kv)
        return layers

    def predict_residual(self, pixels, latent, factor, step):
        """Predict a still-image residual using the same reference for both endpoints."""
        grid = rotary_grid(*latent.shape[-2:], (16, 24, 24), self.device)
        ref = self.condition(latent, grid, step)
        return self.decode(pixels, factor, step, grid, (ref, ref))[0]

    def decode(self, pixels, factor, step, grid, endpoints, history=None, past_grid=None):
        """Decode a residual and collect the attention history for the next frame."""
        h, w = grid[:2]

        def conv(x, name, stride=1, padding=0):
            """Apply a named Flash convolution with its checkpoint bias."""
            return F.conv2d(x, self.get(name + ".weight"), self.get(name + ".bias"), stride, padding)

        x = pixels.to(BF)
        for i, stride in enumerate((2, 2, 4 // factor)):
            x = F.silu(conv(x, f"lr_encoder.layers.{2*i}", stride, 1))
        x = conv(x, "lr_encoder.layers.6").flatten(2).transpose(1, 2)
        x = self.norm(x, "lr_encoder.norm") + self.get("video_type_embedding")
        next_history = []
        for i, refs in enumerate(zip(*endpoints, strict=True)):
            step(30 + i)
            past = history[i] if history else None
            x, kv = self.block(x, f"backbone.blocks.{i}.", grid, refs, past, past_grid)
            if past_grid is not None:
                next_history.append(kv)
        x = self.linear(F.silu(self.linear(x, "spatial_head.0")), "residual_projection")
        return F.pixel_shuffle(x.transpose(1, 2).reshape(1, 768, h, w), 16), next_history


def input_pixels(image, device, stride):
    """Convert an image to normalized RGB and pad it to the model stride."""
    w, h = image.size
    pixels = torch.from_numpy(np.array(image.convert("RGB"))).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1
    return F.pad(pixels, (0, -w % (2 * stride), 0, -h % (2 * stride)), mode="replicate")


class RelaySequence:
    """Temporal state of one clip, independent of the optional weight cache."""

    interval = 15

    def __init__(self):
        """Initialize keyframe, random generator and decoder state for one clip."""
        self.single = False
        self.last = False
        self.position = 0
        self.wan_history = [()] * 30
        self.rng = None
        self.endpoints = None
        self.history = None
        self.anchor = None

    def frame(self, wan, flash, pixels, endpoint, shape, factor, seed, step):
        """Update the interval endpoints when needed and restore the current frame."""
        if endpoint is not None:
            generator = torch.Generator().manual_seed(seed)
            if self.rng is not None:
                generator.set_state(self.rng)
            self.wan_history = self.wan_history.copy()
            if self.position == 0:
                self.grid = rotary_grid(*shape[-2:], (16, 24, 24), pixels.device)
                self.past_grid = rotary_grid(*shape[-2:], (16, 24, 24), pixels.device, -1)

            def condition(source, remember=True):
                """Generate a keyframe latent and convert it to Flash attention references."""
                noise = torch.randn(shape, generator=generator).to(pixels.device)
                latent = wan.predict(source, noise, factor, step, self.position, self.wan_history, remember)
                self.position += 1
                return flash.condition(latent, self.grid, step)

            left = self.endpoints[1] if self.endpoints else condition(pixels, not self.single)
            anchor = input_pixels(endpoint, pixels.device, 16 // factor)
            right = left if self.single else condition(anchor, not self.last)
            self.endpoints = (left, right)
            self.rng = generator.get_state()
            self.history = None
            if self.anchor is not None:
                # The shared boundary was already written. Decode it again only
                # to initialize the next interval with its new right endpoint.
                _, self.history = flash.decode(
                    self.anchor, factor, step, self.grid, self.endpoints, None, self.past_grid
                )
            self.anchor = anchor

        residual, self.history = flash.decode(
            pixels, factor, step, self.grid, self.endpoints, self.history, self.past_grid
        )
        return residual


@torch.inference_mode()
def restore(image, model, vae, factor, seed, device, check, report, detail=1.0, *, cache=None, temporal=None):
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
    pixels = input_pixels(image, device, stride)
    if detail:
        shape = (1, 48, pixels.size(2) // stride, pixels.size(3) // stride)
        with ExitStack() as stack:
            if cache is not None:
                weights = cache.load("weights", WeightCache)
                area = pixels.shape[-2] * pixels.shape[-1] * factor**2
                weights.prepare(model, device, area * (4 if temporal else 1))
                wan = cache.load("wan", Wan, cache.checkpoint(model), device, weights)
                flash = cache.load("flash", Flash, cache.checkpoint(vae), device, weights)
                if temporal and not temporal[0].position:
                    flash.preload()
            else:
                wan = Wan(stack.enter_context(safe_open(str(model), framework="pt", device="cpu")), device)
                flash = Flash(stack.enter_context(safe_open(str(vae), framework="pt", device="cpu")), device)
            if temporal:
                sequence, endpoint = temporal
                residual = sequence.frame(wan, flash, pixels, endpoint, shape, factor, seed, step)
            else:
                noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(device)
                latent = wan.predict(pixels, noise, factor, step)
                residual = flash.predict_residual(pixels, latent, factor, step)
    result = F.interpolate(pixels, scale_factor=factor, mode="bicubic", align_corners=False)
    if detail:
        result.add_(residual, alpha=detail)
    step(40)
    rgb = result[0, :, :h * factor, :w * factor].permute(1, 2, 0)
    return Image.fromarray(((rgb + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy())
