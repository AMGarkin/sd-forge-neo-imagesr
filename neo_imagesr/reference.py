# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-FileCopyrightText: 2026 kandinskylab
# SPDX-FileCopyrightText: 2026 gen-ai-team
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

# Adapted from Kandinsky Lab fast.py and quantization.py. See licenses/KandinskyImageSR/LICENSE-MIT.
"""Single-image inference. Flash uses sliding two-dimensional neighborhoods."""

import math
import warnings

import torch
import torch.nn.functional as F


def neighborhood_sdpa(q, k, v, window):
    """Exact non-causal NA with shifted edge neighborhoods and bounded score matrices."""
    _, h, w, heads, d = q.shape
    out = torch.empty_like(q)

    def span(i, n):
        """Calculate query bounds, key bounds and the mask for a neighborhood strip."""
        end = min(i + 16, n)
        a = (torch.arange(i, end, device=q.device) - window // 2).clamp(0, n - window)
        left = max(0, min(i - window // 2, n - window))
        right = max(window, min(end + window // 2, n))
        delta = torch.arange(left, right, device=q.device)[None, :] - a[:, None]
        return slice(i, end), slice(left, right), (delta >= 0) & (delta < window)

    def flat(t):
        """Flatten spatial dimensions and place heads before tokens."""
        return t.flatten(1, 2).transpose(1, 2)

    for i in range(0, h, 16):
        rows, kr, mr = span(i, h)
        for j in range(0, w, 16):
            cols, kc, mc = span(j, w)
            mask = (mr[:, None, :, None] & mc[None, :, None, :]).reshape(mr.size(0) * mc.size(0), -1)
            y = F.scaled_dot_product_attention(
                flat(q[:, rows, cols]), flat(k[:, kr, kc]), flat(v[:, kr, kc]), attn_mask=mask
            )
            out[:, rows, cols] = y.transpose(1, 2).reshape(q.size(0), mr.size(0), mc.size(0), heads, d)
    return out


def neighborhood(q, k, v):
    """Use NATTEN when supported and otherwise compute local attention with SDPA."""
    window = min(31, q.shape[1], q.shape[2])
    window -= 1 - window % 2
    if q.is_cuda and q.dtype == torch.bfloat16 and window == 31:
        try:
            from natten.functional import na2d

            options = {}
            if torch.cuda.get_device_capability(q.device) == (8, 9):
                options = {"backend": "cutlass-fna", "q_tile_shape": (16, 2), "kv_tile_shape": (16, 8)}
            return na2d(q, k, v.contiguous(), kernel_size=(window, window), dilation=1, **options)
        except torch.cuda.OutOfMemoryError:
            raise
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, NotImplementedError) as exc:
            warnings.warn(f"NATTEN unavailable ({exc}). Using slower neighborhood SDPA.", stacklevel=2)
    return neighborhood_sdpa(q, k, v, window)


def _rope(h, w, device):
    """Build the two-dimensional rotary matrices for the patch grid."""
    freq = torch.exp((-math.log(10000) / 24) * torch.arange(24, device=device, dtype=torch.float32))
    angles = torch.zeros((h, w, 64), device=device, dtype=torch.float32)
    angles[:, :, 16:40] = torch.arange(h, device=device)[:, None, None] * freq
    angles[:, :, 40:] = torch.arange(w, device=device)[None, :, None] * freq
    c, s = angles.cos(), angles.sin()
    return torch.stack((c, -s, s, c), -1).view(1, h * w, 1, 64, 2, 2)


def _rotate(t, norm, rope):
    """Normalize each head and rotate paired features."""
    t = F.rms_norm(t.float(), (128,), norm.weight.float(), eps=norm.eps).to(t.dtype)
    return (rope * t.float().unflatten(-1, (64, 2)).unsqueeze(-2)).sum(-1).flatten(-2).to(t.dtype)


def _norm(x, shift, scale, dtype):
    """Apply adaptive layer normalization in single precision."""
    return (F.layer_norm(x, (2560,)) * (1 + scale.float()) + shift.float()).to(dtype)


def _add(x, y, g, b=None):
    """Accumulate a gated residual and optional bias in place."""
    x.addcmul_(y.float(), g.float())
    if b is not None:
        x.add_(b)


def wavelet(sr, ref):
    # Five levels of the undecimated binomial filter telescope to a low-pass difference.
    """Match the low-frequency colors of the reference image."""
    kernel = sr.new_tensor([0.25, 0.5, 0.25])
    kernel = torch.outer(kernel, kernel)[None, None].repeat(3, 1, 1, 1)
    delta = ref - sr
    for r in (1, 2, 4, 8, 16):
        delta = F.conv2d(F.pad(delta, (r,) * 4, mode="replicate"), kernel, dilation=r, groups=3)
    return (sr + delta).clamp_(0, 1)


CONVROT_GROUP_SIZES = (4, 16, 64, 256, 1024)
W4A8_FORMAT = "asym_w4a8_int8"


def _read_convrot_weight(state, layer, value, shape, quant, device, dtype=torch.bfloat16):
    """Validate packed weights and reconstruct the corresponding ConvRot layout parameters."""
    from comfy_kitchen.tensor import AsymW4A8Int8Layout, TensorWiseINT8Layout

    n, k = shape
    group = quant.get("convrot_groupsize", 256)
    if (
        value.dtype != torch.int8
        or quant.get("convrot") is not True
        or type(group) is not int
        or group not in CONVROT_GROUP_SIZES
        or k % group
    ):
        raise ValueError(f"Invalid ConvRot weight or rotation group for {layer}")

    if quant["format"] == W4A8_FORMAT:
        group_size = quant.get("group_size")
        relative = state.get_tensor(f"{layer}.weight_s_rel")
        channel = state.get_tensor(f"{layer}.weight_s_channel")
        codebook = state.get_tensor(f"{layer}.weight_codebook")
        if (
            value.shape != (n, k // 2)
            or type(group_size) is not int
            or group_size < 4
            or (16 % group_size and group_size % 16)
            or k % 16
            or k % group_size
            or relative.shape != (n, k // group_size)
            or relative.dtype not in (torch.float8_e4m3fn, torch.float32)
            or channel.shape != (n,)
            or channel.dtype != torch.float32
            or codebook.shape != (16,)
            or codebook.dtype != torch.float32
            or not torch.isfinite(relative.float()).all()
            or not ((channel > 0) & torch.isfinite(channel)).all()
            or not torch.isfinite(codebook).all()
        ):
            raise ValueError(f"Invalid W4A8 ConvRot weight or scales for {layer}")
        params = AsymW4A8Int8Layout.Params(
            scale=relative.to(device, non_blocking=True),
            orig_dtype=dtype,
            orig_shape=tuple(shape),
            s_channel=channel.to(device, non_blocking=True),
            codebook=codebook.to(device, non_blocking=True),
            group_size=group_size,
            convrot_groupsize=group,
        )
        return value.to(device, non_blocking=True), "AsymW4A8Int8Layout", params

    scale = state.get_tensor(f"{layer}.weight_scale")
    if (
        value.shape != shape
        or scale.dtype != torch.float32
        or scale.shape not in ((n,), (n, 1))
        or not ((scale > 0) & torch.isfinite(scale)).all()
    ):
        raise ValueError(f"Invalid INT8 ConvRot weight or scales for {layer}")
    params = TensorWiseINT8Layout.Params(
        scale=scale.reshape(-1, 1).to(device, non_blocking=True),
        orig_dtype=dtype,
        orig_shape=tuple(shape),
        convrot=True,
        convrot_groupsize=group,
    )
    return value.to(device, non_blocking=True), "TensorWiseINT8Layout", params


def vae_grid(n, side, overlap):
    """Compute aligned VAE tile positions and the shared tile extent."""
    if n <= side:
        return [0], n
    count = 1 + math.ceil((n - side) / (side * (1 - overlap)))
    length = min(side, math.ceil((n + (count - 1) * side * overlap) / count / 16) * 16)
    return [round(i * (n - length) / (count - 1) / 16) * 16 for i in range(count)], length


def vae_pass(fn, tensor, side, overlap, encode):
    """Blend overlapping VAE tiles in output coordinates."""
    from .tiling import boundary_aware_window

    src, dst = (1, 8) if encode else (8, 1)
    h, w = (n * src for n in tensor.shape[-2:])
    ys, th = vae_grid(h, side, overlap)
    xs, tw = vae_grid(w, side, overlap)
    if len(ys) == len(xs) == 1:
        return fn(tensor)
    acc = None
    weights = tensor.new_zeros((1, 1, h // dst, w // dst), dtype=torch.float32)
    for y in ys:
        for x in xs:
            t = fn(tensor[..., y // src : (y + th) // src, x // src : (x + tw) // src])
            if acc is None:
                # A causal VAE changes the temporal length as well as spatial size.
                acc = t.new_zeros((*t.shape[:-2], h // dst, w // dst), dtype=torch.float32)
            win = boundary_aware_window(
                th // dst, tw // dst, top=y == 0, bottom=y + th == h, left=x == 0, right=x + tw == w, device=t.device
            )
            rows, cols = slice(y // dst, (y + th) // dst), slice(x // dst, (x + tw) // dst)
            acc[..., rows, cols].addcmul_(t.float(), win)
            weights[..., rows, cols].add_(win)
    return acc.div_(weights.clamp_min_(1e-8))
