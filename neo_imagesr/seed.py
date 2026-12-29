# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""One-step SeedVR2 inference for images and temporal windows."""

from itertools import chain
from pathlib import Path
from weakref import ref

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

DTYPE = torch.bfloat16
SCALE = 0.9152


def transformer(path, depth, device, check, progress, reuse=False, reserve=3072 << 20, prefetch=False):
    """Build the matching NaDiT and stream its blocks from CPU weights."""
    if depth == 32:
        from .seed_runtime.src.models.dit_3b.nadit import NaDiT

        dim = 2560
        extra = {
            "mm_layers": 10,
            "mlp_type": "swiglu",
            "rope_type": "mmrope3d",
            "rope_dim": 128,
            "txt_in_norm": "fusedln",
            "vid_out_norm": "fusedrms",
        }
    else:
        from .seed_runtime.src.models.dit_7b.nadit import NaDiT

        dim = 3072
        extra = {"qk_rope": True}
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        model = NaDiT(
            vid_in_channels=33,
            vid_out_channels=16,
            vid_dim=dim,
            txt_in_dim=5120,
            txt_dim=dim,
            emb_dim=6 * dim,
            heads=dim // 128,
            head_dim=128,
            expand_ratio=4,
            norm="fusedrms",
            norm_eps=1e-5,
            ada="single",
            qk_bias=False,
            qk_norm="fusedrms",
            patch_size=(1, 2, 2),
            num_layers=depth,
            block_type="mmdit_sr",
            window=[(4, 3, 3)] * depth,
            window_method=["720pwin_by_size_bysize", "720pswin_by_size_bysize"] * (depth // 2),
            **extra,
        )
    model.load_state_dict(load_file(str(path)), assign=True)
    for name, module in model.named_children():
        if name != "blocks":
            module.to(device=device, dtype=DTYPE)

    # The hooks must not hold a strong reference to their own model.
    blocks = ref(model.blocks)
    budget = 0
    if reuse:
        free, _ = torch.cuda.mem_get_info(device)
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        budget = max(0, free - reserve)
    transfer = torch.cuda.Stream(device=device) if prefetch and budget else None

    def stage(block, args):
        """Move the active block into GPU memory before its forward pass."""
        check()
        block.report(block.index + 1, depth + 2)
        if not block.resident:
            if transfer is None or block.index == 0:
                block.to(device=device, dtype=DTYPE)
            else:
                current = torch.cuda.current_stream(device)
                current.wait_stream(transfer)
                # The release hook restores CPU tensors before the GPU has
                # necessarily finished reading the transferred storage.
                for tensor in chain(block.parameters(), block.buffers()):
                    if tensor.is_cuda:
                        tensor.record_stream(current)
        if transfer is not None and block.index + 1 < depth:
            following = blocks()[block.index + 1]
            if not following.resident:
                with torch.cuda.stream(transfer):
                    following.to(device=device, dtype=DTYPE, non_blocking=True)

    def release(block, args, output):
        """Discard the completed block without copying its weights back to host memory."""
        if not reuse:
            block.to_empty(device="meta")
        elif not block.resident:
            # Restore the original memory-mapped tensors without a GPU-to-CPU copy.
            block.load_state_dict(block.host_weights, assign=True)

    for i, block in enumerate(model.blocks):
        block.resident = False
        if reuse:
            size = sum(t.numel() * DTYPE.itemsize for t in block.parameters())
            if size <= budget:
                block.to(device=device, dtype=DTYPE)
                block.resident = True
                budget -= size
            else:
                block.host_weights = block.state_dict()
        block.report = progress
        block.index = i
        block.register_forward_pre_hook(stage)
        block.register_forward_hook(release)
    return model.eval()


def autoencoder(path, device):
    """Load the causal video VAE encoder and either the standard or distilled decoder."""
    from accelerate import init_empty_weights

    from .seed_runtime.src.models.video_vae_v3.modules.attn_video_vae import (
        VideoAutoencoderKLWrapper,
    )

    with init_empty_weights(include_buffers=False):
        vae = VideoAutoencoderKLWrapper(
            block_out_channels=(128, 256, 512, 512),
            down_block_types=("DownEncoderBlock3D",) * 4,
            up_block_types=("UpDecoderBlock3D",) * 4,
            latent_channels=16,
            layers_per_block=2,
            slicing_sample_min_size=4,
            inflation_mode="pad",
            spatial_downsample_factor=8,
            temporal_downsample_factor=4,
            use_quant_conv=False,
            use_post_quant_conv=False,
            freeze_encoder=True,
        )
    weights = load_file(str(path))
    tiny = None
    if "decoder.inp.weight" in weights:
        tiny = {k[8:]: weights.pop(k).to(device=device, dtype=DTYPE) for k in list(weights) if k.startswith("decoder.")}
        vae.decoder = None
    fp32 = set(getattr(vae, "_keep_in_fp32_modules", None) or ())
    for name, tensor in weights.items():
        if tensor.is_floating_point():
            dtype = torch.float32 if fp32.intersection(name.split(".")) else DTYPE
            weights[name] = tensor.to(device=device, dtype=dtype)
    vae.load_state_dict(weights, assign=True)
    vae.set_memory_limit(0.5, 0.5)
    return vae.eval().to(device=device), tiny


def tiny_decode(z, weights):
    """Decode a single frame with the three residual stages of the distilled VAE."""

    def conv(x, key):
        """Apply a padded convolution from the distilled decoder checkpoint."""
        return F.conv2d(x, weights[key + ".weight"], weights[key + ".bias"], padding=1)

    x = conv(z, "inp").relu()
    for i in range(3):
        prefix = f"stages.{i}."
        x = x + conv(conv(x, prefix + "0").relu(), prefix + "1").relu()
        x = conv(F.interpolate(x, scale_factor=2, mode="nearest"), prefix + "2").relu()
    return conv(x, "out")


def conditioning(device):
    """Load the fixed SeedVR2 text embedding in the inference dtype."""
    return (
        torch.load(Path(__file__).parent / "seed_runtime/pos_emb.pt", map_location="cpu", weights_only=True)
        .reshape(-1, 5120)
        .to(device=device, dtype=DTYPE)
    )


@torch.inference_mode()
def restore(
    image, path, depth, vae_path, size, seed, device, check=lambda: None, progress=lambda i, n: None,
    *, cache=None, mode="Exact",
):
    """Process a PIL image or a temporal window, preserving the caller's return type."""
    from PIL import ImageOps

    from .reference import vae_grid, vae_pass

    check()
    progress(0, depth + 2)
    if cache is None:
        vae, tiny = autoencoder(vae_path, device)
    else:
        vae, tiny = cache.load("vae", autoencoder, vae_path, device)
    window = isinstance(image, list)
    frames = image if window else [image]
    temporal = len(frames) > 1
    fast = temporal and mode == "Fast"
    if temporal and tiny is not None:
        raise ValueError("Native SeedVR2 video requires ema_vae_fp16.safetensors. The distilled decoder is image-only.")
    if temporal:
        vae.set_causal_slicing(split_size=4, memory_device="same")
        if fast and not getattr(vae, "_neo_channels_last", False):
            torch.nn.utils.convert_conv3d_weight_memory_format(vae, torch.channels_last_3d)
            vae._neo_channels_last = True
    # Use TCHW while tiling and BCTHW at the causal VAE boundary.
    pixels = [np.asarray(ImageOps.fit(im.convert("RGB"), size, method=Image.Resampling.BICUBIC)) for im in frames]
    count = len(pixels)
    pad = (1 - count) % 4
    # Complete the causal VAE's 4n+1 input with reflected frames. Very
    # short tails repeat the last frame when reflection would run out.
    if pad >= count:
        pixels.extend(pixels[:0:-1])
        pixels.extend([pixels[count - 1]] * (count + pad - len(pixels)))
    elif pad:
        pixels.extend(pixels[-pad-1:-1][::-1])
    x = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).to(device=device, dtype=DTYPE) / 127.5 - 1
    del pixels
    w, h = size
    x = F.pad(x, (0, (-w) % 16, 0, (-h) % 16), mode="replicate")
    side = 384 if temporal else 512
    if fast and max(h, w) > side:
        side = 320
    overlap = 0.10 if fast else 0.25

    if temporal:
        tiles = len(vae_grid(x.shape[-2], side, overlap)[0]) * len(vae_grid(x.shape[-1], side, overlap)[0])
        total = 2 * tiles + depth
        tile_index = 0

        def block_progress(i, _):
            """Map transformer block progress into the current window's tile and block count."""
            progress(tiles + i, total)
    else:
        block_progress = progress

    def encode(tile):
        """Encode a spatial tile and return scaled latents in time-major order."""
        nonlocal tile_index
        check()
        if temporal:
            progress(tile_index, total)
            tile_index += 1
            tile = tile.transpose(0, 1).unsqueeze(0)
        z = vae.encode(tile).latent
        if temporal:
            z = z[0].transpose(0, 1)
        return z.float() * SCALE

    z = vae_pass(encode, x, side, overlap, True).to(DTYPE)
    del x
    if temporal:
        torch.cuda.empty_cache()
    if cache is None:
        del vae.encoder
        model = transformer(path, depth, device, check, block_progress)
        txt = conditioning(device)
    else:
        # Temporal VAE activations and the full latent sequence compete with
        # resident transformer blocks. Avoid Windows paging at HD resolutions.
        reserve = (6144 if temporal else 3072) << 20
        if fast:
            # The VAE slices four frames at a time. NaDiT attends to the entire
            # latent window, so its working set grows with all three dimensions.
            # Approximate peak bytes per tile pixel and per 2x2 latent patch,
            # with room for the FP32 canvas, streamed blocks and CUDA allocator.
            tile_area = min((h + 15) // 16 * 16, side) * min((w + 15) // 16 * 16, side)
            vae_bytes = tile_area * 27000 + (count + pad) * h * w * 12
            tokens = z.shape[0] * z.shape[2] * z.shape[3] // 4
            dit_bytes = tokens * (105000 if depth == 32 else 125000)
            reserve = (1536 << 20) + max(vae_bytes, dit_bytes + (1024 << 20))
        model = cache.load(
            "transformer", transformer, path, depth, device, check, block_progress, True, reserve, fast
        )
        txt = cache.load("conditioning", conditioning, device)
    z = z.permute(0, 2, 3, 1).contiguous()
    noise = torch.randn(z.shape, device=device, dtype=DTYPE, generator=torch.Generator(device=device).manual_seed(seed))
    vid = torch.cat((noise, z, torch.ones_like(z[..., :1])), dim=-1)
    # Cached blocks must report against the current window, including a shorter tail.
    for block in model.blocks:
        block.report = block_progress
    pred = model(
        vid=vid.reshape(-1, 33),
        txt=txt,
        vid_shape=torch.tensor([z.shape[:3]], device=device),
        txt_shape=torch.tensor([[len(txt)]], device=device),
        timestep=torch.tensor([1000.0], device=device),
    ).vid_sample
    del model
    if not temporal:
        progress(depth + 1, depth + 2)
    corrected = ((noise.float() - pred.reshape_as(z).float()) / SCALE).permute(0, 3, 1, 2).contiguous()

    del z, vid, pred, noise
    if temporal:
        torch.cuda.empty_cache()

    def decode(tile):
        """Decode one latent tile using the selected decoder."""
        nonlocal tile_index
        check()
        tile = tile.to(DTYPE)
        if temporal:
            progress(depth + tile_index, total)
            tile_index += 1
            return vae.decode(tile.transpose(0, 1).unsqueeze(0)).sample[0].transpose(0, 1).float()
        return (tiny_decode(tile, tiny) if tiny else vae.decode(tile).sample).float()

    out = vae_pass(decode, corrected, side, overlap, False)[..., :h, :w]
    if not all(torch.isfinite(frame).all() for frame in out):
        raise ValueError("Non-finite SeedVR2 output")
    steps = total if temporal else depth + 2
    progress(steps, steps)
    if len(out) != count + pad:
        raise RuntimeError("SeedVR2 decoded an unexpected number of frames.")
    images = [
        Image.fromarray(((frame.permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy())
        for frame in out[:count]
    ]
    return images if window else images[0]
