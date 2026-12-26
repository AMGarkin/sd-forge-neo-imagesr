"""One-step SeedVR2 inference for a single RGB image."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

DTYPE = torch.bfloat16
SCALE = 0.9152


def transformer(path, depth, device, check, progress):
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

    def stage(block, args):
        """Move the active block into GPU memory before its forward pass."""
        check()
        progress(block.index + 1, depth + 2)
        block.to(device=device, dtype=DTYPE)

    def release(block, args, output):
        """Discard the completed block without copying its weights back to host memory."""
        block.to_empty(device="meta")

    for i, block in enumerate(model.blocks):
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


@torch.inference_mode()
def restore(image, path, depth, vae_path, size, seed, device, check=lambda: None, progress=lambda i, n: None):
    """Encode an image, predict a single flow step and decode the restored latent."""
    from PIL import ImageOps

    from .reference import vae_pass

    check()
    progress(0, depth + 2)
    vae, tiny = autoencoder(vae_path, device)
    pixels = ImageOps.fit(image.convert("RGB"), size, method=Image.Resampling.BICUBIC)
    x = torch.from_numpy(np.array(pixels)).permute(2, 0, 1)[None].to(device=device, dtype=DTYPE) / 127.5 - 1
    w, h = size
    x = F.pad(x, (0, (-w) % 16, 0, (-h) % 16), mode="replicate")

    def encode(tile):
        """Encode a tile using the posterior mean."""
        check()
        return vae.encode(tile).latent.float() * SCALE

    z = vae_pass(encode, x, 512, 0.25, True).to(DTYPE)
    del vae.encoder
    model = transformer(path, depth, device, check, progress)
    txt = (
        torch.load(Path(__file__).parent / "seed_runtime/pos_emb.pt", map_location="cpu", weights_only=True)
        .reshape(-1, 5120)
        .to(device=device, dtype=DTYPE)
    )
    z = z.permute(0, 2, 3, 1).contiguous()
    noise = torch.randn(z.shape, device=device, dtype=DTYPE, generator=torch.Generator(device=device).manual_seed(seed))
    vid = torch.cat((noise, z, torch.ones_like(z[..., :1])), dim=-1)
    pred = model(
        vid=vid.reshape(-1, 33),
        txt=txt,
        vid_shape=torch.tensor([z.shape[:3]], device=device),
        txt_shape=torch.tensor([[len(txt)]], device=device),
        timestep=torch.tensor([1000.0], device=device),
    ).vid_sample
    del model
    progress(depth + 1, depth + 2)
    corrected = ((noise.float() - pred.reshape_as(z).float()) / SCALE).permute(0, 3, 1, 2).contiguous()

    def decode(tile):
        """Decode one latent tile using the selected decoder."""
        check()
        tile = tile.to(DTYPE)
        return (tiny_decode(tile, tiny) if tiny else vae.decode(tile).sample).float()

    out = vae_pass(decode, corrected, 512, 0.25, False)[..., :h, :w]
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite SeedVR2 output")
    progress(depth + 2, depth + 2)
    return Image.fromarray(((out[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy())
