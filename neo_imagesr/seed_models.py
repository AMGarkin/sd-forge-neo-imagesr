# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""SeedVR2 model discovery without loading the inference runtime."""

from pathlib import Path

from safetensors import SafetensorError, safe_open


def supports_video(root, name):
    """Check the decoder layout even for renamed or replaced VAE checkpoints."""
    if not name or Path(name).anchor or ".." in Path(name).parts:
        return False
    try:
        with safe_open(str(Path(root) / "VAE" / name), framework="pt", device="cpu") as state:
            keys = set(state.keys())
            return "decoder.conv_in.weight" in keys and "decoder.inp.weight" not in keys
    except (OSError, SafetensorError):
        return False


def discover(root):
    """Identify supported transformer depths and standalone SeedVR2 VAE layouts."""
    models, vaes = {}, {}
    for directory, vae in (("Stable-diffusion", False), ("VAE", True)):
        base = Path(root) / directory
        for path in sorted(base.rglob("*.safetensors")):
            name = path.relative_to(base).as_posix()
            if "seedvr" not in name.lower() and not (vae and "ema_vae" in name.lower()):
                continue
            try:
                with safe_open(str(path), framework="pt", device="cpu") as state:
                    keys = set(state.keys())
                    if vae:
                        if "encoder.conv_in.weight" in keys and (
                            "decoder.inp.weight" in keys or "decoder.conv_in.weight" in keys
                        ):
                            vaes[name] = path
                        continue
                    if not {"vid_in.proj.weight", "vid_out.proj.weight", "txt_in.weight"} <= keys:
                        continue
                    # The 3B transformer switches from separate projections to shared QKV after block 9.
                    blocks = {
                        int(k.split(".")[1])
                        for k in keys
                        if k.startswith("blocks.")
                        and k.endswith((".attn.proj_qkv.vid.weight", ".attn.proj_qkv.all.weight"))
                        and k.split(".")[1].isdecimal()
                    }
                    depth = len(blocks)
                    if blocks != set(range(depth)):
                        continue
                    dim = state.get_slice("vid_in.proj.weight").get_shape()
                    if depth in (6, 32, 36) and dim == [2560 if depth == 32 else 3072, 132]:
                        models[name] = (path, depth)
            except (OSError, SafetensorError):
                continue
    return models, vaes
