# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Memory estimates for aligned temporal windows. All budgets are in bytes."""

KANDINSKY = (17, 25, 33)
SEED = tuple(range(5, 34, 4))
MIB = 1 << 20
KANDINSKY_CODEC_BYTES = 5632 * MIB


def seed_reserve(size, length, side, depth):
    """Cover the larger of the sliced VAE and the full temporal transformer."""
    w, h = size
    pw, ph = ((n + 15) // 16 * 16 for n in size)
    tile_area = min(ph, side) * min(pw, side)
    vae = tile_area * 27000 + length * h * w * 12
    tokens = ((length - 1) // 4 + 1) * (pw // 16) * (ph // 16)
    dit = tokens * (105000 if depth == 32 else 125000)
    return 1536 * MIB + max(vae, dit + 1024 * MIB)


def choose_seed(size, mode, free):
    """Budget for the larger transformer variant, VAE weights and allocator overhead."""
    side = 320 if mode == "Fast" and max(size) > 384 else 384
    for length in reversed(SEED):
        if seed_reserve(size, length, side, 36) + 1024 * MIB <= free:
            return length
    return SEED[0]


def choose_kandinsky(size, scale, free, ram, weights):
    """The staged codec has a fixed peak. Latent tiles and CPU canvases grow with time."""
    w, h = size
    pixels = max(512, w * scale) * max(512, h * scale)
    for length in reversed(KANDINSKY):
        # Allow for CUDA workspaces alongside each staged model and the FP32
        # output canvas, PIL frames and overlap on the host.
        gpu = max(KANDINSKY_CODEC_BYTES, weights + (1024 + length * 96) * MIB)
        host = 2048 * MIB + pixels * length * 24
        if gpu <= free and host <= ram:
            return length
    return KANDINSKY[0]
