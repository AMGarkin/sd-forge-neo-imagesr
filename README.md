# Kandinsky ImageSR, SeedVR2 and RelayVSR for Forge Neo

Restore detail or enlarge still images in **txt2img**, **img2img** and **Extras**. Each upscaler has its own panel. You can install just one model family. No additional prompt or text encoder is needed.

## Install from Forge Neo

1. Open **Extensions → Install from URL**.
2. Paste the following address into **URL for extension's git repository** and click **Install**.

   ```text
   https://github.com/AMGarkin/sd-forge-neo-imagesr.git
   ```

3. Download one transformer and its matching VAE from the table below. Keep the original filenames.
4. Fully restart Forge Neo with extension installers enabled. The first launch requires internet access and Git. Forge runs the included installer to fetch the [SeedVR2 inference code and conditioning embedding](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/tree/f7362118d67db1045f4374428a0f5c814c7d0b7a) and install rotary-embedding-torch if missing. You do not need ComfyUI or a separate setup command.

Requires an NVIDIA GPU with CUDA and BF16 support. The tested setup used an RTX 4060 with 8 GB VRAM. Memory use also depends on output resolution and other applications.

## Which files should I download?

For fast 2× or 4× enlargement, try [RelayVSR](#relayvsr-for-still-images). Choose Kandinsky Flash for a compact general-purpose model with adjustable creativity, or SeedVR2 for restoration at custom sizes with a repeatable seed.

| Use case | Transformer → `models/Stable-diffusion/` | Matching VAE → `models/VAE/` |
| --- | --- | --- |
| General use, 8 GB tested | [Kandinsky Flash INT8 ConvRot · 2.08 GB](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot/resolve/main/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors) | [FLUX.1 ae.safetensors](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/ae.safetensors) |
| Compact SeedVR2, 8 GB tested | [SeedVR2 1.4B Sharp FP16 · 2.89 GB](https://huggingface.co/lvladikov/SeedVR2-1.4B/resolve/main/seedvr2_distill_6L_1.4B_sharp_fp16.safetensors) | [SeedVR2 ema_vae_fp16.safetensors](https://huggingface.co/lvladikov/SeedVR2-1.4B/resolve/main/ema_vae_fp16.safetensors) |

FLUX.1 access may require signing in to Hugging Face and accepting the model terms. File sizes above are download sizes, not VRAM requirements.

### RelayVSR for still images

Choose one or both [Comfy-Org RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR) pairs. Each transformer needs its own Flash decoder. Keep the filenames below, including the RelayVSR prefix.

| Native scale | Transformer → `models/Stable-diffusion/` | Flash decoder → `models/VAE/` |
| --- | --- | --- |
| 2× | [relayvsr_x2_lightx2v_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors) | [relayvsr_flash_vae_x2_fp32.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/vae/relayvsr_flash_vae_x2_fp32.safetensors) |
| 4× | [relayvsr_x4_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/diffusion_models/relayvsr_x4_int8_convrot.safetensors) | [relayvsr_flash_vae_x4_fp32.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/vae/relayvsr_flash_vae_x4_fp32.safetensors) |

Each pair is about 5.29 GB on disk. Select the model in the RelayVSR panel to set the scale. The extension searches subfolders and matches the Flash decoder automatically by its embedded scale. A missing decoder is flagged in the model list. Use refresh after adding it. The original Wan VAE and the separate kopper checkpoints are unsupported.

**Detail Strength** controls how much detail the Flash decoder adds to a bicubic enlargement. Start at **1.00** for the full model output. If skin or fine textures look too sharp, try **0.70** with the same seed. At **0.00**, the extension skips inference and uses bicubic enlargement alone. Color correction runs afterward. Set it to **None** for a plain bicubic comparison.

Within a generation batch or an Extras batch, RelayVSR keeps as many Wan weights in VRAM as the available memory and output size allow. The first image fills the cache. Later images reuse those weights. The cache is released after the last image or after 30 seconds of inactivity. If GPU memory runs out with cached weights, RelayVSR retries the image once without caching.

RelayVSR runs a single frame through Wan and Flash. It streams weights to the GPU and processes the full image without tiling. Both scales were tested on an RTX 4060 8 GB with a 513 × 385 input and Forge's `comfy-kitchen` 0.2.45. A version with `window_attention` is required. No ComfyUI installation is needed.

### Other compatible transformers

Use the same VAE as the corresponding family above. All five options below were tested on the same 8 GB GPU. Larger weights require more data transfer, especially with SeedVR2 7B.

| Model | Download | When to choose it |
| --- | --- | --- |
| Kandinsky Original | [INT8 ConvRot · 4.00 GB](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot/resolve/main/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors) | Full Original architecture without Flash neighborhood attention |
| Kandinsky Flash | [BF16 · 4.07 GB](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/resolve/main/transformer/diffusion_pytorch_model.safetensors) | Rename the downloaded transformer to `Kandinsky-ImageSR-2.0-Flash.safetensors` for automatic detection outside `kandinskysr` |
| Kandinsky Prune | [2.7B · 4.26 GB](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B/resolve/main/kandinsky_imagesr_2.0_2.7B.safetensors) | Pruned Original architecture |
| SeedVR2 3B | [FP8 · 3.39 GB](https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b_fp8_e4m3fn.safetensors) | Standard 3B model with a smaller download than 7B |
| SeedVR2 7B Sharp | [FP8 · 8.24 GB](https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_7b_sharp_fp8_e4m3fn.safetensors) | Larger sharp variant when processing time is less important |

SeedVR2 also accepts the [distilled VAE](https://huggingface.co/lvladikov/SeedVR2-1.4B/resolve/main/ema_vae_distill_fp16.safetensors). The [Kandinsky collection](https://huggingface.co/collections/kandinskylab/kandinsky-image-sr) includes additional BF16 and W4A8 ConvRot variants. Official W4A8 files and Original BF16 have not been verified here.

## Where Forge looks for models

All paths are relative to the Forge Neo installation. Use single-file **.safetensors** checkpoints. GGUF, .pth and multi-part checkpoints are unsupported.

- **Kandinsky** scans `models/Stable-diffusion/` recursively. Filenames must contain `ImageSR` (case and punctuation are ignored), or a parent folder must be named `kandinskysr`. The loader also checks tensor names.
- **SeedVR2** scans the same directory recursively. Include `SeedVR` in the filename or a subfolder name. Detection checks the input projection and 6, 32 or 36 transformer blocks.
- **FLUX.1 VAE** can be anywhere under `models/VAE/`, including subfolders. Select the standalone 16-channel FLUX.1 autoencoder. The panel prefers the filename `ae.safetensors`.
- **SeedVR2 VAE** can also be in any subfolder under `models/VAE/`. Keep `ema_vae` in the filename or `SeedVR` in the path.

A panel appears only if a matching transformer is found at startup. Restart Forge after adding the first model or removing the last one. Use the refresh icon to rescan an existing panel.

## Using the panels

**For generated images**, leave your usual generation model selected in Forge. Enable one upscaler in txt2img or img2img. It processes the final composite, including the full canvas after inpainting.

**For existing images**, open Extras and choose Single Image, Batch Process or Batch from Directory. Enable the desired panel below DeGrid and Upscale. Disable the standard Upscale operation unless you want sequential enlargement. Two successive 2× passes produce 4× dimensions. Single Video is unsupported.

| Control | Effect |
| --- | --- |
| Scale · Kandinsky and SeedVR2 | 1× restores detail at the current size. 2× and 4× enlarge both dimensions. Older 19-timestep Kandinsky files lack 1×. |
| Custom · Kandinsky and SeedVR2 | Set one dimension and leave the other at zero to preserve the aspect ratio. Setting both can crop the image centrally. Each dimension is limited to 4× its input size. |
| Creativity · Kandinsky | 0–8. The default is 2 for a conservative result. Higher values allow more changes. |
| Seed · SeedVR2 and RelayVSR | −1 reuses the generation seed or chooses a random seed in Extras. Enter a fixed number to repeat a restoration. |
| Detail Strength · RelayVSR | 0.00–1.00 in steps of 0.01. The default of 1.00 preserves the original RelayVSR behavior. |
| Color correction | Wavelet at 50% is the default. Wavelet transfers broad color differences, LAB Histogram matches color distributions and AdaIN matches channel means and contrast. None or 0% skips the extra pass. |
| VAE and kernels | Expand the lower settings to change the VAE. Kandinsky Auto tries Triton and falls back to PyTorch if initialization fails. |
| Save Original Image | Keep the image entering this pass alongside the restored result. Disable to replace it. Forge controls disk saving. |

Kandinsky Flash already applies wavelet correction internally. A second correction is compatible but may affect skin tones and contrast. Choose None to keep only the built-in adjustment.

## Troubleshooting

- **Missing SeedVR2 runtime** — Check the Forge startup log, Git connectivity and extension installer settings. Restart Forge to retry the automatic download.
- **Out of memory** — Reduce the output dimensions or use 2× instead of 4×. SeedVR2 streams blocks to the GPU but processes the complete latent. Kandinsky blends overlapping tiles and can use substantial system RAM. Large Flash outputs may show differences near tile boundaries.
- **NATTEN unavailable** — Kandinsky Flash automatically uses PyTorch SDPA. It may be slower. NATTEN is optional and separate from Triton. On Windows the upstream project does not regularly test or support builds. For typical Windows installations, leave it off.

### Optional NATTEN installation

On a supported Linux setup, activate the Python environment used by Forge and check its PyTorch and CUDA versions:

```sh
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Find the exact matching wheel on the [official NATTEN installation page](https://natten.org/install/). For example, **only for PyTorch 2.13.0 with CUDA 13.2**:

```sh
python -m pip install --only-binary=:all: --no-deps natten==0.21.7+torch2130cu132 -f https://whl.natten.org
```

If no matching wheel exists, keep using SDPA. Avoid changing Forge's PyTorch version just for this optimization. Restart Forge after installation.

## Credits

The still-image backend follows the [RelayVSR architecture](https://github.com/kopperx/RelayVSR) and the [ComfyUI inference conventions](https://github.com/Comfy-Org/ComfyUI/blob/cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733/comfy/ldm/wan/model_vsr.py) for the Comfy-Org weights.

Includes code adapted from [Kandinsky Lab](https://github.com/kandinskylab/kandinsky-image-sr/tree/f8119222e190be41486adda7c5153751c198ff39) under the [MIT license](LICENSE-Kandinsky). The separately downloaded [SeedVR2 runtime](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) carries its own Apache-2.0 license. Model weights are distributed separately under their respective terms.
