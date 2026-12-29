# Image and video upscaling for Forge Neo

Restore detail at the original size or enlarge images and videos. Process existing files in **Extras**, including image batches, or upscale the final image from **txt2img** or **img2img**. You only need the files for one model family. No extra prompt or text encoder is required.

## Choose a model

| What do you want to do? | Model and downloads | Output size |
| --- | --- | --- |
| Restore a photo or illustration and control how much the model changes it | [Kandinsky ImageSR](#kandinsky-imagesr) | 1×, 2×, 4× or custom |
| Enlarge a video using neighboring frames to keep details consistent | [Kandinsky 6.0 VSR 2.0](#kandinsky-60-vsr-20) | 2×, 2.25× or 4× |
| Restore images and videos at a specific size | [SeedVR2](#seedvr2) | 1×, 2×, 4× or custom |
| Enlarge images and videos quickly and adjust sharpening | [RelayVSR](#relayvsr) | 2× or 4×, depending on the model |

For a first image, try **Kandinsky ImageSR Flash INT8** at **2×**. For a first video, try **Kandinsky VSR** at **2×** on a short clip. Upscaling can invent details, especially in faces, textures and small text. Check a sample before processing a long video or a large batch.

## Installation

You need Forge Neo, an NVIDIA GPU with CUDA and BF16 support, Git and internet access for the first launch. The extension has been tested on an RTX 4060 with 8 GB of VRAM. Memory use depends on the model, output size and number of frames processed together.

1. In Forge Neo, open **Extensions → Install from URL**.
2. Paste the following address into **URL for extension's git repository** and click **Install**.

   ```text
   https://github.com/AMGarkin/sd-forge-neo-imagesr.git
   ```

3. [Download the model files](#model-downloads) for your chosen family. Put each file in the indicated folder under Forge Neo. The extension installer does not download the model weights.
4. Fully restart Forge Neo with extension installers enabled. The installer fetches the SeedVR2 and Kandinsky VSR inference code and installs missing dependencies. You do not need ComfyUI.

## Upscale an image or batch

- **Existing images** — In **Extras**, choose **Single Image**, **Batch Process** or **Batch from Directory** and select your input. Turn off Forge's standard **Upscale** unless you want two passes. Two 2× passes produce a 4× result.
- **Generated images** — In **txt2img** or **img2img**, keep your usual generation checkpoint selected. The extension processes the final image, including the full canvas after inpainting.

Enable one upscaler panel, choose the model and scale, then click **Generate**. To check the selected image encoder and decoder, expand **VAE and kernels** for ImageSR or **VAE** for SeedVR2. RelayVSR selects its decoder automatically.

**Save Original Image** keeps the input to the upscaler alongside the result. Forge controls saving to disk.

## Upscale a video

1. Open **Extras → Single Video** and enter the local path to your video in **Input Clip**.
2. Enable one upscaler and turn off the standard **Upscale** operation. Choose a scale that gives even width and height for H.264.
3. For Kandinsky VSR or SeedVR2, start with **Fast** and the default **Frames per window**. A window is a group of frames processed together. Larger windows can speed up processing but use more memory.
4. Click **Generate**. The gallery shows the last frame. The log shows the saved file path. Forge uses its general output folder if configured, otherwise its video folder.

**For consistent motion**, use Kandinsky VSR or leave **Native SeedVR2 video** or **Native RelayVSR video** enabled. Turning off native video processes each frame independently, which can cause flicker. Kandinsky ImageSR always processes frames independently.

The extension preserves frame timestamps and copies audio tracks without re-encoding. Forge's MP4 or MKV, CRF, preset and H.264 profile settings apply. **Interrupt** or **Skip** cancels the entire clip and discards the partial output. The source file stays untouched.

## Model downloads

Paths are relative to the Forge Neo installation. Create missing folders as needed. Subfolders are supported. Keep the downloaded filenames unless instructed otherwise. Use single-file `.safetensors` checkpoints. GGUF, `.pth` and multi-part checkpoints are unsupported. Sizes below describe downloads, not VRAM requirements.

### Kandinsky ImageSR

Download [FLUX.1 ae.safetensors](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/ae.safetensors) to `models/VAE/` and **one** transformer below to `models/Stable-diffusion/`. Hugging Face may require sign-in and acceptance of the FLUX.1 terms.

| Transformer | Notes |
| --- | --- |
| [Flash INT8 ConvRot · 2.08 GB](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot/resolve/main/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors) | Compact starting point for images |
| [Original INT8 ConvRot · 4.00 GB](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot/resolve/main/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors) | Uses the full architecture without Flash neighborhood attention |
| [Flash BF16 · 4.07 GB](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/resolve/main/transformer/diffusion_pytorch_model.safetensors) | Rename to `Kandinsky-ImageSR-2.0-Flash.safetensors` for detection |
| [Prune 2.7B · 4.26 GB](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B/resolve/main/kandinsky_imagesr_2.0_2.7B.safetensors) | Pruned version of Original |

**Creativity** ranges from 0 to 8. Start at 2 and raise it to allow more changes. Flash applies its own wavelet color correction. Choose **None** in the panel to keep only that adjustment.

### Kandinsky 6.0 VSR 2.0

This panel appears only in **Single Video**. For 2× or 2.25×, download the **first three files**. For 4×, use the first two files and the 4× latent upscaler. Install both latent upscalers to enable every scale.

| Download | Forge folder | Required for |
| --- | --- | --- |
| [VSR 2.0 INT8 ConvRot](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/diffusion_models/kandinsky-sr/kandinsky6_vsr_2.0_distilled2steps_int8_convrot.safetensors) | `models/Stable-diffusion/` | All scales |
| [KVAE 3D t4s16 BF16](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/vae/kandinsky-sr/kandinsky_kvae_3d_2.0_t4s16_bf16.safetensors) | `models/VAE/` | All scales |
| [Latent upscaler 2×](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/latent_upscale_models/kandinsky-sr/kandinsky6_sr_latent_upscaler_x2_bf16.safetensors) | `models/latent_upscale_models/` | 2× and 2.25× |
| [Latent upscaler 4×](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/latent_upscale_models/kandinsky-sr/kandinsky6_sr_latent_upscaler_x4_bf16.safetensors) | `models/latent_upscale_models/` | 4× |

**Frames per window** defaults to 33. Try 25 or 17 to reduce memory use. Adjacent windows share nine frames for blending. **Fast** uses larger decoder tiles and fused kernels when available. **Exact** uses smaller tiles and can produce slightly different detail. At 2.25×, the extension resizes the input before the 2× pass and rounds the output to even dimensions.

### SeedVR2

Download the [full ema_vae_fp16.safetensors](https://huggingface.co/lvladikov/SeedVR2-1.4B/resolve/main/ema_vae_fp16.safetensors) to `models/VAE/` for both images and native video. Choose **one** transformer for `models/Stable-diffusion/`.

| Transformer | Notes |
| --- | --- |
| [1.4B Sharp FP16 · 2.89 GB](https://huggingface.co/lvladikov/SeedVR2-1.4B/resolve/main/seedvr2_distill_6L_1.4B_sharp_fp16.safetensors) | Smallest download |
| [3B FP8 · 3.39 GB](https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b_fp8_e4m3fn.safetensors) | Mid-sized model |
| [7B Sharp FP8 · 8.24 GB](https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_7b_sharp_fp8_e4m3fn.safetensors) | Larger model with higher transfer costs |

The [distilled VAE](https://huggingface.co/lvladikov/SeedVR2-1.4B/resolve/main/ema_vae_distill_fp16.safetensors) works for still images and independent frames only. To use it on a clip, disable **Native SeedVR2 video**.

For native video, **SeedVR2 frames per window** defaults to 9 and ranges from 5 to 33 in steps of 4. Larger windows can be faster because they reduce repeated work, but require more VRAM. **Fast** uses less overlap between VAE tiles. Try **Exact** if you see tile boundaries.

### RelayVSR

Download both files in the row for your desired scale from [Comfy-Org](https://huggingface.co/Comfy-Org/RelayVSR). Each pair takes about 5.29 GB on disk. You can install both pairs.

| Native scale | Transformer → `models/Stable-diffusion/` | Flash decoder → `models/VAE/` |
| --- | --- | --- |
| 2× | [relayvsr_x2_lightx2v_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors) | [relayvsr_flash_vae_x2_fp32.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/vae/relayvsr_flash_vae_x2_fp32.safetensors) |
| 4× | [relayvsr_x4_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/diffusion_models/relayvsr_x4_int8_convrot.safetensors) | [relayvsr_flash_vae_x4_fp32.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/vae/relayvsr_flash_vae_x4_fp32.safetensors) |

Choose the model and scale in the panel. The extension matches the Flash decoder by scale. The standard Wan VAE and separate kopper checkpoints are unsupported.

**Detail Strength** blends the model result with a bicubic enlargement. Start at **1.00** for the full result. Try **0.70** if skin or textures look too sharp. **0.00** skips model inference. Set color correction to **None** as well for a plain bicubic comparison.

## Adjust the result

- **Scale** — For ImageSR and SeedVR2, choose **1×** to restore detail without resizing. ImageSR checkpoints with 19 timesteps support enlargement only.
- **Custom** — Set one dimension and leave the other at zero to preserve the aspect ratio. Setting both can crop the image centrally. Each dimension is limited to 4× its input size.
- **Seed** — Where available, enter a fixed number to repeat a test. With **−1**, the extension uses the generation seed in txt2img and img2img or picks a random seed in Extras, once per video.
- **Color correction** — Start with **Wavelet** at **50%** to bring broad color tones closer to the input. **LAB Histogram** matches color distributions. **AdaIN** matches channel averages and contrast. **None** or **0%** skips this pass.

## Troubleshooting

- **Missing panel or model** — Restart Forge after adding the first transformer for a family. Use the refresh button where available for additional files. Keep `ImageSR` in ImageSR filenames or use a `kandinskysr` folder. Keep `SeedVR` in SeedVR2 paths or filenames and `ema_vae` in VAE filenames. For Kandinsky VSR, check the latent upscaler for the desired scale and restart Forge.
- **Missing SeedVR2 or Kandinsky VSR runtime** — Check the Forge startup log, Git connectivity and extension installer settings. Restart Forge to retry.
- **Out of memory** — Use one panel at a time. Reduce the output size or the video window length. RelayVSR processes the full image without tiling. For RelayVSR or SeedVR2 video, independent frames are another option.
- **MP4 cannot store the audio track** — Choose MKV in Forge's video settings.
- **RelayVSR reports missing window attention** — Check that Forge's `comfy-kitchen` provides `window_attention`. Version 0.2.45 was tested.
- **NATTEN unavailable** — ImageSR Flash uses PyTorch attention automatically. For optional acceleration, see the [NATTEN installation guide](https://natten.org/install/) and match Forge's PyTorch and CUDA versions.

## License and credits

Copyright © 2026 AMGarkin.

This extension is free software licensed under the [GNU Affero General Public License, version 3 only](LICENSE) (`AGPL-3.0-only`). You may use, modify and redistribute it under the terms of that license. It comes without warranty.

[Source code](https://github.com/AMGarkin/sd-forge-neo-imagesr) · [Third-party credits, licenses and model terms](THIRD_PARTY.md)
