# Image and video upscaling for Forge Neo

Restore detail at the original size or enlarge images and videos. Process existing files in **Extras**, including image batches, or upscale the final image or video from **txt2img** or **img2img**. You only need the files for one model family. No extra prompt or text encoder is required.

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

**Save Original Image** keeps the input to the upscaler alongside the result. This setting applies only to still images. The original video is always kept.

## Upscale a video

### Immediately after generation

In **txt2img** or **img2img**, set up Wan 2.2, MiniMax H3 or LTX Video as usual. H3 and LTX each work when their respective Forge Neo extension is installed and enabled. Wan needs neither extension.

1. Enable one upscaler directly in the generation tab. **Kandinsky ImageSR**, **SeedVR2** and **RelayVSR** share their settings between images and videos. **Kandinsky 6.0 VSR 2.0** only runs for videos. If you use H3, turn off its own upscaler to avoid scaling twice.
2. Choose a scale. Open **Video Settings** in SeedVR2 or RelayVSR to adjust temporal processing. For Kandinsky VSR or native SeedVR2, start with **Fast** and leave **Frames per window** on **Auto**.
3. Click **Generate**. The extension waits for the generator to save the clip, then reads that file and upscales it.

Forge displays the upscaled copy and keeps the original in the same folder. The panel processes the final MP4 or MKV returned by the generator. For a multi-clip Wan batch, this is the last clip. Still images are skipped.

### Existing video

1. Open **Extras → Single Video** and enter the local path to your video in **Input Clip**.
2. Enable one upscaler and turn off the standard **Upscale** operation. Choose a scale that gives even width and height for H.264.
3. For Kandinsky VSR or SeedVR2, start with **Fast** and leave **Frames per window** on **Auto**.
4. Click **Generate**. The gallery shows the last frame. The log shows the saved file path. Forge uses its general output folder if configured, otherwise its video folder.

### Video settings and output

Both generation tabs and **Extras** append the active upscaler tags (`-imagesr`, `-seedvr2`, `-kvsr`, `-relayvsr`) in processing order and the next available sequence number, for example `clip-seedvr2-0000.mp4`.

The upscaling ETA excludes generation time. Forge and the console show progress in frames. Temporal models process several frames together, so progress within a window is estimated from inference steps. If the clip length is unknown, the console counts completed frames without an ETA.

In both generation tabs and **Extras**, a window is a group of frames processed together. Larger windows reduce repeated work but need more memory.

| Model | Frames per window | Shared frames between windows |
| --- | --- | --- |
| Kandinsky VSR | **Auto**, 17, 25 or 33 | 9 |
| Native SeedVR2 | **Auto** or 5 to 33 in steps of 4 | 1 for a 5-frame window, otherwise 3 |

**Auto** estimates the window size from free VRAM and output resolution after Forge unloads the generation models. Kandinsky VSR also checks available system RAM. If a CUDA allocation still fails after the model's memory-saving retry, Auto retries the same frames with a smaller window down to the minimum. Choose a fixed number to keep the window size the same across runs.

**For consistent motion**, use Kandinsky VSR or leave **Native SeedVR2 video** or **Native RelayVSR video** enabled. Turning off native video processes each frame independently, which can cause flicker. RelayVSR uses a fixed keyframe interval. Kandinsky ImageSR always processes frames independently.

The extension preserves frame timestamps and copies audio tracks without re-encoding. Forge's MP4 or MKV, CRF, preset and H.264 profile settings apply. **Interrupt** or **Skip** cancels the entire clip and discards the partial output. The source file stays untouched.

## Performance

ImageSR, Kandinsky VSR and RelayVSR queue weight transfers to the GPU without waiting after each tensor. Kandinsky VSR also reuses GPU memory between stages, except in its low-memory mode. These optimizations are automatic.

On an RTX 4060 with 8 GB of VRAM, the following INT8 tests produced identical RGB pixels before and after the transfer and memory changes. Times are medians after warm-up and exclude video file decoding and encoding. Each video test covers nine frames with the model cache active. ImageSR loads the weights for each image.

| Model | Input | Scale | Before | After |
| --- | --- | --- | ---: | ---: |
| Kandinsky ImageSR Flash | 320 × 256 | 2× | 1,448 ms | 1,345 ms |
| Kandinsky ImageSR Original | 320 × 256 | 2× | 3,304 ms | 3,077 ms |
| Kandinsky VSR | 224 × 128 | 2× | 6,003 ms | 5,509 ms |
| Kandinsky VSR | 128 × 96 | 4× | 6,049 ms | 5,567 ms |
| RelayVSR | 256 × 160 | 2× | 252 ms | 199 ms |
| RelayVSR | 192 × 128 | 4× | 310 ms | 299 ms |

Results vary with resolution, model, available memory and weight reuse. SeedVR2 uses separate [VAE optimizations](#seedvr2) that can introduce small rounding differences.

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

This video-only panel is available in **txt2img**, **img2img** and **Extras → Single Video**. For 2× or 2.25×, download the **first three files**. For 4×, use the first two files and the 4× latent upscaler. Install both latent upscalers to enable every scale.

| Download | Forge folder | Required for |
| --- | --- | --- |
| [VSR 2.0 INT8 ConvRot](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/diffusion_models/kandinsky-sr/kandinsky6_vsr_2.0_distilled2steps_int8_convrot.safetensors) | `models/Stable-diffusion/` | All scales |
| [KVAE 3D t4s16 BF16](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/vae/kandinsky-sr/kandinsky_kvae_3d_2.0_t4s16_bf16.safetensors) | `models/VAE/` | All scales |
| [Latent upscaler 2×](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/latent_upscale_models/kandinsky-sr/kandinsky6_sr_latent_upscaler_x2_bf16.safetensors) | `models/latent_upscale_models/` | 2× and 2.25× |
| [Latent upscaler 4×](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/resolve/main/latent_upscale_models/kandinsky-sr/kandinsky6_sr_latent_upscaler_x4_bf16.safetensors) | `models/latent_upscale_models/` | 4× |

**Fast** uses larger decoder tiles and fused kernels when available. **Exact** uses smaller tiles and can produce slightly different detail. At 2.25×, the extension resizes the input before the 2× pass and rounds the output to even dimensions.

### SeedVR2

Download the [full ema_vae_fp16.safetensors](https://huggingface.co/lvladikov/SeedVR2-1.4B/resolve/main/ema_vae_fp16.safetensors) to `models/VAE/` for both images and native video. Choose **one** transformer for `models/Stable-diffusion/`.

| Transformer | Notes |
| --- | --- |
| [1.4B Sharp FP16 · 2.89 GB](https://huggingface.co/lvladikov/SeedVR2-1.4B/resolve/main/seedvr2_distill_6L_1.4B_sharp_fp16.safetensors) | Smallest download |
| [3B FP8 · 3.39 GB](https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b_fp8_e4m3fn.safetensors) | Mid-sized model |
| [7B Sharp FP8 · 8.24 GB](https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_7b_sharp_fp8_e4m3fn.safetensors) | Larger model with higher transfer costs |

For still images and independent video frames, the extension automatically [combines the temporal weights](https://huggingface.co/lvladikov/SeedVR2-1.4B#if-you-only-ever-upscale-still-images-a-free-%E2%89%884%C3%97-speedup-in-the-vae) of eligible SeedVR2 VAE layers into 2D filters. The filters are reused while the VAE is loaded. Rounding can cause small pixel differences. Native video keeps the original 3D layers.

The [distilled VAE](https://huggingface.co/lvladikov/SeedVR2-1.4B/resolve/main/ema_vae_distill_fp16.safetensors) works for still images and independent frames only. Selecting it automatically turns off **Native SeedVR2 video** and disables the window and mode controls. Selecting the full VAE turns native video back on automatically. You can still uncheck it to process frames independently.

For native video, **Fast** uses less overlap between VAE tiles and lets cuDNN handle spatial padding in compatible 3D convolutions. Each optimized convolution retains its two previous inputs and retries with the original implementation if GPU memory runs out. Choose **Exact** for the original VAE computation and tile overlap.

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
