# Third-party code and model sources

The extension's original code is licensed under [AGPL-3.0-only](LICENSE). Third-party components retain their own licenses. Model weights are downloaded separately. Check the linked model cards for terms that apply to the files you use.

## Code included in this repository

The ImageSR implementation includes adaptations of Kandinsky Lab's [Kandinsky ImageSR](https://github.com/kandinskylab/kandinsky-image-sr/tree/f8119222e190be41486adda7c5153751c198ff39), including inference and quantization in [reference.py](neo_imagesr/reference.py) and calibration data in [strength.py](neo_imagesr/strength.py). Copyright © 2026 kandinskylab and gen-ai-team. See the [MIT license](licenses/KandinskyImageSR/LICENSE-MIT).

## Code fetched by the installer

- **Kandinsky VSR** — [ComfyUI-KandinskySR by PedroMarinhoDev](https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR/tree/a5ab693585df5d53686057f3edf5aae8bcbe66a1) includes work from [Kandinsky Video Super-Resolution](https://github.com/kandinskylab/kandinsky-video-sr). The installer copies the kernels and adapts selected video modules for Forge's model loading, attention, cancellation and tiling. The upstream [GPL-3.0 license](https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR/blob/a5ab693585df5d53686057f3edf5aae8bcbe66a1/LICENSE), [MIT license](licenses/KandinskyVSR/LICENSE-MIT) and [NOTICE](licenses/KandinskyVSR/NOTICE) are installed in `neo_imagesr/kvsr_runtime/`. The notice describes the entire upstream project. The extension does not install its image nodes, conversion tools or video I/O module.
- **SeedVR2** — [ComfyUI-SeedVR2_VideoUpscaler by NumZ and Adrien Toupet (AInVFX)](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/tree/f7362118d67db1045f4374428a0f5c814c7d0b7a) builds on [SeedVR by the ByteDance Seed team](https://github.com/ByteDance-Seed/SeedVR). The installer places the source tree, conditioning embedding (`pos_emb.pt`) and [Apache-2.0 license](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/blob/f7362118d67db1045f4374428a0f5c814c7d0b7a/LICENSE) in `neo_imagesr/seed_runtime/`. It also installs [rotary-embedding-torch by Phil Wang](https://pypi.org/project/rotary-embedding-torch/0.9.2/) (MIT) if missing.

## Implementation references and host software

RelayVSR follows the [RelayVSR architecture](https://github.com/kopperx/RelayVSR) ([Apache-2.0](https://github.com/kopperx/RelayVSR/blob/main/LICENSE)) and the [ComfyUI inference conventions for Wan and Flash](https://github.com/Comfy-Org/ComfyUI/blob/cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733/comfy/ldm/wan/model_vsr.py). The extension uses [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and its Python environment, including [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) for GPU operations and [PyAV](https://pyav.org/) for video and audio handling.

## Model weights

- **Kandinsky ImageSR** — [Kandinsky Lab](https://huggingface.co/collections/kandinskylab/kandinsky-image-sr), [2.7B prune by lvladikov](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B) and the [FLUX.1 VAE from Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.1-schnell).
- **Kandinsky VSR** — [Kandinsky Lab two-step VSR](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) and [PedroMarinhoDev's converted transformer, KVAE and latent upscalers](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI).
- **SeedVR2** — [1.4B and VAEs by lvladikov](https://huggingface.co/lvladikov/SeedVR2-1.4B) and [3B and 7B checkpoints from numz](https://huggingface.co/numz/SeedVR2_comfyUI).
- **RelayVSR** — [Comfy-Org transformer and Flash decoder pairs](https://huggingface.co/Comfy-Org/RelayVSR).
