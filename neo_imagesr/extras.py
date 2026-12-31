# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared upscaler panels for Forge generation tabs and Extras."""

from contextlib import nullcontext

import gradio as gr
from gradio.context import get_blocks_context
from modules.scripts_postprocessing import ScriptPostprocessing
from modules.ui_components import InputAccordion

from .panels import (
    NeoImageSR,
    RelayVSR,
    SeedVR2,
    defaults,
    panel_controls,
    seed_choices,
)
from .video import install_video_handler
from .windows import KANDINSKY, SEED


def bind_video_visibility(component, *, video=True):
    """Show an Extras control on the video tab or exclusively on the still-image tabs."""
    tabs = {"extras_single_tab", "extras_batch_process_tab", "extras_batch_directory_tab", "extras_single_video"}
    for block in list(get_blocks_context().blocks.values()):
        if isinstance(block, gr.Tab) and block.elem_id in tabs:
            visible = (block.elem_id == "extras_single_video") == video
            block.select(lambda show=visible: gr.update(visible=show), inputs=[], outputs=[component], queue=False)


class ImageSRExtras(ScriptPostprocessing):
    """Share image controls and frame processing between Extras and generated clips."""

    generation = False
    name = "Kandinsky ImageSR"
    order = 1001
    panel = NeoImageSR
    kandinsky = True

    def ui(self):
        """Build the panel and switch between video controls and the original-image option."""
        if not self.generation:
            if not self.panel().show(False):
                return {}
            install_video_handler()
        with InputAccordion(False, label=self.name) as enabled:
            controls = self.build_controls()
        if not self.generation:
            if "native" in controls:
                bind_video_visibility(getattr(self, "video_options", controls["native"]))
            bind_video_visibility(controls["keep"], video=False)
        return {"enabled": enabled, **controls}

    def build_controls(self):
        """Preserve the positional control order expected by each Forge callback."""
        labels = (
            ("Kandinsky ImageSR 2.0", "FLUX.1 VAE", defaults)
            if self.kandinsky
            else ("SeedVR2 model", "SeedVR2 VAE", seed_choices)
        )
        model, vae, scale, detail, width, height, kernels, cc, keep, strength = panel_controls(
            *labels, kandinsky=self.kandinsky, extras=not self.generation
        )
        controls = {
            "model": model,
            "vae": vae,
            "scale": scale,
            "creativity" if self.kandinsky else "seed": detail,
            "width": width,
            "height": height,
        }
        # Preserve the existing positional arguments in both Forge APIs.
        if self.kandinsky and self.generation:
            controls["kernels"] = kernels
        controls.update(cc=cc, keep=keep, strength=strength)
        if self.kandinsky and not self.generation:
            controls["kernels"] = kernels
        return controls

    def process(self, pp, enabled=False, native=False, window=None, mode=None, **settings):
        """Run the selected image pass and let Forge handle the output files."""
        if enabled:
            self.panel().postprocess_image_after_composite(None, pp, enabled=True, **settings)


class KandinskyVSRExtras(ScriptPostprocessing):
    """Expose Kandinsky VSR settings for temporal processing in the video pipeline."""

    generation = False
    name = "Kandinsky 6.0 VSR 2.0"
    order = 1002

    def ui(self):
        """Build the video-only Kandinsky panel with scales supported by installed weights."""
        from modules import shared

        from .kvsr import discover
        from .panels import color_controls, seed_control

        models, vaes, upscalers = discover(shared.models_path)
        if not models:
            return {}
        if not self.generation:
            install_video_handler()
        scales = [s for s in ("2", "2.25", "4") if int(float(s)) in upscalers]
        # Match Forge's script group for tab extensions, but only when weights exist.
        container = gr.Group() if self.generation else gr.Column(visible=False)
        with container as group, InputAccordion(False, label=self.name) as enabled:
            if self.generation:
                gr.Markdown("Video only. The original clip is kept alongside the upscaled copy.")
            model = gr.Dropdown(choices=list(models), value=next(iter(models)), label="Kandinsky VSR model")
            vae = gr.Dropdown(choices=list(vaes), value=next(iter(vaes), None), label="Kandinsky KVAE 3D")
            if not vaes or not scales:
                gr.Markdown("Install KVAE 3D t4s16 and a Kandinsky latent upscaler, then restart Forge.")
            with gr.Row():
                with gr.Column(min_width=260):
                    scale = gr.Radio(scales, value=next(iter(scales), None), label="Scale")
                    gr.Markdown("2.25× uses the 2× latent upscaler.")
                with gr.Column(min_width=230):
                    window = gr.Dropdown(["Auto", *map(str, KANDINSKY)], value="Auto", label="Frames per window",
                                         info="Auto uses available VRAM and system memory.")
                    gr.Markdown("Windows overlap by 9 frames. Larger windows can be faster but use more memory.")
            with gr.Row():
                with gr.Column(min_width=260):
                    mode = gr.Radio(["Fast", "Exact"], value="Fast", label="Kandinsky VSR mode",
                                    info="Fast uses larger decoder tiles and fused kernels when available.")
                    seed = seed_control(not self.generation)
                with gr.Column(min_width=230):
                    cc, strength = color_controls()
        if not self.generation:
            bind_video_visibility(group)
        return {
            "enabled": enabled, "model": model, "vae": vae, "scale": scale,
            "window": window, "mode": mode, "seed": seed, "cc": cc, "strength": strength,
        }

    def process(self, pp, **settings):
        """Only video_jobs can supply temporal context. Ignore still-image callbacks."""


class SeedVR2Extras(ImageSRExtras):
    """Switch between independent frames and native video according to VAE support."""

    name = "SeedVR2"
    order = 1003
    panel = SeedVR2
    kandinsky = False

    @staticmethod
    def supports_video(vae):
        """Check the selected decoder in the active Forge model directory."""
        from modules import shared

        from .seed_models import supports_video

        return supports_video(shared.models_path, vae)

    def update_video_options(self, vae):
        """Enable native video by default whenever a full VAE is selected."""
        supported = self.supports_video(vae)
        return (gr.update(value=supported, interactive=supported),
                gr.update(interactive=supported), gr.update(interactive=supported))

    def build_controls(self):
        """Add native video mode, temporal window size and processing mode to the SeedVR2 controls."""
        controls = super().build_controls()
        supported = self.supports_video(controls["vae"].value)
        with gr.Accordion("Video Settings", open=False) if self.generation else nullcontext():
            self.add_video_options(controls, supported)
        return controls

    def add_video_options(self, controls, supported):
        """Keep temporal controls together in generation and show them only for clips in Extras."""
        with gr.Row(visible=self.generation) as self.video_options:
            with gr.Column(min_width=260):
                controls["native"] = gr.Checkbox(
                    supported, interactive=supported, label="Native SeedVR2 video",
                    info="Process neighboring frames together. Requires the full SeedVR2 VAE.",
                )
                mode = gr.Radio(
                    choices=["Fast", "Exact"], value="Fast", interactive=supported, label="SeedVR2 video mode",
                    info="Fast optimizes 3D convolutions and reduces VAE tile overlap. Exact keeps the original computation and tiling.",
                )
            with gr.Column(min_width=230):
                controls["window"] = gr.Dropdown(
                    ["Auto", *map(str, SEED)], value="Auto", label="SeedVR2 frames per window",
                    interactive=supported, info="Auto uses available VRAM and output resolution.",
                )
        controls["mode"] = mode
        controls["vae"].change(
            self.update_video_options, inputs=[controls["vae"]],
            outputs=[controls["native"], controls["window"], mode], queue=False,
        )
        controls["native"].change(
            lambda enabled: (gr.update(interactive=enabled), gr.update(interactive=enabled)),
            inputs=[controls["native"]], outputs=[controls["window"], controls["mode"]], queue=False,
        )


class RelayVSRExtras(ImageSRExtras):
    """Expose RelayVSR sharpening and temporal controls for both video workflows."""

    name = "RelayVSR"
    order = 1004
    panel = RelayVSR

    def build_controls(self):
        """Add the temporal switch to the shared RelayVSR controls."""
        controls = self.panel().controls(extras=not self.generation)
        with gr.Accordion("Video Settings", open=False) if self.generation else nullcontext():
            controls["native"] = gr.Checkbox(
                True, visible=self.generation, label="Native RelayVSR video",
                info="Use neighboring frames for temporal consistency. Disable for independent frames.",
            )
        return controls
