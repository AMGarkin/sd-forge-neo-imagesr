# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Forge Extras adapters for images, batches and video."""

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


def bind_video_visibility(component, *, video=True):
    """Show an Extras control on the video tab or exclusively on the still-image tabs."""
    tabs = {"extras_single_tab", "extras_batch_process_tab", "extras_batch_directory_tab", "extras_single_video"}
    for block in list(get_blocks_context().blocks.values()):
        if isinstance(block, gr.Tab) and block.elem_id in tabs:
            visible = (block.elem_id == "extras_single_video") == video
            block.select(lambda show=visible: gr.update(visible=show), inputs=[], outputs=[component], queue=False)


class ImageSRExtras(ScriptPostprocessing):
    name = "Kandinsky ImageSR"
    order = 1001
    panel = NeoImageSR
    kandinsky = True

    def ui(self):
        """Build the panel and switch between video controls and the original-image option."""
        if not self.panel().show(False):
            return {}
        install_video_handler()
        with InputAccordion(False, label=self.name) as enabled:
            controls = self.build_controls()
        if "native" in controls:
            bind_video_visibility(getattr(self, "video_options", controls["native"]))
        bind_video_visibility(controls["keep"], video=False)
        return {"enabled": enabled, **controls}

    def build_controls(self):
        """Build the Extras controls for Kandinsky ImageSR or SeedVR2."""
        labels = (
            ("Kandinsky ImageSR 2.0", "FLUX.1 VAE", defaults)
            if self.kandinsky
            else ("SeedVR2 model", "SeedVR2 VAE", seed_choices)
        )
        model, vae, scale, detail, width, height, kernels, cc, keep, strength = panel_controls(
            *labels, kandinsky=self.kandinsky, extras=True
        )
        controls = {
            "model": model,
            "vae": vae,
            "scale": scale,
            "creativity" if self.kandinsky else "seed": detail,
            "width": width,
            "height": height,
            "cc": cc,
            "keep": keep,
            "strength": strength,
        }
        if self.kandinsky:
            controls["kernels"] = kernels
        return controls

    def process(self, pp, enabled=False, native=False, window=None, mode=None, **settings):
        """Run the selected image pass and let Forge handle the output files."""
        if enabled:
            self.panel().postprocess_image_after_composite(None, pp, enabled=True, **settings)


class KandinskyVSRExtras(ScriptPostprocessing):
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
        install_video_handler()
        scales = [s for s in ("2", "2.25", "4") if int(float(s)) in upscalers]
        with gr.Column(visible=False) as group, InputAccordion(False, label=self.name) as enabled:
            model = gr.Dropdown(choices=list(models), value=next(iter(models)), label="Kandinsky VSR model")
            vae = gr.Dropdown(choices=list(vaes), value=next(iter(vaes), None), label="Kandinsky KVAE 3D")
            if not vaes or not scales:
                gr.Markdown("Install KVAE 3D t4s16 and a Kandinsky latent upscaler, then restart Forge.")
            with gr.Row():
                with gr.Column(min_width=260):
                    scale = gr.Radio(scales, value=next(iter(scales), None), label="Scale")
                    gr.Markdown("2.25× uses the 2× latent upscaler.")
                with gr.Column(min_width=230):
                    window = gr.Slider(17, 33, step=8, value=33, label="Frames per window")
                    gr.Markdown("Windows overlap by 9 frames. Larger windows can be faster but use more memory.")
            with gr.Row():
                with gr.Column(min_width=260):
                    mode = gr.Radio(["Fast", "Exact"], value="Fast", label="Kandinsky VSR mode",
                                    info="Fast uses larger decoder tiles and fused kernels when available.")
                    seed = seed_control(True)
                with gr.Column(min_width=230):
                    cc, strength = color_controls()
        bind_video_visibility(group)
        return {
            "enabled": enabled, "model": model, "vae": vae, "scale": scale,
            "window": window, "mode": mode, "seed": seed, "cc": cc, "strength": strength,
        }

    def process(self, pp, **settings):
        """Only video_jobs can supply temporal context. Ignore still-image callbacks."""


class SeedVR2Extras(ImageSRExtras):
    name = "SeedVR2"
    order = 1003
    panel = SeedVR2
    kandinsky = False

    def build_controls(self):
        """Add native video mode, temporal window size and processing mode to the SeedVR2 controls."""
        controls = super().build_controls()
        with gr.Row(visible=False) as self.video_options:
            with gr.Column(min_width=260):
                controls["native"] = gr.Checkbox(
                    True, label="Native SeedVR2 video",
                    info="Process neighboring frames together. Requires the full SeedVR2 VAE.",
                )
                mode = gr.Radio(
                    choices=["Fast", "Exact"], value="Fast", label="SeedVR2 video mode",
                    info="Fast reduces VAE tile overlap. Exact keeps the original tiling and computation.",
                )
            with gr.Column(min_width=230):
                controls["window"] = gr.Slider(
                    5, 33, step=4, value=9, label="SeedVR2 frames per window",
                    info="Larger windows use more memory but can speed up processing by reducing repeated work.",
                )
        controls["mode"] = mode
        controls["native"].change(
            lambda enabled: (gr.update(interactive=enabled), gr.update(interactive=enabled)),
            inputs=[controls["native"]], outputs=[controls["window"], controls["mode"]], queue=False,
        )
        return controls


class RelayVSRExtras(ImageSRExtras):
    name = "RelayVSR"
    order = 1004
    panel = RelayVSR

    def build_controls(self):
        """Reuse the RelayVSR panel controls with Extras seed handling."""
        controls = self.panel().controls(extras=True)
        controls["native"] = gr.Checkbox(
            True, visible=False, label="Native RelayVSR video",
            info="Use neighboring frames for temporal consistency. Disable for independent frames.",
        )
        return controls
