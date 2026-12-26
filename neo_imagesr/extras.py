"""Forge Extras adapters for existing still images and image batches."""

import gradio as gr
from gradio.context import get_blocks_context
from modules.scripts_postprocessing import ScriptPostprocessing
from modules.ui_components import InputAccordion

from .panels import NeoImageSR, SeedVR2, defaults, panel_controls, seed_choices


class ImageSRExtras(ScriptPostprocessing):
    name = "Kandinsky ImageSR"
    order = 1001
    panel = NeoImageSR
    kandinsky = True

    def ui(self):
        """Reuse the generation layout and exclude the Single Video tab."""
        if not self.panel().show(False):
            return {}
        video = gr.State(False)
        with gr.Column() as group, InputAccordion(False, label=self.name) as enabled:
            labels = (
                ("Kandinsky ImageSR 2.0", "FLUX.1 VAE", defaults)
                if self.kandinsky
                else ("SeedVR2 model", "SeedVR2 VAE", seed_choices)
            )
            model, vae, scale, detail, width, height, kernels, cc, keep, strength = panel_controls(
                *labels, kandinsky=self.kandinsky, extras=True
            )
        tabs = {"extras_single_tab", "extras_batch_process_tab", "extras_batch_directory_tab", "extras_single_video"}
        for block in list(get_blocks_context().blocks.values()):
            if isinstance(block, gr.Tab) and block.elem_id in tabs:
                block.select(
                    lambda hidden=block.elem_id == "extras_single_video": (hidden, gr.update(visible=not hidden)),
                    inputs=[],
                    outputs=[video, group],
                    queue=False,
                )
        controls = {
            "enabled": enabled,
            "model": model,
            "vae": vae,
            "scale": scale,
            "creativity" if self.kandinsky else "seed": detail,
            "width": width,
            "height": height,
            "cc": cc,
            "keep": keep,
            "strength": strength,
            "video": video,
        }
        if self.kandinsky:
            controls["kernels"] = kernels
        return controls

    def process(self, pp, enabled=False, video=False, **settings):
        """Run the selected image pass and let Forge handle the output files."""
        if enabled and not video:
            self.panel().postprocess_image_after_composite(None, pp, enabled=True, **settings)


class SeedVR2Extras(ImageSRExtras):
    name = "SeedVR2"
    order = 1002
    panel = SeedVR2
    kandinsky = False
