# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Upscale the final clip published by Wan or an optional video exporter."""

from pathlib import Path

import gradio as gr
from modules import scripts, scripts_postprocessing, shared
from modules.ui_components import InputAccordion

from neo_imagesr import extras, video


class VideoRunner(scripts_postprocessing.ScriptPostprocessingRunner):
    """Run only the upscalers configured in the generation panel."""

    def scripts_in_preferred_order(self):
        """Keep generation independent of the user's Extras filters and ordering."""
        return self.scripts


class VideoUpscale(scripts.Script):
    """Process the final video after Forge or an optional exporter has saved it."""

    sorting_priority = 20

    def title(self):
        """Return the name displayed in both generation tabs."""
        return "Video Upscale"

    def show(self, is_img2img):
        """Show the panel when at least one supported transformer is installed."""
        from neo_imagesr.kvsr import discover

        return scripts.AlwaysVisible if (
            discover(shared.models_path)[0]
            or any(cls.panel().show(is_img2img) for cls in
                   (extras.ImageSRExtras, extras.SeedVR2Extras, extras.RelayVSRExtras))
        ) else None

    def ui(self, is_img2img):
        """Build generation controls with argument offsets local to the video runner."""
        self.runner = VideoRunner()
        self.runner.scripts = []
        inputs = []
        with InputAccordion(False, label=self.title()) as enabled:
            gr.Markdown("Enable one upscaler below. The original clip is kept alongside the upscaled copy.")
            for cls in (extras.KandinskyVSRExtras, extras.SeedVR2Extras, extras.RelayVSRExtras, extras.ImageSRExtras):
                op = cls()
                op.generation = True
                op.filename = __file__
                self.runner.create_script_ui(op, inputs)
                if op.controls:
                    if "seed" in op.controls:
                        op.controls["seed"].label = "Seed (-1 = generation seed)"
                    self.runner.scripts.append(op)
        return [enabled, *inputs]

    def postprocess(self, p, processed, enabled=False, *args):
        """Publish a completed copy while preserving the original clip and Forge job state."""
        path = getattr(processed, "video_path", None)
        if not enabled or not path or Path(path).suffix.lower() not in {".mp4", ".mkv"}:
            return
        state = shared.state
        if state.interrupted or state.skipped or state.stopping_generation:
            return
        settings = video.video_settings(self.runner, args, generation_seed=processed.seed)
        if settings is None:
            processed.comments += "Video Upscale skipped. Enable an upscaler in the panel.\n"
            return

        # Forge still owns the generation job, including its cancellation flags.
        fields = ("job", "job_no", "job_count", "sampling_steps", "sampling_step", "textinfo",
                  "current_image_sampling_step")
        previous = {key: getattr(state, key) for key in fields}
        try:
            state.job = self.title()
            state.job_no = 0
            _, _, target = video.process_video(path, self.runner, settings, True, generated=True,
                                               infotext=processed.info)
            processed.video_path = str(target)
            processed.comments += f"Original video saved to {path}\nUpscaled video saved to {target}\n"
        except video.VideoStopped:
            processed.comments += "Video upscaling stopped. Original video kept.\n"
        except Exception as error:
            processed.comments += f"Video upscaling failed. Original video kept. {error}\n"
            raise
        finally:
            for key, value in previous.items():
                setattr(state, key, value)
