# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Upscale the final clip published by Wan or an optional video exporter."""

import time
from copy import copy
from pathlib import Path

from modules import scripts, scripts_postprocessing, shared

from neo_imagesr import extras, video


class VideoRunner(scripts_postprocessing.ScriptPostprocessingRunner):
    """Run only the upscalers configured in the generation panel."""

    def scripts_in_preferred_order(self):
        """Keep generation independent of the user's Extras filters and ordering."""
        return self.scripts


class VideoUpscale(scripts.Script):
    """Process the final video after Forge or an optional exporter has saved it."""

    # Keep the export callback registered even without Kandinsky VSR weights.
    create_group = False

    def title(self):
        """Identify the only upscaler that has no still-image panel."""
        return extras.KandinskyVSRExtras.name

    def show(self, is_img2img):
        """Run after video exporters on both generation tabs."""
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        """Render only Kandinsky VSR here. Other models own their shared controls."""
        self.video_op = extras.KandinskyVSRExtras()
        self.video_op.generation = True
        self.video_op.controls = self.video_op.ui()
        return list(self.video_op.controls.values()) or None

    def postprocess(self, p, processed, *args):
        """Publish a completed copy while preserving the original clip and Forge job state."""
        path = getattr(processed, "video_path", None)
        if not path or Path(path).suffix.lower() not in {".mp4", ".mkv"}:
            return
        state = shared.state
        if state.interrupted or state.skipped or state.stopping_generation:
            return
        runner = VideoRunner()
        runner.scripts = []
        # Reuse Forge's argument offsets. Panel order can differ between tabs.
        for panel in p.scripts.alwayson_scripts:
            op = getattr(panel, "video_op", None)
            if not isinstance(op, (extras.ImageSRExtras, extras.KandinskyVSRExtras)) or not op.controls:
                continue
            if panel.args_to > len(p.script_args) or not p.script_args[panel.args_from]:
                continue
            op = copy(op)
            op.args_from, op.args_to = panel.args_from, panel.args_to
            runner.scripts.append(op)
        if not runner.scripts:
            return
        runner.scripts.sort(key=lambda op: op.order)
        settings = video.video_settings(runner, p.script_args, generation_seed=processed.seed)

        # Forge still owns the generation job, including its cancellation flags.
        fields = ("job", "job_no", "job_count", "sampling_steps", "sampling_step", "textinfo",
                  "current_image_sampling_step", "time_start")
        previous = {key: getattr(state, key) for key in fields}
        try:
            state.job_count = -1
            state.job_no = 0
            state.sampling_steps = state.sampling_step = 0
            state.time_start = time.time()
            state.job = "Video Upscale"
            state.textinfo = None
            _, _, target = video.process_video(path, runner, settings, True, generated=True,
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
