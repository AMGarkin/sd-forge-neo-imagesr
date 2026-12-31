# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Stream existing and generated clips through Forge upscalers using PyAV."""

import logging
import secrets
from collections import deque
from contextlib import ExitStack
from copy import copy
from functools import wraps
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import av
from tqdm import tqdm

from . import windows
from .cache import ModelCache

log = logging.getLogger(__name__)


class VideoProgress:
    """Share one frame estimate between Forge's ETA and the console progress bar."""

    def __init__(self, state, total, passes):
        """Initialize Forge progress counters for all active passes over a clip."""
        self.state = state
        self.total = total
        self.passes = passes
        self.done = {}
        self.console = tqdm(desc="Processing Video", total=total or None, unit="frame", smoothing=0, miniters=1)
        state.job_no = 0
        state.sampling_steps, state.sampling_step = 1000, 0
        state.job_count = total or -1

    def update(self, key, frames):
        """Combine per-pass inference and output progress without counting retries twice."""
        if key == "output" and self.total and frames > self.total:
            # A duration-based estimate can run out before the decoder does.
            self.total = 0
            self.console.total = None
            self.state.job_count = -1
        if not self.total:
            if key == "output":
                self.console.update(frames - self.console.n)
            return
        # Retries, repeated step numbers and overlapped windows cannot undo work.
        self.done[key] = max(self.done.get(key, 0), min(frames, self.total))
        output = self.done.get("output", 0)
        inference = (sum(self.done.values()) - output) / self.passes
        position = 0.95 * inference + 0.05 * output
        # Suppress the extrapolation from initial model loading and tiny steps.
        if position < min(1, self.total * 0.1) and not output:
            return
        self.state.sampling_steps = 1000
        self.state.job_no, self.state.sampling_step = divmod(round(position * 1000), 1000)
        # Temporal models emit frames in bursts. Show the same estimate as Forge.
        if self.state.job_no > self.console.n:
            self.console.update(self.state.job_no - self.console.n)

    def finish(self, count):
        """Replace an absent or inaccurate duration estimate with the final frame count."""
        self.console.total = self.console.n = count
        self.state.job_count = self.state.job_no = count
        self.state.sampling_step = 0

    def window(self, key, start, length, overlap, alignment, fraction):
        """Estimate processed frames from window overlap and the padded final window."""
        if start >= self.total:
            return
        stride = length - overlap
        # Auto can shrink the window mid-clip, leaving start off the new grid.
        remaining = self.total - start
        full = max(0, (remaining - length + stride - 1) // stride)
        tail = remaining - full * stride
        padded = 1 + ((tail - 1 + alignment - 1) // alignment) * alignment
        if alignment == 8:
            padded = max(9, padded)
        previous = start * length / stride
        work = previous + fraction * (length if full else padded)
        self.update(key, self.total * work / (previous + full * length + padded))

    def relay(self, index, sequence, step):
        """Weight Wan keyframe preparation separately from per-frame Flash decoding."""
        # Wan runs on the endpoints, Flash on every frame. Approximate a
        # keyframe as six Flash passes. Position advances before conditioning.
        keys = 1 + (self.total - 1 + sequence.interval - 1) // sequence.interval
        wan = sequence.position + (step / 30 if step < 30 else 0)
        flash = index + max(0, (step - 30) / 10)
        self.update("relay", self.total * (6 * wan + flash) / (6 * keys + self.total))


def video_settings(runner, args, *, generation_seed=None):
    """Use the runner's actual UI offsets, including reordered or disabled scripts."""
    from .extras import ImageSRExtras, KandinskyVSRExtras, SeedVR2Extras

    settings = list(args)
    active = False
    for script in runner.scripts_in_preferred_order():
        if not isinstance(script, (ImageSRExtras, KandinskyVSRExtras)) or not script.controls:
            continue
        indices = {key: script.args_from + i for i, key in enumerate(script.controls)}
        if not settings[indices["enabled"]]:
            continue
        active = True
        # A saved preset or an immediate submit can precede the VAE change event.
        if isinstance(script, SeedVR2Extras) and not script.supports_video(settings[indices["vae"]]):
            settings[indices["native"]] = False
        if "keep" in indices:
            settings[indices["keep"]] = False
        if "seed" in indices and settings[indices["seed"]] == -1:
            settings[indices["seed"]] = generation_seed if generation_seed is not None else secrets.randbits(32)
    return settings if active else None


def install_video_handler():
    """Forge's WebUI dispatcher looks up the video function at submit time."""
    from modules import postprocessing, script_callbacks, scripts

    original = postprocessing.run_postprocessing_video
    if getattr(original, "_neo_imagesr", False):
        return

    @wraps(original)
    def dispatch(mode, image, folder, input_dir, output_dir, show, video_input, *args, save_output=True):
        """Route enabled extension panels through the streaming pipeline and delegate other jobs to Forge."""
        runner = scripts.scripts_postproc
        settings = video_settings(runner, args)
        if settings is None:
            return original(mode, image, folder, input_dir, output_dir, show, video_input, *args, save_output=save_output)
        return run_video(video_input, runner, settings, save_output)

    def unload():
        """Restore the previous Forge handler if this extension still owns the dispatcher."""
        if postprocessing.run_postprocessing_video is dispatch:
            postprocessing.run_postprocessing_video = original

    dispatch._neo_imagesr = True
    postprocessing.run_postprocessing_video = dispatch
    script_callbacks.on_script_unloaded(unload)


class VideoStopped(Exception):
    """Abort the clip before publishing a partially processed video."""


def configure_encoder(dst, video, rate, opts, image, info):
    """Configure H.264 output from the first processed frame and the source time base."""
    if image.width % 2 or image.height % 2:
        raise ValueError("H.264 requires even output dimensions. Adjust the upscale size.")
    dst.metadata["description"] = info
    encoder = dst.add_stream("libx264", rate=rate)
    encoder.width, encoder.height = image.size
    encoder.pix_fmt = "yuv420p"
    encoder.codec_context.time_base = video.time_base
    encoder.options = {
        "crf": str(int(opts.video_crf)),
        "preset": opts.video_preset,
        "profile": opts.video_profile,
    }
    return encoder


def stream_video(source, destination, opts, process, start):
    """Decode and encode incrementally, retaining source timestamps and audio packets."""
    with ExitStack() as stack:
        src = stack.enter_context(av.open(str(source)))
        video = src.streams.best("video")
        if video is None:
            raise ValueError("The input clip has no video stream.")
        rate = video.average_rate or video.guessed_rate
        if not rate:
            raise ValueError("Cannot determine the input frame rate.")
        start(video.frames or round((src.duration or 0) * rate / av.time_base))
        dst = stack.enter_context(av.open(str(destination), "w")) if destination else None
        audio = list(src.streams.audio) if dst else []
        # The muxer needs the first processed frame's dimensions before writing its header.
        pending = []
        last = None

        def decoded():
            """Yield decoded frames and timestamps while remuxing the original audio packets."""
            for packet in src.demux(video, *audio):
                if packet.stream.index != video.index:
                    if packet.dts is None:
                        continue
                    if last is None:
                        pending.append(packet)
                    else:
                        packet.stream = tracks[packet.stream.index]
                        dst.mux(packet)
                    continue
                for frame in packet.decode():
                    yield frame.to_image(), frame.pts

        for count, (image, info, pts) in enumerate(process(decoded())):
            if last is None:
                description = info
                if dst:
                    encoder = configure_encoder(dst, video, rate, opts, image, info)
                    tracks = {s.index: dst.add_stream_from_template(s) for s in audio}
                    for early in pending:
                        early.stream = tracks[early.stream.index]
                        dst.mux(early)
                    pending.clear()
            elif image.size != last.size:
                raise ValueError("The output dimensions changed during video processing.")
            if dst:
                result = av.VideoFrame.from_image(image.convert("RGB"))
                result.time_base = video.time_base
                result.pts = pts if pts is not None else round(count / rate / video.time_base)
                dst.mux(encoder.encode(result))
            last = image
        if last is None:
            raise ValueError("The input clip has no decodable frames.")
        if dst:
            dst.mux(encoder.encode())
        return last, description


def process_stage(frames, runner, settings, check):
    """Apply an ordered group of frame-based Extras operations with cancellation checks."""
    for pp, pts in frames:
        check()
        runner.run(pp, settings)
        check()
        yield pp, pts


def video_jobs(frames, runner, settings, check):
    """Split the ordered Extras pipeline only at native temporal operations."""
    from .extras import KandinskyVSRExtras, RelayVSRExtras, SeedVR2Extras

    scripts = runner.scripts_in_preferred_order()
    start = 0
    for index, script in enumerate(scripts):
        if not isinstance(script, (SeedVR2Extras, RelayVSRExtras, KandinskyVSRExtras)) or not script.controls:
            continue
        values = dict(zip(script.controls, settings[script.args_from:script.args_to], strict=True))
        if not (values.get("enabled") and values.get("native", True) and values.get("detail", 1)):
            continue
        if start < index:
            before = copy(runner)
            before.scripts = scripts[start:index]
            frames = process_stage(frames, before, settings, check)
        if isinstance(script, KandinskyVSRExtras):
            frames = kandinsky_windows(frames, values, check)
        elif isinstance(script, SeedVR2Extras):
            frames = seed_windows(frames, script, values, check)
        else:
            relay = copy(runner)
            relay.scripts = [script]
            frames = relay_windows(frames, relay, settings, check)
        start = index + 1
    after = copy(runner)
    after.scripts = scripts[start:]
    for pp, pts in frames:
        yield pp, pts, after


def _window_memory(cache, owner, device):
    """Measure free VRAM after releasing the previous stage and Forge generation models."""
    from backend import memory_management as mm

    from .panels import prepare_device

    cache.close()
    cache.owner = owner
    prepare_device(mm, cache)
    return mm.get_free_memory(device)


def kandinsky_windows(frames, values, check):
    """Align the noise grid across windows and crossfade the nine shared frames."""
    import torch
    from backend import memory_management as mm
    from modules import shared
    from PIL import Image

    from . import kvsr
    from .panels import prepare_device, publish

    models, vaes, upscalers = kvsr.discover(shared.models_path)
    mode = values["mode"]
    scale = float(values["scale"] or 0)
    auto = values["window"] == "Auto"
    length = windows.KANDINSKY[0] if auto else int(values["window"])
    if length not in windows.KANDINSKY or scale not in (2, 2.25, 4):
        raise ValueError("Select a valid Kandinsky VSR window and install a matching latent upscaler.")
    paths = models.get(values["model"]), vaes.get(values["vae"]), upscalers.get(int(scale))
    if not all(paths):
        raise ValueError("Kandinsky VSR needs a model, KVAE 3D t4s16 and a matching latent upscaler.")
    device = mm.get_torch_device()
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise ValueError("Kandinsky VSR requires CUDA with bfloat16 support.")
    pending, tail = [], []
    small = False
    if auto:
        import psutil

        pending.extend(islice(frames, 1))
        if not pending:
            return
        check()
        free = _window_memory(pending[0][0].neo_cache, paths, device)
        length = windows.choose_kandinsky(pending[0][0].image.size, scale, free, psutil.virtual_memory().available,
                                          paths[0].stat().st_size)
        small = free < windows.KANDINSKY_CODEC_BYTES
        log.info("Kandinsky VSR Auto: %d frames, %d MiB free VRAM", length, free // windows.MIB)
    seed = int(values["seed"])
    params = {"Kandinsky VSR": paths[0].name, "KVAE": paths[1].name, "Latent upscaler": paths[2].name,
              "VSR mode": mode, "VSR scale": scale, "VSR seed": seed, "VSR window": length, "VSR overlap": 9,
              "VSR color correction": values["cc"], "VSR strength": values["strength"]}
    offset = 0
    size = None
    while True:
        pending.extend(islice(frames, max(0, length + 1 - len(pending))))
        if not pending:
            return
        batch = pending[:length]
        images = [pp.image for pp, _ in batch]
        size = size or images[0].size
        if any(image.size != size for image in images):
            raise ValueError("Kandinsky VSR requires a constant input size.")
        check()
        shared.state.job = "Kandinsky 6.0 VSR 2.0"

        batch_size = len(batch)

        def progress(i, total, start=offset, count=batch_size, tracker=batch[0][0].neo_progress, window=length):
            """Report KVAE segments and sampling steps within the current window."""
            shared.state.textinfo = f"Kandinsky VSR frames {start + 1}-{start + count} ({i / total:.0%})"
            tracker.window("kvsr", start, window, 9, 8, i / total)

        cache = batch[0][0].neo_cache
        if cache.owner != paths:
            cache.close()
            cache.owner = paths
        prepare_device(mm, cache)
        args = images, paths, scale, seed, offset, device, check, progress
        try:
            restored = kvsr.restore(*args, small=small, mode=mode, cache=cache)
        except torch.cuda.OutOfMemoryError:
            if small:
                if not auto or len(batch) <= windows.KANDINSKY[0]:
                    raise
                length = max(n for n in windows.KANDINSKY if n < len(batch))
                params["VSR window"] = length
                log.warning("Low VRAM, retrying Kandinsky VSR with %d frames", length)
            small = True
            restored = None
        if restored is None:
            check()
            torch.cuda.empty_cache()
            continue
        if len(restored) != len(batch):
            raise RuntimeError(f"{shared.state.job} returned {len(restored)} frames for {len(batch)} inputs.")
        for i, previous in enumerate(tail):
            restored[i] = Image.blend(previous, restored[i], (i + 1) / 10)
        final = len(pending) <= length
        emit = len(batch) if final else length - 9
        for (pp, pts), result in zip(batch[:emit], restored[:emit], strict=True):
            check()
            publish(None, pp, result, params, values["cc"], values["strength"], False, "-kvsr")
            yield pp, pts
        if final:
            return
        tail = restored[emit:]
        offset += emit
        del pending[:emit]
        del args, images, restored, batch


def seed_windows(frames, script, values, check):
    """Keep only the overlap and one frame of lookahead between inference calls."""
    import torch
    from backend import memory_management as mm
    from modules import shared
    from PIL import Image

    from .panels import publish, target_size

    window = values.pop("window")
    auto = window == "Auto"
    length = windows.SEED[0] if auto else int(window)
    if length not in windows.SEED:
        raise ValueError("Invalid SeedVR2 video window length.")
    values.pop("native")
    mode = values.pop("mode")
    if mode not in ("Fast", "Exact"):
        raise ValueError("Invalid SeedVR2 video mode.")
    panel = script.panel()
    pending = []
    if auto:
        pending.extend(islice(frames, 1))
        if not pending:
            return
        check()
        _, target = target_size(pending[0][0].image.size, values["scale"], values["width"], values["height"])
        owner = (panel.suffix, values["model"], values["vae"])
        free = _window_memory(pending[0][0].neo_cache, owner, mm.get_torch_device())
        length = windows.choose_seed(target, mode, free)
        log.info("SeedVR2 Auto: %d frames, %d MiB free VRAM", length, free // windows.MIB)
    tail = []
    size = None
    while True:
        overlap = 1 if length == 5 else 3
        pending.extend(islice(frames, max(0, length + 1 - len(pending))))
        if not pending:
            return
        batch = pending[:length]
        images = [pp.image for pp, _ in batch]
        size = size or images[0].size
        if any(image.size != size for image in images):
            raise ValueError("Native SeedVR2 requires a constant input size.")
        check()
        shared.state.job = script.name
        request = copy(batch[0][0])
        request.neo_seed_frames = images
        request.neo_seed_mode = mode
        request.neo_window = length, overlap
        try:
            response = panel.postprocess_image_after_composite(None, request, **values)
            if response is None:
                raise VideoStopped
        except torch.cuda.OutOfMemoryError:
            if not auto or len(batch) <= windows.SEED[0]:
                raise
            length = max(n for n in windows.SEED if n < len(batch))
            log.warning("Low VRAM, retrying SeedVR2 with %d frames", length)
            response = None
        check()
        if response is None:
            torch.cuda.empty_cache()
            continue
        restored, params = response
        params["SeedVR2 processing"] = mode
        params["SeedVR2 window"] = length
        params["SeedVR2 overlap"] = overlap
        if len(restored) != len(batch):
            raise RuntimeError(f"{shared.state.job} returned {len(restored)} frames for {len(batch)} inputs.")
        for i, previous in enumerate(tail):
            # Favor the previous window at the new causal boundary.
            alpha = i / (len(tail) - 1) if len(tail) > 1 else 0
            restored[i] = Image.blend(previous, restored[i], alpha)
        final = len(pending) <= length
        emit = len(batch) if final else length - overlap
        for (pp, pts), result in zip(batch[:emit], restored[:emit], strict=True):
            check()
            publish(None, pp, result, params, values["cc"], values["strength"], False, panel.suffix)
            yield pp, pts
        if final:
            return
        tail = restored[emit:]
        del pending[:emit]
        del request, response, batch, restored, images


def relay_windows(frames, runner, settings, check):
    """Overlap CPU color matching with one more frame of GPU inference."""
    from concurrent.futures import ThreadPoolExecutor

    def finish(pp, pts):
        """Wait for color correction before handing the frame to the next stage."""
        pp.image = pp.neo_relay_result.result()
        del pp.neo_relay_result
        check()
        return pp, pts

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="RelayVSR") as worker:
        pending = None
        for pp, pts in relay_frames(frames, runner, settings, check, worker):
            if pending is not None:
                yield finish(*pending)
                pending = None
            if hasattr(pp, "neo_relay_result"):
                pending = pp, pts
            else:
                yield pp, pts
        if pending is not None:
            yield finish(*pending)


def relay_frames(frames, runner, settings, check, worker):
    """Look ahead to the right endpoint after preceding Extras operations."""
    from .relay import RelaySequence

    sequence = RelaySequence()
    first = True
    size = None
    window = deque()
    while True:
        # Peek one frame past the endpoint so Wan can skip storing the last
        # keyframe's history without trusting container frame counts.
        length = sequence.interval + int(first)
        window.extend(islice(frames, length + 1 - len(window)))
        sequence.last = len(window) <= length
        lookahead = None if sequence.last else window.pop()
        if not window:
            break
        for pp, _ in window:
            check()
            if size is None:
                size = pp.image.size
            if pp.image.size != size:
                raise ValueError("Native RelayVSR requires a constant input size.")
        sequence.single = first and len(window) == 1
        endpoint = window[-1][0].image
        while window:
            pp, pts = window.popleft()
            pp.neo_relay = sequence, endpoint
            pp.neo_relay_worker = worker
            runner.run(pp, settings)
            check()
            sequence, _ = pp.neo_relay
            del pp.neo_relay, pp.neo_relay_worker
            yield pp, pts
            endpoint = None
        if lookahead is None:
            return
        window.append(lookahead)
        first = False


def run_video(filename, runner, settings, save_output):
    """Own the job lifecycle only for standalone Extras submissions."""
    from modules import shared, ui_common

    shared.state.begin(job="extras")
    try:
        last, info, target = process_video(filename, runner, settings, save_output)
        log = ui_common.plaintext_to_html(f"Saved video: {target}") if target else ""
        return [last], ui_common.plaintext_to_html(info), log
    except VideoStopped:
        return [], "", "Video processing stopped. No output saved."
    finally:
        shared.state.end()


def process_video(filename, runner, settings, save_output, *, generated=False, infotext=""):
    """Stream a clip within the current Forge job and publish only a complete file."""
    from modules import (
        devices,
        images,
        infotext_utils,
        scripts_postprocessing,
        shared,
    )

    source = Path(filename)
    if not source.is_file():
        raise ValueError("Enter a local video file in Input Clip.")
    state, opts = shared.state, shared.opts

    cache = ModelCache()

    from .extras import ImageSRExtras, KandinskyVSRExtras

    suffixes = [
        script.panel.suffix if isinstance(script, ImageSRExtras) else "-kvsr"
        for script in runner.scripts_in_preferred_order()
        if isinstance(script, (ImageSRExtras, KandinskyVSRExtras)) and script.controls
        and settings[script.args_from + list(script.controls).index("enabled")]
    ]
    progress = None

    def start(total):
        """Initialize clip progress once the demuxer has estimated the frame count."""
        nonlocal progress
        progress = VideoProgress(state, total, max(1, len(suffixes)))

    def check():
        """Stop the entire video job when Forge receives a cancellation or skip request."""
        if state.interrupted or state.stopping_generation or state.skipped:
            raise VideoStopped

    def inputs(frames):
        """Attach the shared cache, frame index and progress tracker to each decoded image."""
        for index, (image, pts) in enumerate(frames):
            check()
            pp = scripts_postprocessing.PostprocessedImage(image)
            pp.neo_video_frame = True
            pp.neo_index = index
            pp.neo_progress = progress
            pp.neo_cache = cache
            yield pp, pts

    def process(frames):
        """Run the remaining Extras operations and yield frames with metadata and timestamps."""
        jobs = video_jobs(inputs(frames), runner, settings, check)
        count = 0
        for count, (pp, pts, operations) in enumerate(jobs, start=1):
            check()
            state.current_image_sampling_step = 0
            state.textinfo = f"Frame {count}"
            operations.run(pp, settings)
            check()
            progress.update("output", count)
            state.assign_current_image(pp.image)
            info = ", ".join(k if k == v else f"{k}: {infotext_utils.quote(v)}" for k, v in pp.info.items())
            yield pp.image, "\n".join(filter(None, (infotext, info))), pts
        if count:
            progress.finish(count)

    devices.torch_gc()
    try:
        target = None
        if save_output:
            folder = source.parent if generated else Path(opts.outdir_samples or opts.outdir_videos)
            folder.mkdir(parents=True, exist_ok=True)
            stem = source.stem + "".join(suffixes)
            number = images.get_next_sequence_number(folder, stem)
            target = folder / f"{stem}-{number:04}.{opts.video_container}"
            with TemporaryDirectory(dir=folder) as temp:
                partial = Path(temp) / target.name
                last, info = stream_video(source, partial, opts, process, start)
                if state.interrupted or state.stopping_generation or state.skipped:
                    raise VideoStopped
                partial.rename(target)
        else:
            last, info = stream_video(source, None, opts, process, start)
        return last, info, target
    finally:
        if progress is not None:
            progress.console.close()
        cache.close()
