# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Forge generation panels and shared image and video inference callbacks."""

import logging
import secrets
from contextlib import nullcontext
from copy import copy
from pathlib import Path

import gradio as gr
import torch
from modules import scripts, shared, ui_common
from PIL import Image, ImageOps

from .cache import image_cache
from .color import METHODS, correct, method_name

log = logging.getLogger("Neo ImageSR")


DEFAULT_METHOD = "Wavelet"
DEFAULT_STRENGTH = 50


def prepare_device(mm, cache):
    """Leave the allocator warm between inputs of the same batch."""
    def prepare():
        """Unload Forge models and release unused GPU memory before the first inference pass."""
        mm.unload_all_models()
        mm.soft_empty_cache()

    if cache is None:
        prepare()
    else:
        cache.load("device", prepare)


def model_choices(cache, discover, *args):
    """Only rescan files when a new clip or image starts."""
    if cache is None:
        return discover(*args)
    return cache.load("choices", discover, *args)


def color_strength(params, key):
    """Preserve full-strength legacy PNG corrections and default new images to 50%."""
    return int(params.get(key + " strength", 100 if key in params else DEFAULT_STRENGTH))


def seed_control(extras):
    """Create a seed input whose label explains what -1 means in the current tab."""
    return gr.Number(
        value=-1,
        precision=0,
        minimum=-1,
        label="Seed (-1 = random)" if extras else "Seed (-1 = generation seed)",
    )


def color_controls():
    """Build the color correction controls and disable strength when correction is off."""
    method = gr.Dropdown(choices=list(METHODS), value=DEFAULT_METHOD, label="Color Correction Method")
    strength = gr.Slider(0, 100, value=DEFAULT_STRENGTH, step=1, label="Color Correction Strength (%)")
    method.change(lambda v: gr.update(interactive=v != "None"), inputs=method, outputs=strength, queue=False)
    return method, strength


def panel_controls(model_label, vae_label, get_choices, *, kandinsky, extras=False):
    """Arrange sizing and color controls side by side, with hardware settings below."""
    models, vaes = get_choices()
    with gr.Row():
        model = gr.Dropdown(label=model_label, **models)
        refresh = ui_common.ToolButton(value=ui_common.refresh_symbol, tooltip="Refresh models and VAEs")

    with gr.Row():
        with gr.Column(min_width=260):
            scale = gr.Radio(["1", "2", "4", "Custom"], value="2", label="Scale")
            with gr.Row(visible=False) as dimensions:
                width = gr.Number(value=0, precision=0, minimum=0, min_width=112, label="Width (0 = auto)")
                height = gr.Number(value=0, precision=0, minimum=0, min_width=112, label="Height (0 = auto)")
            scale.change(lambda v: gr.update(visible=v == "Custom"), inputs=scale, outputs=dimensions, queue=False)
            if kandinsky:
                detail = gr.Slider(0, 8, value=2, step=1, label="Creativity")
            else:
                detail = seed_control(extras)
        with gr.Column(min_width=230):
            method, strength = color_controls()

    kernels = None
    with gr.Accordion("VAE and kernels" if kandinsky else "VAE", open=not vaes["value"]), gr.Row():
        vae = gr.Dropdown(label=vae_label, **vaes)
        if kandinsky:
            kernels = gr.Radio(["Auto", "PyTorch", "Triton"], value="Auto", label="Kernels")
    refresh.click(
        lambda m, v: tuple(gr.update(**opt) for opt in get_choices(m, v)),
        inputs=[model, vae],
        outputs=[model, vae],
        queue=False,
    )
    keep = gr.Checkbox(True, label="Save Original Image")
    return model, vae, scale, detail, width, height, kernels, method, keep, strength


def is_imagesr(path):
    """Identify Kandinsky ImageSR by its tensor names without loading any weights."""
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(path), framework="pt", device="cpu") as state:
            keys = set(state.keys())
    except (OSError, SafetensorError):
        log.warning("Cannot read ImageSR checkpoint header: %s", path)
        return False
    depth, projection = (47, "qkv") if "bridge.weight" in keys else (50, "to_query")
    return {
        "time_embed_table",
        "visual_embeddings.in_layer.weight",
        "out_layer.out_layer.weight",
        f"visual_transformer_blocks.{depth - 1}.self_attention.{projection}.weight",
    } <= keys


def imagesr_models():
    """Find ImageSR checkpoints for both panel visibility and model selection."""
    root = Path(shared.models_path) / "Stable-diffusion"
    return {
        p.relative_to(root).as_posix(): p
        for p in sorted(root.rglob("*.safetensors"))
        if (
            "imagesr" in "".join(c for c in p.stem.lower() if c.isalnum())
            or "kandinskysr" in [part.lower() for part in p.parts]
        )
        and is_imagesr(p)
    }


def choices():
    """Collect ImageSR checkpoints and VAE paths keyed by their dropdown labels."""
    from modules.sd_vae import vae_dict

    vaes = dict(vae_dict)
    default = Path(shared.models_path) / "VAE" / "ae.safetensors"
    if default.is_file():
        vaes.setdefault(default.name, default)
    return imagesr_models(), vaes


def defaults(current=None, current_vae=None):
    """Keep valid selections and prefer Flash INT8 and FLUX.1 on first use."""
    if current is not None or current_vae is not None:
        from modules.sd_vae import refresh_vae_list

        refresh_vae_list()
    models, vaes = choices()
    preferred = next((k for k in models if "flash" in k.lower() and "int8" in k.lower()), next(iter(models), None))
    ae = next((k for k, v in vaes.items() if Path(v).name.lower() == "ae.safetensors"), None)
    preferred = current if current in models else preferred
    ae = current_vae if current_vae in vaes else ae
    return {"choices": list(models), "value": preferred}, {"choices": list(vaes), "value": ae}


def target_size(size, scale, width, height):
    """Choose the smallest native pass covering the requested output dimensions."""
    w, h = size
    if scale != "Custom":
        factor = int(scale)
        return factor, (w * factor, h * factor)
    width, height = int(width), int(height)
    if min(width, height) < 0 or not (width or height):
        raise ValueError("Set at least one positive output dimension.")
    width = width or max(1, round(height * w / h))
    height = height or max(1, round(width * h / w))
    for factor in (1, 2, 4):
        if width <= w * factor and height <= h * factor:
            return factor, (width, height)
    raise ValueError("Custom dimensions cannot exceed 4x the input on either axis.")


class Cancelled(Exception):
    """Signal that Forge requested a skip or interruption during inference."""


def check():
    """Stop inference when Forge receives a skip or interrupt request."""
    if shared.state.interrupted or shared.state.skipped or shared.state.stopping_generation:
        raise Cancelled()


def progress(i, total):
    """Report completed tiles to the active Forge job."""
    shared.state.textinfo = f"Kandinsky ImageSR — {i}/{total}"
    shared.state.sampling_steps = total
    shared.state.sampling_step = i


class NeoImageSR(scripts.Script):
    """Upscale composited images and manage model reuse across a Forge batch."""

    suffix = "-imagesr"

    def title(self):
        """Return the extension panel title."""
        return "Kandinsky ImageSR"

    def show(self, is_img2img):
        """Show the panel in either generation tab only when ImageSR weights exist."""
        return scripts.AlwaysVisible if imagesr_models() else None

    def generation_controls(self, operation):
        """Bind one set of Forge inputs to the image callback and the final clip runner."""
        self.video_op = operation
        operation.generation = True
        operation.controls = operation.ui()
        return operation.controls

    def ui(self, *args, **kwargs):
        """Build the controls and register their PNG metadata mappings."""
        from .extras import ImageSRExtras

        controls = self.generation_controls(ImageSRExtras())
        self.infotext_fields = [
            (controls["enabled"], lambda d: "ImageSR model" in d),
            (controls["model"], "ImageSR model"),
            (controls["vae"], "ImageSR VAE"),
            (controls["scale"], lambda d: str(d.get("ImageSR scale", 2))),
            (controls["width"], "ImageSR width"),
            (controls["height"], "ImageSR height"),
            (controls["kernels"], "ImageSR kernels"),
            (controls["creativity"], "ImageSR creativity"),
            (controls["cc"], lambda d: method_name(d.get("ImageSR color", DEFAULT_METHOD))),
            (controls["strength"], lambda d: color_strength(d, "ImageSR color")),
        ]
        return list(controls.values())

    def postprocess_image_after_composite(self, p, pp, enabled, model, *args, **kwargs):
        """Skip frames awaiting video export and retry image upscaling without cached weights on OOM."""
        if not enabled:
            return
        from backend import args as forge_args
        from backend import memory_management as mm

        if p is not None:
            # Wan also runs image callbacks for every frame before exporting the clip.
            if any(getattr(getattr(p, key, None), "output", None) == "Video" for key in ("h3_request", "ltx_request")):
                return
            if p.batch_size > 1 and forge_args.dynamic_args.wan and getattr(p.sd_model, "is_wan", False):
                return
            if hasattr(self, "video_op") and "native" in self.video_op.controls:
                keys = list(self.video_op.controls)
                args = args[:keys.index("native") - 2]  # enabled and model are explicit arguments

        state = shared.state
        old = state.textinfo, state.sampling_steps, state.sampling_step
        video = getattr(pp, "neo_video_frame", False)
        vae = None if self.suffix == "-relayvsr" else kwargs.get("vae", args[0] if args else None)
        owner = (self.suffix, model, vae)
        more = False
        if video:
            context = nullcontext(pp.neo_cache)
        else:
            if p is None:
                batch = ("extras", state.time_start, owner)
                more = state.job_no < state.job_count
            else:
                batch = ("generation", id(p), getattr(p, "iteration", 0), owner)
                more = (pp.index + 1) % p.batch_size != 0
            context = image_cache(batch, more, self.suffix == "-imagesr")
        try:
            with context as cache:
                if cache is not None and not cache.disabled:
                    if cache.owner != owner:
                        cache.close()
                        cache.owner = owner
                    try:
                        return self._upscale(p, pp, cache, model, *args, **kwargs)
                    except torch.cuda.OutOfMemoryError:
                        log.warning("Retrying %s without cached weights due to low VRAM", self.title())
                        cache.close()
                        cache.disabled = True
                    torch.cuda.empty_cache()
                return self._upscale(p, pp, None, model, *args, **kwargs)
        except Cancelled:
            return
        except Exception as exc:
            if video:
                raise
            log.exception("%s failed, keeping original", self.title())
            gr.Warning(f"{self.title()}: {exc}")
        finally:
            if not hasattr(pp, "neo_progress"):
                state.textinfo, state.sampling_steps, state.sampling_step = old
            if not video and (not more or state.interrupted or state.skipped):
                mm.soft_empty_cache()

    def _upscale(
        self, p, pp, cache, model, vae, scale, creativity, width, height, kernels, cc, keep, strength=100
    ):
        """Upscale the composited image and either replace it or queue a second result."""
        from backend import memory_management as mm

        from neo_imagesr.engine import upscale

        check()
        models, vaes = model_choices(cache, choices)
        if model not in models or vae not in vaes:
            raise ValueError("Select an ImageSR checkpoint and FLUX.1 ae.safetensors, then retry.")
        device = mm.get_torch_device()
        if device.type != "cuda":
            raise ValueError("This ImageSR backend requires CUDA.")
        factor, size = target_size(pp.image.size, scale, width, height)
        prepare_device(mm, cache)
        def report(i, total):
            """Report ImageSR tile progress for the active image or video frame."""
            if hasattr(pp, "neo_progress"):
                shared.state.textinfo = f"Kandinsky ImageSR - {i}/{total}"
                pp.neo_progress.update("imagesr", pp.neo_index + i / total)
            else:
                progress(i, total)

        result = upscale(
            pp.image, models[model], vaes[vae], factor, int(creativity), device, check, report, kernels, cache=cache
        )
        if size != result.size:
            result = ImageOps.fit(result, size, method=Image.Resampling.LANCZOS)
        check()
        params = {
            "ImageSR model": model,
            "ImageSR VAE": vae,
            "ImageSR scale": scale,
            "ImageSR width": int(width),
            "ImageSR height": int(height),
            "ImageSR kernels": kernels,
            "ImageSR creativity": int(creativity),
            "ImageSR color": method_name(cc),
            "ImageSR color strength": int(strength),
            "ImageSR output": f"{result.width}x{result.height}",
        }
        publish(p, pp, result, params, cc, strength, keep, "-imagesr")

    def postprocess(self, p, processed, *args):
        """Insert queued images and their metadata at matching gallery positions."""
        extra = vars(p).pop("_neo" + self.suffix, [])
        if extra:
            processed.extra_images[:0] = [im for im, _ in extra]
            first = len(processed.images)
            processed.infotexts[first:first] = [info for _, info in extra]


def publish(p, pp, result, params, cc, strength, keep, suffix):
    """Apply optional color matching and publish the result with Forge metadata."""
    from modules import images
    from modules.processing import create_infotext

    result = correct(pp.image, result, cc, strength)
    if "A" in pp.image.getbands():
        result.putalpha(pp.image.getchannel("A").resize(result.size))
    if p is None:
        # Extras owns file naming, batch iteration and gallery output.
        if keep:
            pp.extra_images.append(pp.create_copy(pp.image, nametags=["original"], disable_processing=True))
        pp.image = result
        pp.nametags.append(suffix.lstrip("-"))
        pp.info.update(params)
        return
    i = pp.index % p.batch_size
    info = pp.infotext or create_infotext(
        p, p.prompts, p.seeds, p.subseeds, index=i, all_negative_prompts=p.negative_prompts
    )
    from modules.infotext_utils import quote

    info += "".join(f", {key}: {quote(str(value))}" for key, value in params.items())
    if not keep:
        pp.image, pp.infotext, pp.suffix = result, info, suffix
        return
    if shared.opts.enable_pnginfo:
        result.info["parameters"] = info
    if p.save_samples():
        images.save_image(
            result,
            p.outpath_samples,
            "",
            p.seeds[i],
            p.prompts[i],
            shared.opts.samples_format,
            info=info,
            p=p,
            suffix=suffix,
        )
    vars(p).setdefault("_neo" + suffix, []).append((result, info))


def seed_choices(model=None, vae=None):
    """Preserve valid choices and prefer the six-block model and full VAE."""
    from neo_imagesr.seed_models import discover, supports_video

    models, vaes = discover(shared.models_path)
    if model not in models:
        model = next((k for k, v in models.items() if v[1] == 6), next(iter(models), None))
    if vae not in vaes:
        vae = next((k for k in vaes if supports_video(shared.models_path, k)), next(iter(vaes), None))
    return {"choices": list(models), "value": model}, {"choices": list(vaes), "value": vae}


class SeedVR2(NeoImageSR):
    """Restore individual images or temporal windows with the selected SeedVR2 VAE."""

    suffix = "-seedvr2"

    def title(self):
        """Return the standalone SeedVR2 panel label."""
        return "SeedVR2"

    def show(self, is_img2img):
        """Show SeedVR2 only when a compatible transformer is present."""
        from neo_imagesr.seed_models import discover

        return scripts.AlwaysVisible if discover(shared.models_path)[0] else None

    def ui(self, *args, **kwargs):
        """Build independent SeedVR2 controls and PNG parameter bindings."""
        from .extras import SeedVR2Extras

        controls = self.generation_controls(SeedVR2Extras())
        self.infotext_fields = [
            (controls["enabled"], lambda d: "SeedVR2 model" in d),
            (controls["model"], "SeedVR2 model"),
            (controls["vae"], "SeedVR2 VAE"),
            (controls["scale"], lambda d: str(d.get("SeedVR2 scale", 2))),
            (controls["seed"], "SeedVR2 seed"),
            (controls["width"], "SeedVR2 width"),
            (controls["height"], "SeedVR2 height"),
            (controls["cc"], lambda d: method_name(d.get("SeedVR2 color", DEFAULT_METHOD))),
            (controls["strength"], lambda d: color_strength(d, "SeedVR2 color")),
        ]
        return list(controls.values())

    def _upscale(
        self, p, pp, cache, model, vae, scale, seed, width, height, cc, keep, strength=100
    ):
        """Run the selected one-step SeedVR2 model on the complete generated image."""
        from backend import memory_management as mm

        from neo_imagesr.seed import restore
        from neo_imagesr.seed_models import discover

        state = shared.state

        tracker = getattr(pp, "neo_progress", None)
        index = getattr(pp, "neo_index", 0)
        window = getattr(pp, "neo_window", None)

        def report(i, total):
            """Expose model staging and decoding progress to Forge."""
            state.textinfo = f"SeedVR2 - {i}/{total}"
            if tracker is None:
                state.sampling_steps, state.sampling_step = total, i
            elif window:
                tracker.window("seed", index, *window, 4, i / total)
            else:
                tracker.update("seed", index + i / total)

        check()
        models, vaes = model_choices(cache, discover, shared.models_path)
        if model not in models or vae not in vaes:
            raise ValueError("Select a SeedVR2 transformer and a SeedVR2 VAE.")
        if not (Path(__file__).resolve().parents[1] / "neo_imagesr/seed_runtime/pos_emb.pt").is_file():
            raise RuntimeError("SeedVR2 runtime missing. Enable extension installers and restart Forge. Check the startup log.")
        path, depth = models[model]
        _, size = target_size(pp.image.size, scale, width, height)
        if seed == -1:
            seed = secrets.randbits(32) if p is None else p.seeds[pp.index % p.batch_size]
        actual = int(seed)
        device = mm.get_torch_device()
        if device.type != "cuda":
            raise ValueError("SeedVR2 requires CUDA.")
        prepare_device(mm, cache)
        frames = getattr(pp, "neo_seed_frames", None)
        result = restore(
            frames or pp.image, path, depth, vaes[vae], size, actual, device, check, report,
            cache=cache, mode=getattr(pp, "neo_seed_mode", "Exact"),
        )
        check()
        params = {
            "SeedVR2 model": model,
            "SeedVR2 VAE": vae,
            "SeedVR2 scale": scale,
            "SeedVR2 seed": actual,
            "SeedVR2 width": int(width),
            "SeedVR2 height": int(height),
            "SeedVR2 color": method_name(cc),
            "SeedVR2 color strength": int(strength),
            "SeedVR2 output": f"{size[0]}x{size[1]}",
        }
        if frames:
            params["SeedVR2 mode"] = "Native"
            return result, params
        if getattr(pp, "neo_video_frame", False):
            params["SeedVR2 mode"] = "Frame-by-frame"
        publish(p, pp, result, params, cc, strength, keep, self.suffix)


class RelayVSR(NeoImageSR):
    """Apply the selected RelayVSR model and its matching Flash decoder."""

    suffix = "-relayvsr"

    def title(self):
        """Return the RelayVSR panel title."""
        return "RelayVSR"

    def show(self, is_img2img):
        """Show the panel when Forge has at least one RelayVSR transformer."""
        from .relay_models import discover

        return scripts.AlwaysVisible if discover(shared.models_path) else None

    @staticmethod
    def choices(current=None):
        """List model scales, flag missing VAEs, and preserve a valid selection."""
        from .relay_models import discover

        pairs = discover(shared.models_path)
        options = []
        for name, (_, vae, factor) in pairs.items():
            status = "" if vae else " (missing Flash VAE)"
            options.append((f"{factor}× — {name}{status}", name))
        default = next((name for name, (_, vae, _) in pairs.items() if vae), next(iter(pairs), None))
        return {"choices": options, "value": current if current in pairs else default}

    def controls(self, extras=False):
        """Build the RelayVSR controls shared by generation and Extras tabs."""
        with gr.Row():
            model = gr.Dropdown(label="RelayVSR model and scale", **self.choices())
            refresh = ui_common.ToolButton(value=ui_common.refresh_symbol, tooltip="Refresh models and VAEs")
        refresh.click(lambda m: gr.update(**self.choices(m)), inputs=model, outputs=model, queue=False)
        with gr.Row():
            with gr.Column(min_width=260):
                seed = seed_control(extras)
                detail = gr.Slider(0, 1, value=1.0, step=0.01, label="Detail Strength")
            with gr.Column(min_width=230):
                cc, strength = color_controls()
        keep = gr.Checkbox(True, label="Save Original Image")
        return {"model": model, "seed": seed, "cc": cc, "keep": keep, "strength": strength, "detail": detail}

    def ui(self, *args, **kwargs):
        """Create the RelayVSR accordion and map its controls to infotext fields."""
        from .extras import RelayVSRExtras

        controls = self.generation_controls(RelayVSRExtras())
        self.infotext_fields = [
            (controls["enabled"], lambda d: "RelayVSR model" in d),
            (controls["model"], "RelayVSR model"),
            (controls["seed"], "RelayVSR seed"),
            (controls["detail"], lambda d: float(d.get("RelayVSR detail strength", 1.0))),
            (controls["cc"], lambda d: method_name(d.get("RelayVSR color", DEFAULT_METHOD))),
            (controls["strength"], lambda d: color_strength(d, "RelayVSR color")),
        ]
        return list(controls.values())

    def _upscale(
        self, p, pp, cache, model, seed, cc, keep, strength=DEFAULT_STRENGTH, detail=1.0
    ):
        """Upscale the composite with RelayVSR and publish the result with its settings."""
        from backend import memory_management as mm

        from .relay import restore
        from .relay_models import discover

        state = shared.state

        def report(i, total):
            """Update the Forge progress display for the current RelayVSR step."""
            state.textinfo = f"RelayVSR — {i}/{total}"
            if hasattr(pp, "neo_progress"):
                if temporal:
                    pp.neo_progress.relay(pp.neo_index, temporal[0], i)
                else:
                    pp.neo_progress.update("relay", pp.neo_index + i / total)
            else:
                state.sampling_steps, state.sampling_step = total, i

        check()
        pairs = model_choices(cache, discover, shared.models_path)
        if model not in pairs:
            raise ValueError("Select a RelayVSR model and refresh the list.")
        path, vae, factor = pairs[model]
        if vae is None:
            raise ValueError(f"Install relayvsr_flash_vae_x{factor}_fp32.safetensors under models/VAE.")
        if seed == -1:
            seed = secrets.randbits(32) if p is None else p.seeds[pp.index % p.batch_size]
        device = mm.get_torch_device()
        if device.type != "cuda":
            raise ValueError("RelayVSR requires CUDA.")
        prepare_device(mm, cache)
        detail = float(detail)
        temporal = getattr(pp, "neo_relay", None)
        if temporal:
            # Commit the next state only after this frame succeeds. Retrying
            # after an allocation failure must not advance noise or history.
            temporal = copy(temporal[0]), temporal[1]
        result = restore(
            pp.image, path, vae, factor, int(seed), device, check, report, detail,
            cache=cache, temporal=temporal,
        )
        check()
        params = {
            "RelayVSR model": model,
            "RelayVSR VAE": vae.name,
            "RelayVSR scale": factor,
            "RelayVSR seed": int(seed),
            "RelayVSR detail strength": detail,
            "RelayVSR color": method_name(cc),
            "RelayVSR color strength": int(strength),
            "RelayVSR output": f"{result.width}x{result.height}",
        }
        if getattr(pp, "neo_video_frame", False):
            params["RelayVSR mode"] = "Native" if temporal else "Frame-by-frame"
        if temporal:
            pp.neo_relay = temporal
            if cc in ("Wavelet", "AdaIN") and strength and hasattr(pp, "neo_relay_worker"):
                # Only CPU-local color methods can run alongside the next GPU pass.
                pp.neo_relay_result = pp.neo_relay_worker.submit(correct, pp.image, result, cc, strength)
                cc = "None"
        publish(p, pp, result, params, cc, strength, keep, self.suffix)
