# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Install pinned inference dependencies when Forge loads extensions."""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REVISION = "f7362118d67db1045f4374428a0f5c814c7d0b7a"
URL = "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git"
TARGET = Path(__file__).resolve().parent / "neo_imagesr" / "seed_runtime"


def install():
    """Stage runtime files from a fixed revision before making them available to Forge."""
    if importlib.util.find_spec("rotary_embedding_torch") is None:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "rotary-embedding-torch==0.9.2"], check=True
        )
    if (TARGET / "pos_emb.pt").is_file() and (TARGET / "src/models/dit_7b/nadit.py").is_file():
        return
    if TARGET.exists():
        raise RuntimeError("Incomplete SeedVR2 runtime. Rename neo_imagesr/seed_runtime and restart Forge.")

    git = os.environ.get("GIT") or "git"
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as temp:
        repo = Path(temp) / "source"
        stage = Path(temp) / "runtime"
        subprocess.run([git, "init", "-q", str(repo)], check=True)
        subprocess.run([git, "fetch", "--depth=1", URL, REVISION], cwd=repo, check=True)
        subprocess.run([git, "checkout", REVISION, "--", "src", "LICENSE", "pos_emb.pt"], cwd=repo, check=True)
        stage.mkdir()
        shutil.copytree(repo / "src", stage / "src")
        for file in ("LICENSE", "pos_emb.pt"):
            shutil.copy2(repo / file, stage / file)
        stage.rename(TARGET)


VSR_URL = "https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR.git"
VSR_REVISION = "a5ab693585df5d53686057f3edf5aae8bcbe66a1"
VSR_TARGET = TARGET.with_name("kvsr_runtime")
VSR_NOTICES = Path(__file__).resolve().parent / "licenses" / "KandinskyVSR"
VSR_HEADER = f"# Adapted for Forge Neo from {VSR_URL} at {VSR_REVISION}"


def install_vsr_notices(runtime):
    """Include the pinned upstream notices even when upgrading an existing runtime offline."""
    for name in ("NOTICE", "LICENSE-MIT"):
        if not (runtime / name).is_file():
            shutil.copy2(VSR_NOTICES / name, runtime / name)


def stage_vsr(source, stage):
    """Adapt only the pinned numerical modules. Forge owns loading, UI and scheduling."""
    package = source / "kandinsky_sr"
    (stage / "video").mkdir(parents=True)
    (stage / "__init__.py").touch()
    (stage / "video/__init__.py").touch()
    shutil.copy2(source / "LICENSE", stage)
    install_vsr_notices(stage)
    shutil.copytree(package / "kernels", stage / "kernels")
    for name in ("model", "kvae", "latent_upscaler", "sampler", "nabla", "pipeline"):
        code = (package / "video" / (name + ".py")).read_text(encoding="utf-8")
        if name == "pipeline":
            code = code[:code.index("class Card:")] + code[code.index("def blend_latents"):code.index("def stitch(")]
        elif name == "latent_upscaler":
            code = code[:code.index("class LatentUpscaler:")]
        elif name == "kvae":
            code = code[:code.index("class KVAE:")]
            code = code.replace("comfy.ops.cast_bias_weight", "cast_bias_weight")
        elif name == "model":
            code = code.replace("self.comfy_attention = ComfyAttention()", "self.comfy_attention = None")
            code = code.replace("comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, block, dtype)",
                                'transformer_options["check"]()')
        elif name == "sampler":
            code = code.replace("comfy.model_management.throw_exception_if_processing_interrupted()",
                                'transformer_options["check"]()')
        code = code.replace("ops = comfy.ops.disable_weight_init", "ops = nn")
        code = code.replace("comfy.ops.cast_to_input(self.gamma, x)", "self.gamma.to(x)")
        code = code.replace("comfy.model_management.cast_to(", "cast_to(")
        lines = [line for line in code.splitlines() if not line.lstrip().startswith(
            ("import comfy.", "from comfy.", "comfy.model_prefetch.", "prefetch_queue =", "comfy.ops.uncast_bias_weight"))]
        header = VSR_HEADER + ". See ../NOTICE for licenses.\n"
        if name in ("model", "kvae"):
            header += "from ...kvsr import apply_rope1, cast_to, cast_bias_weight, dense_attention\n"
        text = header + "\n".join(lines) + "\n"
        compile(text, name, "exec")
        (stage / "video" / (name + ".py")).write_text(text, encoding="utf-8")
    (stage / "revision").write_text(VSR_REVISION)


def install_vsr():
    """Fetch the pinned Kandinsky VSR source and atomically install its adapted runtime."""
    marker = VSR_TARGET / "revision"
    if marker.is_file() and marker.read_text() == VSR_REVISION:
        install_vsr_notices(VSR_TARGET)
        return
    if VSR_TARGET.exists():
        raise RuntimeError("Rename neo_imagesr/kvsr_runtime and restart Forge to refresh the Kandinsky VSR runtime.")
    git = os.environ.get("GIT") or "git"
    with tempfile.TemporaryDirectory(dir=VSR_TARGET.parent) as temp:
        repo = Path(temp) / "source"
        stage = Path(temp) / "runtime"
        subprocess.run([git, "init", "-q", str(repo)], check=True)
        subprocess.run([git, "fetch", "--depth=1", VSR_URL, VSR_REVISION], cwd=repo, check=True)
        subprocess.run([git, "checkout", VSR_REVISION, "--", "kandinsky_sr", "LICENSE"], cwd=repo, check=True)
        stage_vsr(repo, stage)
        stage.rename(VSR_TARGET)


if __name__ == "__main__":
    install()
    install_vsr()
