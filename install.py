"""Install the pinned SeedVR2 inference dependency when Forge loads extensions."""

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


if __name__ == "__main__":
    install()
