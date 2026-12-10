"""Refresh the standalone Kaggle notebook from the tracked pipeline sources."""

import base64
import io
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ("__init__.py", "prepare.py", "train.py", "export.py", "config.json", "requirements-gpu.txt")


def build():
    package = io.BytesIO()
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            entry = zipfile.ZipInfo("kaggle/" + name)
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, (HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    payload = base64.b64encode(package.getvalue()).decode()
    cells = []

    def cell(kind, name, source):
        item = {"cell_type": kind, "metadata": {}, "id": name, "source": source.strip().splitlines(True)}
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    cell("markdown", "intro", """
# AI for Education · Qwen3.5-0.8B

Enable **GPU T4 ×2** and **Internet** in Kaggle, then use **Run All**. One visible T4
is used by this single-process LoRA run. T4 uses FP16, and GPUs supporting BF16 use BF16.
This notebook ships the pipeline for the pinned organizer checkout. For a team run set
`TEAM_REPO` and `TEAM_COMMIT` to the public team GitHub repository and exact commit.
    """)
    cell("code", "configuration", '''
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import venv

TEAM_REPO = ""
TEAM_COMMIT = ""
RUN_NAME = "qwen35-lora-r16-v01"
SMOKE = False
RESUME_CHECKPOINT = ""  # Path to mounted checkpoints/checkpoint-N with training.json at the run root
EXPORT_GGUF = True

WORK = Path("/kaggle/working")
SOURCE = Path("/tmp/ai-education-source")
TOOLS = Path("/tmp/ai-education-llama")
OUTPUT = WORK / (RUN_NAME + ("-smoke" if SMOKE else ""))

def run(*cmd, **options):
    options.setdefault("check", True)
    return subprocess.run([str(item) for item in cmd], **options)

if not WORK.is_dir():
    raise RuntimeError("Run this notebook on Kaggle")
print(sys.version, flush=True)
if shutil.which("nvidia-smi"):
    run("nvidia-smi", "-L")
else:
    probe = run(sys.executable, "-c", "import torch; print(torch.version.cuda); "
                "raise SystemExit(0 if torch.cuda.is_available() else 1)", check=False)
    if probe.returncode and not list(Path("/dev").glob("nvidia[0-9]*")):
        raise RuntimeError("GPU is absent. Select GPU T4 ×2 and verify Kaggle account GPU access.")
assert bool(TEAM_REPO) == bool(TEAM_COMMIT), "Set both team values, or leave both empty"
url = TEAM_REPO or "https://github.com/Pavlentiyys/ai-hackathon-example.git"
revision = TEAM_COMMIT or "47ee88cb827f179e6b2e645b6020c34e9a7ec295"
assert re.fullmatch(r"[0-9a-f]{40}", revision), "Use the full commit SHA"
if not SOURCE.exists():
    run("git", "clone", url, SOURCE)
origin = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=SOURCE, text=True).strip()
if origin != url:
    raise RuntimeError(f"Existing checkout belongs to {origin}. Restart the Kaggle session.")
run("git", "checkout", "--detach", revision, cwd=SOURCE)
    ''')
    cell("code", "bundle", f'''
# Fallback for the pinned upstream checkout. Team mode reads all code from the team commit.
if not TEAM_REPO:
    import base64
    import io
    import zipfile
    payload = {payload!r}
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as source_files:
        source_files.extractall(SOURCE)
    ''')
    cell("code", "environment", '''
ENV = Path("/tmp/ai-education-venv")
PYTHON = ENV / "bin/python"
if not PYTHON.exists():
    venv.EnvBuilder(with_pip=False).create(ENV)
probe = run(PYTHON, "-m", "pip", "--version", check=False, capture_output=True)
if probe.returncode:
    run(sys.executable, "-m", "pip", "--python", PYTHON, "install", "pip==25.3")
run(PYTHON, "-m", "pip", "install", "torch==2.8.0", "torchvision==0.23.0",
    "--index-url", "https://download.pytorch.org/whl/cu128")
run(PYTHON, "-m", "pip", "install", "-r", SOURCE / "kaggle/requirements-gpu.txt")
run(PYTHON, "-m", "pip", "check")
    ''')
    cell("code", "data-preparation", '''
PREPARED = Path("/tmp/ai-education-data")
run(PYTHON, "-m", "kaggle.prepare", "--train", SOURCE / "data/train.csv", "--out", PREPARED, cwd=SOURCE)
    ''')
    cell("code", "train", '''
import shutil

if (OUTPUT / "adapter").exists():
    raise FileExistsError(f"Choose a fresh RUN_NAME or reuse {OUTPUT} for export only")
OUTPUT.mkdir(parents=True, exist_ok=True)
shutil.copyfile(PREPARED / "audit.json", OUTPUT / "data-audit.json")
command = ["-m", "kaggle.train", "--data", PREPARED, "--out", OUTPUT]
if SMOKE:
    command += ["--smoke"]
if RESUME_CHECKPOINT:
    command += ["--resume", RESUME_CHECKPOINT]
run(PYTHON, *command, cwd=SOURCE, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
    ''')
    cell("code", "export", '''
if EXPORT_GGUF:
    command = ["-m", "kaggle.export", "--run", OUTPUT, "--cache", TOOLS]
    if SMOKE:
        command += ["--allow-smoke-export"]
    run(PYTHON, *command, cwd=SOURCE, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    print((OUTPUT / "gguf/manifest.json").read_text())
    ''')
    cell("markdown", "output", """
The output contains training metrics, optimizer checkpoints, the adapter and three
verified GGUF candidates. An export with `SMOKE=True` validates the pipeline only.
Evaluate the full-run GGUF candidates separately. Copy the selected artifact to
`models/model.gguf` for the official Docker benchmark and release.
    """)
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    (HERE / "qwen35_tutor.ipynb").write_text(
        json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n",
    )
