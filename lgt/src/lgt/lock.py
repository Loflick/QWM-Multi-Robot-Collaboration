"""Version and weight checks. Every script calls check_environment() first and loads a backbone
only through load_backbone(). A mismatch stops the script; it never falls back.

The pins live in two files: pyproject.toml (packages, with uv.lock for the full tree) and
backbones.lock.json (the hub revision and the SHA-256 of each weight file).
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

BACKBONE_LOCK = Path(__file__).with_name("backbones.lock.json")
PYTHON = (3, 13)
PIXELS = 224


def pins() -> dict[str, str]:
    """Exact pins of the direct dependencies, read from the installed project metadata."""
    out = {}
    for req in metadata.requires("lgt") or []:
        name, sep, version = req.partition("==")
        if not sep:
            raise RuntimeError(f"dependency {req!r} has no exact pin; fix pyproject.toml and lock again.")
        out[name.strip()] = version.split(";")[0].strip()
    return out


def check_environment() -> dict:
    """Stop when an installed version differs from its pin. Return the record for a run."""
    if sys.version_info[:2] != PYTHON:
        raise RuntimeError(f"Python {PYTHON[0]}.{PYTHON[1]} is required, this is {platform.python_version()}. "
                           "Run the script with `uv run`.")
    wrong = []
    record = {"python": platform.python_version(), "platform": platform.platform()}
    for name, want in pins().items():
        have = metadata.version(name)
        record[name] = have
        if have.split("+")[0] != want:      # "2.9.0+cu128" on Windows is the pinned 2.9.0
            wrong.append(f"{name}: installed {have}, pinned {want}")
    if wrong:
        raise RuntimeError("the environment does not match pyproject.toml: " + "; ".join(wrong)
                           + ". Run `uv sync --locked` in lgt/ and start again.")
    import torch

    record["torch_build"] = torch.__version__
    record["cuda_build"] = torch.version.cuda
    record["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        record["gpu"] = torch.cuda.get_device_name(0)
        record["cudnn"] = torch.backends.cudnn.version()
    return record


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_backbone(name: str):
    """Download the pinned revision, verify the weight file, and return the frozen timm model."""
    import timm
    from huggingface_hub import hf_hub_download

    table = json.loads(BACKBONE_LOCK.read_text())
    if name not in table:
        raise ValueError(f"backbone {name!r} is not in {BACKBONE_LOCK.name}; known: {sorted(table)}.")
    entry = table[name]
    path = hf_hub_download(entry["repo"], entry["file"], revision=entry["revision"])
    digest = _sha256(path)
    if digest != entry["sha256"]:
        raise RuntimeError(f"weights of {name} have SHA-256 {digest}, the lock has {entry['sha256']}. "
                           "Delete the file from the hub cache and download it again. Do not continue.")
    # DINOv2 in timm defaults to 518 pixels. Every other backbone here is built for 224.
    extra = {"img_size": PIXELS} if "dinov2" in name else {}
    model = timm.create_model(name, pretrained=True, num_classes=0,
                              pretrained_cfg_overlay={"file": path}, **extra)
    return model.eval().requires_grad_(False)
