"""Shared helpers for the scripts: the device, the run record, JSON output, and exit codes.

Exit codes of every script: 0 = it ran and its pass rule holds; 2 = it ran and its pass rule
fails; any other value = it did not finish.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch

from lgt.lock import check_environment
from lgt.sim import SimConfig

RULE_FAILED = 2
ROOT = Path(__file__).resolve().parents[2]          # the folder lgt/


def pick_device(smoke: bool) -> torch.device:
    """Smoke mode runs on CPU. A full run needs the GPU and stops without one."""
    if smoke:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device is visible. A full run needs the GPU; use --smoke for a CPU check.")
    return torch.device("cuda")


def root_dir(root: str, smoke: bool) -> Path:
    """Smoke mode writes below runs/smoke, so it never touches the files of a full run."""
    return Path(root) / "smoke" if smoke else Path(root)


def source_record() -> dict:
    """The git commit and a hash of each code file, because the tree can hold uncommitted files."""
    def git(*args: str) -> str:
        return subprocess.run(("git", *args), cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()

    files = {}
    for path in sorted([*ROOT.glob("src/lgt/*.py"), *ROOT.glob("scripts/*.py")]):
        files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", ".")), "files": files}


def base_record(cfg: SimConfig) -> dict:
    return {"env": check_environment(), "source": source_record(), "sim": asdict(cfg)}


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)                                    # a reader never sees half a file


def read_json(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run the step that writes it first.")
    return json.loads(path.read_text())


def save(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    torch.save(data, tmp)
    tmp.replace(path)


def same_lock(a: dict, b: dict, what: str) -> None:
    """Stop when two run records come from different package versions. PLAN.md section 7.2."""
    keys = ("python", "torch", "torchvision", "timm", "numpy", "cuda_build")
    diff = [f"{k}: {a['env'].get(k)} against {b['env'].get(k)}" for k in keys if a["env"].get(k) != b["env"].get(k)]
    if diff:
        raise RuntimeError(f"{what}: the two records come from different environments ({'; '.join(diff)}). "
                           "Runs from different locks do not go into one table.")
    if a["sim"] != b["sim"]:
        diff = [f"{k}: {a['sim'][k]} against {b['sim'][k]}" for k in a["sim"] if a["sim"][k] != b["sim"].get(k)]
        raise RuntimeError(f"{what}: the two records have a different SimConfig ({'; '.join(diff)}).")
