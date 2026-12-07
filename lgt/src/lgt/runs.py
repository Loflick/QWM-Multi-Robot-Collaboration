"""Names and files of a run. PLAN.md section 7.2.

A run directory is runs/<form>_<bb>_<arm>_s<seed>/. It holds best.pt (the networks and the run
record) and metrics.json.
"""
from __future__ import annotations

from pathlib import Path

import torch

from lgt import backbone as B
from lgt.nets import Nets
from lgt.record import read_json


def chosen(root: Path, form: str, override: str | None = None) -> tuple[str, int]:
    """The backbone and G of a form from runs/step0/choice.json, or of `override` from its report."""
    if override is None:
        c = read_json(root / "step0" / "choice.json")
        if form not in c:
            raise KeyError(f"{root / 'step0' / 'choice.json'} has no entry for form {form!r}.")
        return c[form]["backbone"], int(c[form]["g"])
    short = B.short_name(override)
    rep = read_json(root / "step0" / f"{form}_{short}.json")
    good = sorted(int(g) for g, r in rep["grids"].items() if r["pass"])
    if not good:
        raise RuntimeError(f"backbone {short} has no G that passes step 0 for form {form}; it cannot be used.")
    return short, good[0]


def run_dir(root: Path, form: str, short: str, arm: str, seed: int, tag: str = "") -> Path:
    return root / f"{tag}{form}_{short}_{arm}_s{seed}"


def offline_path(root: Path, form: str, short: str, seed: int) -> Path:
    return root / "offline" / f"{form}_{short}_s{seed}.pt"


def load_run(path: str | Path, device: torch.device) -> tuple[Nets, dict]:
    """The networks of the saved checkpoint, frozen, and the run record."""
    path = Path(path) / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. The run did not finish, or the path is wrong.")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    nets = Nets(ck["record"]["g"]).to(device)
    nets.load_state_dict(ck["nets"])
    return nets.eval().requires_grad_(False), ck["record"]


def load_backbone_of(root: Path, record: dict, device: torch.device) -> B.Backbone:
    """The backbone of a run, with a check that the PCA file is the one the run trained on."""
    bb = B.load(root, record["backbone"], record["g"], device)
    if bb.hash != record["pca_sha256"]:
        raise RuntimeError(f"the PCA file of {record['backbone']} G={record['g']} has hash {bb.hash}, "
                           f"the run trained on {record['pca_sha256']}. Step 0 ran again after the run; "
                           "train the run again or restore the PCA file.")
    return bb
