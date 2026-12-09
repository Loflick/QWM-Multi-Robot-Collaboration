"""Image encoder from random weights: the shared parts of a test outside PLAN.md (decision of Munish, 2026-12-08).

A small convolution network replaces the pretrained backbone and its PCA. It gives the same
output as Backbone.features, [B, G, G, 64], so the networks of src/lgt and every script of
scripts/ stay as they are. The network trains with the learner, on the two-pass path of
finetune.py.

The first weights come from a generator of their own. Its seed depends on the form and on the run
seed, so two robots never start from the same weights, and the first weights of the networks of
src/lgt stay those of the registered run of the same seed.

A robot can have a camera of its own (view "side"). The scene is flat, so the picture of a second
camera is an exact warp of the top-down picture. With the shared top-down camera, raw pixels
already relate the two robots by a rotation; with the side camera they do not.

A run record holds backbone = "scratch_<form>", view, and pca_sha256 = "scratch+<name of the run
directory>". The form is in the backbone name because lgt.align.check_pair refuses two forms with
one backbone name. Its purpose holds here: the two forms share no weights. They do share the
architecture; the "<run>_first" control of train_scratch.py measures what that alone hands over.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor, nn

from lgt.backbone import CHANNELS
from lgt.record import ROOT
from lgt.render import BACKGROUND, PIXELS
from lgt.sim import FORMS

DIR = ROOT / "explore" / "runs_scratch"      # every file of this test is below this folder
SHORT = "scratch"
NAME = "conv4_coord"                         # the name of the architecture below; change it with the architecture
WIDTHS = (32, 64, 128, 128)                  # four convolutions with stride 2: 224 -> 14 pixels
PIXEL_MEAN, PIXEL_STD = 0.5, 0.25
G = 4                                        # cells on one side, as both forms of the gate
# A camera: a turn around the arena centre in degrees, and a tilt. Tilt t shows the far edge of
# the arena (1 - t) / (1 + t) times as wide as the near edge. "top" is the camera of the gate.
VIEWS = {"top": None, "side": {"turn_deg": 90.0, "tilt": 0.6}}


def camera_grid(turn_deg: float, tilt: float, device: torch.device, pixels: int = PIXELS) -> Tensor:
    """The sampling grid [1, P, P, 2] of a camera: for each pixel, its place in the top-down picture."""
    if not 0.0 <= tilt < 1.0:
        raise ValueError(f"tilt must be in [0, 1), got {tilt}.")
    axis = (torch.arange(pixels, device=device) + 0.5) / pixels * 2 - 1
    v, u = torch.meshgrid(axis, axis, indexing="ij")
    near = 1.0 - tilt                                    # the near edge of the arena fills the picture width
    yr = v / (near - tilt * v)
    xr = u * (1 + tilt * yr) / near
    c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    return torch.stack((c * xr + s * yr, c * yr - s * xr), -1)[None]


class ConvEncoder(nn.Module):
    """Image [B, 3, P, P] in [0, 1] -> cells [B, G, G, 64].

    The image gets two position channels. Without them the pool to G x G cells removes the
    position of the box inside a cell. The output passes a LayerNorm without weights, so its
    size is that of the PCA features of the frozen runs.
    """

    def __init__(self, g: int) -> None:
        super().__init__()
        self.g = int(g)
        layers: list[nn.Module] = []
        for i, o in zip((5, *WIDTHS[:-1]), WIDTHS):
            layers += [nn.Conv2d(i, o, 3, stride=2, padding=1), nn.GroupNorm(8, o), nn.ReLU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(WIDTHS[-1], CHANNELS, 1)

    def forward(self, img: Tensor) -> Tensor:
        b, _, h, w = img.shape
        ys = torch.linspace(-1.0, 1.0, h, device=img.device, dtype=img.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        x = torch.cat(((img - PIXEL_MEAN) / PIXEL_STD, gx.expand(b, 1, h, w), gy.expand(b, 1, h, w)), 1)
        f = self.head(nn.functional.adaptive_avg_pool2d(self.body(x), self.g)).permute(0, 2, 3, 1)
        return nn.functional.layer_norm(f.float(), (CHANNELS,))


def short(form: str) -> str:
    return f"{SHORT}_{form}"


def init_seed(form: str, seed: int) -> int:
    return 1_000_003 * (FORMS.index(form) + 1) + int(seed)


class ScratchBackbone:
    """The members of Backbone and LiveBackbone that the trainer and the scripts use."""

    name = NAME

    def __init__(self, form: str, seed: int, g: int, device: str | torch.device, view: str = "top") -> None:
        if view not in VIEWS:
            raise ValueError(f"view must be one of {sorted(VIEWS)}, got {view!r}.")
        self.short, self.g, self.device, self.view = short(form), int(g), torch.device(device), view
        self.grid = None if VIEWS[view] is None else camera_grid(**VIEWS[view], device=self.device)
        with torch.random.fork_rng(devices=[]):          # the global stream stays where it is
            torch.manual_seed(init_seed(form, seed))
            self.model = ConvEncoder(self.g)
        self.model.to(self.device)

    def features_grad(self, img: Tensor) -> Tensor:
        """Images -> [B, G, G, 64] float32 with a gradient to the encoder weights."""
        img = img.to(self.device)
        if self.grid is not None:                        # outside the arena the camera sees the background
            grid = self.grid.expand(img.shape[0], -1, -1, -1)
            img = nn.functional.grid_sample(img - BACKGROUND, grid, align_corners=False) + BACKGROUND
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            return self.model(img)

    @torch.no_grad()
    def features(self, img: Tensor) -> Tensor:
        """Images -> [B, G, G, 64] float16, as Backbone.features."""
        return self.features_grad(img).half()


def record_hash(run_name: str) -> str:
    return f"{SHORT}+{run_name}"


def load_backbone_of(root: Path, record: dict, device: torch.device) -> ScratchBackbone:
    """The encoder of a run with the weights of its checkpoint. Replaces lgt.runs.load_backbone_of."""
    kind, plus, run_name = str(record["pca_sha256"]).partition("+")
    if record.get("backbone") != short(str(record.get("form"))) or kind != SHORT or not plus:
        raise RuntimeError(f"the record of {record.get('form')} {record.get('arm')} seed {record.get('seed')} is not "
                           "from a run with an encoder from random weights. Use the launcher of its own test.")
    path = Path(root) / run_name / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run {run_name} did not finish, or --root is wrong.")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "backbone" not in ck:
        raise RuntimeError(f"{path} holds no encoder weights. Train the run again with explore/train_scratch.py.")
    bb = ScratchBackbone(record["form"], record["seed"], record["g"], device, record["view"])
    bb.model.load_state_dict(ck["backbone"])
    return bb
