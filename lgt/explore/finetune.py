"""Unfrozen backbone: the shared parts of a test outside PLAN.md (decision of Munish, 2026-12-08).

The frozen runs store features. A backbone that trains makes a stored feature wrong after the
next gradient step. So these runs store the scene state of each row (box pose and robot
position), and the learner renders and encodes each sampled row again with the live weights.

LiveBackbone uses bfloat16 on both paths. float16 needs gradient scaling, and the learner of
src/lgt does its own backward call. bfloat16 has the exponent range of float32 and needs none.

A run record holds pca_sha256 = "<hash of the PCA file>+<name of the run directory>". The suffix
makes the record of each run different, so scripts/pairs.py and scripts/swap.py never share one
Backbone object between two runs that have different weights.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor

from lgt import backbone as B
from lgt.buffer import Buffer
from lgt.record import ROOT
from lgt.render import render
from lgt.sim import SimConfig
from lgt.task import CHUNK, Collector

DIR = ROOT / "explore" / "runs_ft"       # every file of this test is below this folder
SCENE = 5                                # box x, y, angle, robot x, y
SCENE_KEYS = ("feat", "goal", "next_feat", "boot_feat")


def scene_of(box: Tensor, robot: Tensor) -> Tensor:
    return torch.cat((box, robot), -1)


class LiveBackbone(B.Backbone):
    """A Backbone whose weights train. `features` is the acting path, `features_grad` the learner path."""

    def tokens(self, img: Tensor, grad: bool = False) -> Tensor:
        x = (img.to(self.device) - self.mean) / self.std
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16,
                                                          enabled=self.device.type == "cuda"):
            f = self.model.forward_features(x)
        if f.dim() != 3:
            raise ValueError(f"{self.name} is not a transformer; this test supports token sequences only.")
        f = f.float()[:, self.prefix:]
        side = math.isqrt(f.shape[1])
        if side * side != f.shape[1]:
            raise ValueError(f"{f.shape[1]} patch tokens of {self.name} do not form a square grid.")
        return f.reshape(f.shape[0], side, side, f.shape[-1])

    def features_grad(self, img: Tensor) -> Tensor:
        """Images -> [B, G, G, 64] float32 with a gradient to the backbone weights."""
        f = self.tokens(img, grad=True).permute(0, 3, 1, 2)
        f = torch.nn.functional.adaptive_avg_pool2d(f, self.g).permute(0, 2, 3, 1)
        return (f - self.pca["mean"]) @ self.pca["basis"] / self.pca["scale"]


def load_live(root: Path, short: str, g: int, device: torch.device) -> LiveBackbone:
    path = B.pca_path(root, short, g)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Start the script through explore/run_finetuned.py or "
                                "explore/train_finetune.py; they link the step 0 files of the gate.")
    return LiveBackbone(short, g, torch.load(path, map_location="cpu"), device)


def encode(bb: LiveBackbone, scenes: Tensor, form: str, cfg: SimConfig, grad: bool) -> Tensor:
    """Scenes [N, 5] -> features [N, G, G, 64] float32 of the live weights, in chunks."""
    out = []
    for i in range(0, scenes.shape[0], CHUNK):
        s = scenes[i:i + CHUNK].to(bb.device)
        img = render(s[:, :3], s[:, 3:], form, cfg)
        out.append(bb.features_grad(img) if grad else bb.features(img).float())
    return torch.cat(out)


def encode_batches(bb: LiveBackbone, off: dict[str, Tensor], on: dict[str, Tensor], form: str, cfg: SimConfig,
                   grad: bool) -> None:
    """Replace the scene entries of an offline and an online batch by features, in place.

    With `grad`, the observation and the goal carry a gradient to the backbone. The next
    observation and the bootstrap observation are targets and never carry one.
    """
    n_off, n = off["feat"].shape[0], off["feat"].shape[0] + on["feat"].shape[0]
    with_grad = encode(bb, torch.cat((off["feat"], on["feat"], off["goal"], on["goal"])), form, cfg, grad=grad)
    targets = encode(bb, torch.cat((off["next_feat"], on["next_feat"], off["boot_feat"], on["boot_feat"])), form, cfg,
                     grad=False)
    for batch, rows in ((off, slice(0, n_off)), (on, slice(n_off, n))):
        batch["feat"], batch["goal"] = with_grad[:n][rows], with_grad[n:][rows]
        batch["next_feat"], batch["boot_feat"] = targets[:n][rows], targets[n:][rows]


class SceneBuffer(Buffer):
    """A Buffer whose `feat` and `goal` rows hold the scene state [5], not features.

    Buffer never reads the shape of a row, so add, sample, windows, save, and load work as they
    are. The buffer stays in host memory: a row has 20 bytes.
    """

    def __init__(self, ticks: int, envs: int, g: int, device: str | torch.device = "cpu", **kw) -> None:
        super().__init__(ticks, envs, 1, "cpu", **kw)        # G = 1: the feature tensors of Buffer are replaced below
        self.g = int(g)
        self.feat = torch.zeros(self.T, self.E, SCENE)
        self.goal = torch.zeros(self.C, SCENE)


class SceneCollector(Collector):
    """Collector that writes the scene state of each row. The policy gets the scene state too."""

    @torch.no_grad()
    def tick(self, policy, on_reset=None) -> None:
        task = self.task
        scene, prop = scene_of(task.sim.box, task.sim.robot), task.proprio()
        action = policy(scene, prop).clamp(-1.0, 1.0)
        reward, term, trunc = task.step(action)
        live = ~self.ended
        self.buf.add(scene, prop, action, reward, term, trunc, live, self.fresh,
                     scene_of(task.goal_box, task.goal_robot))
        was_ended = self.ended
        self.ended = (term | trunc) & live
        self.fresh = was_ended
        self.episodes += int(self.ended.sum())
        self.successes += int((term & live).sum())
        if bool(was_ended.any()):
            task.reset(was_ended)
            if on_reset is not None:
                on_reset(was_ended)


def record_hash(pca_hash: str, run_name: str) -> str:
    return f"{pca_hash}+{run_name}"


def load_backbone_of(root: Path, record: dict, device: torch.device) -> LiveBackbone:
    """The backbone of a run with the weights of its checkpoint. Replaces lgt.runs.load_backbone_of."""
    pca_hash, plus, run_name = str(record["pca_sha256"]).partition("+")
    if not plus:
        raise RuntimeError(f"the record of {record.get('form')} {record.get('arm')} seed {record.get('seed')} is not "
                           "from a run with an unfrozen backbone. Use the scripts of scripts/ for a frozen run.")
    bb = load_live(root, record["backbone"], record["g"], device)
    if bb.hash != pca_hash:
        raise RuntimeError(f"the PCA file of {record['backbone']} G={record['g']} has hash {bb.hash}, run {run_name} "
                           f"trained on {pca_hash}. Restore the PCA file of step 0.")
    path = Path(root) / run_name / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run {run_name} did not finish, or --root is wrong.")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "backbone" not in ck:
        raise RuntimeError(f"{path} holds no backbone weights. Train the run again with explore/train_finetune.py.")
    bb.model.load_state_dict(ck["backbone"])
    return bb
