"""Unfrozen backbone: the shared parts of a test outside PLAN.md (decision of Munish, 2026-12-08).

The frozen runs store features. A backbone that trains makes a stored feature wrong after the
next gradient step. So these runs store the scene state of each row (box pose and robot
position), and the learner renders and encodes each sampled row again with the live weights.

The networks see the feature path of the gate on every row: Backbone.features, float16 autocast.
So one update has two passes. Pass 1 encodes the rows without a gradient, the learner of src/lgt
does its own backward call, and the gradient of the loss stops at the features. Pass 2 encodes the
same rows again with a gradient and sends that feature gradient into the backbone, with the
gradient scaling that float16 needs. The backbone weights are the same in both passes.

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
GRAD_CHUNK = 128                         # images in one backward call of the backbone; bounds the memory


def scene_of(box: Tensor, robot: Tensor) -> Tensor:
    return torch.cat((box, robot), -1)


class LiveBackbone(B.Backbone):
    """A Backbone whose weights train. `features` of the base class is the path of every forward use."""

    def features_grad(self, img: Tensor) -> Tensor:
        """Images -> [B, G, G, 64] float32 with a gradient to the backbone weights. The same
        function as Backbone.features, without its last cast to float16."""
        x = (img.to(self.device) - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            f = self.model.forward_features(x)
        if f.dim() != 3:
            raise ValueError(f"{self.name} is not a transformer; this test supports token sequences only.")
        f = f.float()[:, self.prefix:]
        side = math.isqrt(f.shape[1])
        if side * side != f.shape[1]:
            raise ValueError(f"{f.shape[1]} patch tokens of {self.name} do not form a square grid.")
        f = f.reshape(f.shape[0], side, side, f.shape[-1]).permute(0, 3, 1, 2)
        f = torch.nn.functional.adaptive_avg_pool2d(f, self.g).permute(0, 2, 3, 1)
        return (f - self.pca["mean"]) @ self.pca["basis"] / self.pca["scale"]


def load_live(root: Path, short: str, g: int, device: torch.device) -> LiveBackbone:
    path = B.pca_path(root, short, g)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Start the script through explore/run_finetuned.py or "
                                "explore/train_finetune.py; they link the step 0 files of the gate.")
    return LiveBackbone(short, g, torch.load(path, map_location="cpu"), device)


def images(bb: LiveBackbone, scenes: Tensor, form: str, cfg: SimConfig) -> Tensor:
    s = scenes.to(bb.device)
    return render(s[:, :3], s[:, 3:], form, cfg)


def encode(bb: LiveBackbone, scenes: Tensor, form: str, cfg: SimConfig) -> Tensor:
    """Scenes [N, 5] -> features [N, G, G, 64] of the live weights, no gradient, in chunks. The
    values are float16 values in a float32 tensor, as the networks of the gate see them."""
    return torch.cat([bb.features(images(bb, scenes[i:i + CHUNK], form, cfg)).float()
                      for i in range(0, scenes.shape[0], CHUNK)])


def encode_batches(bb: LiveBackbone, off: dict[str, Tensor], on: dict[str, Tensor], form: str, cfg: SimConfig,
                   grad: bool) -> tuple[Tensor, Tensor] | None:
    """Pass 1. Replace the scene entries of an offline and an online batch by features, in place.

    With `grad`, the features of the observation and of the goal are views of one leaf tensor.
    The backward call of the learner leaves the gradient of the loss there. The function returns
    (scenes, leaf) for backbone_step. The next observation and the bootstrap observation are
    targets and never carry a gradient.
    """
    n_off, n = off["feat"].shape[0], off["feat"].shape[0] + on["feat"].shape[0]
    scenes = torch.cat((off["feat"], on["feat"], off["goal"], on["goal"]))
    leaf = encode(bb, scenes, form, cfg).requires_grad_(grad)
    targets = encode(bb, torch.cat((off["next_feat"], on["next_feat"], off["boot_feat"], on["boot_feat"])), form, cfg)
    for batch, rows in ((off, slice(0, n_off)), (on, slice(n_off, n))):
        batch["feat"], batch["goal"] = leaf[:n][rows], leaf[n:][rows]
        batch["next_feat"], batch["boot_feat"] = targets[:n][rows], targets[n:][rows]
    return (scenes, leaf) if grad else None


def backbone_step(bb: LiveBackbone, scenes: Tensor, leaf: Tensor, form: str, cfg: SimConfig,
                  opt: torch.optim.Optimizer, scaler: torch.amp.GradScaler) -> None:
    """Pass 2. One optimizer step of the backbone with the feature gradient that pass 1 left in `leaf`.

    The sum of features times their gradient has the gradient of the loss with respect to the
    weights. The scaler skips the step when a gradient is not finite.
    """
    if leaf.grad is None:
        raise RuntimeError("the features hold no gradient; call the update of the learner before backbone_step.")
    opt.zero_grad(set_to_none=True)
    for i in range(0, scenes.shape[0], GRAD_CHUNK):
        feat = bb.features_grad(images(bb, scenes[i:i + GRAD_CHUNK], form, cfg))
        scaler.scale((feat * leaf.grad[i:i + GRAD_CHUNK]).sum()).backward()
    scaler.step(opt)
    scaler.update()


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
