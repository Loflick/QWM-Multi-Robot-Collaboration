"""The brain: one picture, the words, and the state of the body in; one command for the next 0.2 s out.

It is Qwen3.5-0.8B with a small output layer, and it writes no text. A command is in the frame of the body, so the same
picture gives the same command at each place of the room.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from words import GAITS, Act

SIZE, PATCH, MERGE = 320, 16, 2
PICTURE = "<|vision_start|>" + "<|image_pad|>" * (SIZE // PATCH // MERGE) ** 2 + "<|vision_end|>"
STATE = "<|fim_pad|>"                    # the numbers of the body take the place of this token
NAMES = list(GAITS)
STATES, OUTPUTS = 11, len(NAMES) + 8     # gait, hand or no hand, move 2, face 2, hand 3


@dataclass(frozen=True)
class Look:
    """What the brain gets for one command."""
    picture: np.ndarray                  # SIZE x SIZE x 3, uint8
    text: str
    state: np.ndarray


def turn(v, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def numbers(act: Act, here: np.ndarray, yaw: float) -> np.ndarray:
    """A command in the frame of the body: gait (one of 4), hand up, move, face, hand."""
    hand = np.zeros(3) if act.hand is None else np.array([*turn(np.array(act.hand[:2]) - here, -yaw), act.hand[2] - 0.9])
    gait = [float(act.gait == n) for n in NAMES]
    return np.concatenate([gait, [act.hand is not None], turn(act.move, -yaw), turn(act.face, -yaw), hand]).astype(np.float32)


def command(out: np.ndarray, here: np.ndarray, yaw: float) -> Act:
    """The opposite of `numbers`, for the output of the brain."""
    n = len(NAMES)
    unit = lambda v: tuple(turn(v / max(np.linalg.norm(v), 1e-6), yaw)) if np.linalg.norm(v) > 1e-6 else (np.cos(yaw), np.sin(yaw))
    gait, hand = NAMES[int(np.argmax(out[:n]))], None
    if out[n] > 0:
        hand = (*(turn(out[n + 5:n + 7], yaw) + here), float(out[n + 7] + 0.9))
    return Act(gait, unit(out[n + 1:n + 3]) if gait in ("step", "walk") else (0.0, 0.0), unit(out[n + 3:n + 5]), hand)


class Patches(torch.nn.Module):
    """The first picture layer as a matrix product. The 3D convolution of torch 2.9 needs 1.6 s for it in bfloat16.

    The result is the same, because each patch has exactly the size of the kernel.
    """

    def __init__(self, conv: torch.nn.Conv3d):
        super().__init__()
        self.weight, self.bias = torch.nn.Parameter(conv.weight.data.flatten(1)), conv.bias

    def forward(self, pixels):
        return torch.nn.functional.linear(pixels.to(self.weight.dtype), self.weight, self.bias)


class Brain(torch.nn.Module):
    def __init__(self, folder: Path):
        super().__init__()
        self.words = AutoTokenizer.from_pretrained(folder, padding_side="left")
        self.body = AutoModelForImageTextToText.from_pretrained(folder, dtype=torch.float32, attn_implementation="sdpa").model
        self.body.visual.patch_embed = Patches(self.body.visual.patch_embed.proj)
        width = self.body.config.text_config.hidden_size
        self.state = torch.nn.Sequential(torch.nn.Linear(STATES, width), torch.nn.GELU(), torch.nn.Linear(width, width))
        self.size = self.body.get_input_embeddings().weight.std().item()  # of the numbers of a word, so that the state does not drown them
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(width), torch.nn.Linear(width, OUTPUTS))
        self.slot, self.image = (self.words.convert_tokens_to_ids(t) for t in (STATE, "<|image_pad|>"))

    def forward(self, pictures: torch.Tensor, texts: list[str], states: torch.Tensor) -> torch.Tensor:
        """`pictures` is uint8, batch x 3 x SIZE x SIZE. Return batch x OUTPUTS."""
        device, n = pictures.device, SIZE // PATCH
        x = pictures.float() / 127.5 - 1
        # The order of the model: blocks of 2 x 2 patches, and each picture two times (it expects two moments).
        x = x.reshape(-1, 3, n // MERGE, MERGE, PATCH, n // MERGE, MERGE, PATCH).permute(0, 2, 5, 3, 6, 1, 4, 7)
        x = x.reshape(-1, 3, 1, PATCH, PATCH).expand(-1, -1, 2, -1, -1).flatten(1)
        t = self.words([PICTURE + text + STATE for text in texts], return_tensors="pt", padding=True).to(device)
        feeling = self.size * torch.nn.functional.layer_norm(self.state(states), (self.head[1].in_features,))
        hook = self.body.get_input_embeddings().register_forward_hook(
            lambda _, inputs, out: out.masked_scatter((inputs[0] == self.slot)[..., None], feeling.to(out.dtype)))
        try:
            hidden = self.body(input_ids=t["input_ids"], attention_mask=t["attention_mask"], pixel_values=x,
                               mm_token_type_ids=(t["input_ids"] == self.image).long(),
                               image_grid_thw=torch.tensor([[1, n, n]] * len(texts), device=device), use_cache=False)
        finally:
            hook.remove()
        return self.head(hidden.last_hidden_state[:, -1].float())


def loss(out: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Distance to the command of the teacher, for each sample. A direction or a hand that the command does not use is free."""
    n = len(NAMES)
    gait = torch.nn.functional.cross_entropy(out[:, :n], goal[:, :n].argmax(1), reduction="none")
    up = torch.nn.functional.binary_cross_entropy_with_logits(out[:, n], goal[:, n], reduction="none")
    far = torch.nn.functional.smooth_l1_loss(out[:, n + 1:], goal[:, n + 1:], reduction="none", beta=0.02)
    moves = goal[:, n + 1:n + 3].abs().sum(1) > 0
    return gait + up + moves * far[:, :2].sum(1) + far[:, 2:4].sum(1) + 10 * goal[:, n] * far[:, 4:].sum(1)
