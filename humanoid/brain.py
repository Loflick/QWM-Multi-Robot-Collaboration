"""The brain: one picture, the words, and the state of the body in; one command for the next 0.2 s out.

It is Qwen3.5-0.8B with a small output layer, and it writes no text. A command is in the frame of the body, so the same
picture gives the same command at each place of the room.
"""
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from words import Act, SURE

HIGH, WIDE, PATCH, MERGE = 384, 320, 16, 2  # the picture of `routine.Eyes`
PICTURE = "<|vision_start|>" + "<|image_pad|>" * ((HIGH // PATCH // MERGE) * (WIDE // PATCH // MERGE)) + "<|vision_end|>"
STATE = "<|fim_pad|>"                    # the numbers of the body take the place of this token
STATES, OUTPUTS = 11, 10                 # low, hand or no hand, place 2, face 2, hand 3, press
REACH = 1.0                              # metres: a place farther than this gives only its direction


def turn(v, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def numbers(act: Act, here: np.ndarray, yaw: float) -> np.ndarray:
    """A command in the frame of the body: low, hand up, place, face, hand, press. No place is the place of the body."""
    place = np.zeros(2) if act.place is None else turn(np.array(act.place) - here, -yaw)
    place = place * min(1.0, REACH / max(np.linalg.norm(place), 1e-6))
    hand = np.zeros(3) if act.hand is None else np.array([*turn(np.array(act.hand[:2]) - here, -yaw), act.hand[2] - 0.9])
    return np.concatenate([[act.low, act.hand is not None], place, turn(act.face, -yaw), hand, [act.press]]).astype(np.float32)


def command(out: np.ndarray, here: np.ndarray, yaw: float) -> Act:
    """The opposite of `numbers`, for the output of the brain."""
    face = out[4:6] / np.linalg.norm(out[4:6]) if np.linalg.norm(out[4:6]) > 1e-6 else np.array([1.0, 0.0])
    hand = (*(turn(out[6:8], yaw) + here), float(out[8] + 0.9)) if out[1] > 0 else None
    return Act(tuple(turn(out[2:4], yaw) + here), bool(out[0] > 0), tuple(turn(face, yaw)), hand, bool(hand and out[9] > SURE))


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
        """`pictures` is uint8, batch x 3 x HIGH x WIDE. Return batch x OUTPUTS."""
        if pictures.shape[1:] != (3, HIGH, WIDE):
            raise ValueError(f"the brain needs pictures of 3 x {HIGH} x {WIDE}, not of {tuple(pictures.shape[1:])}")
        device, rows, cols = pictures.device, HIGH // PATCH, WIDE // PATCH
        x = pictures.float() / 127.5 - 1
        # The order of the model: blocks of 2 x 2 patches, and each picture two times (it expects two moments).
        x = x.reshape(-1, 3, rows // MERGE, MERGE, PATCH, cols // MERGE, MERGE, PATCH).permute(0, 2, 5, 3, 6, 1, 4, 7)
        x = x.reshape(-1, 3, 1, PATCH, PATCH).expand(-1, -1, 2, -1, -1).flatten(1)
        t = self.words([PICTURE + text + STATE for text in texts], return_tensors="pt", padding=True).to(device)
        feeling = self.size * torch.nn.functional.layer_norm(self.state(states), (self.head[1].in_features,))
        hook = self.body.get_input_embeddings().register_forward_hook(
            lambda _, inputs, out: out.masked_scatter((inputs[0] == self.slot)[..., None], feeling.to(out.dtype)))
        try:
            hidden = self.body(input_ids=t["input_ids"], attention_mask=t["attention_mask"], pixel_values=x,
                               mm_token_type_ids=(t["input_ids"] == self.image).long(),
                               image_grid_thw=torch.tensor([[1, rows, cols]] * len(texts), device=device), use_cache=False)
        finally:
            hook.remove()
        return self.head(hidden.last_hidden_state[:, -1].float())


def loss(out: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Distance to the command of the teacher, for each sample. A hand that the command does not use is free.

    The place and the heading have a squared error. Its best answer is the mean, so a brain that is not sure names a
    place between here and there, and the robot moves. With an absolute error it names the place and the heading of the
    body, and the robot stands for ever.
    """
    yes = [0, 1, 9]
    flags = torch.nn.functional.binary_cross_entropy_with_logits(out[:, yes], goal[:, yes], reduction="none").sum(1)
    place = torch.nn.functional.mse_loss(out[:, 2:4], goal[:, 2:4], reduction="none").sum(1)
    face = torch.nn.functional.mse_loss(out[:, 4:6], goal[:, 4:6], reduction="none").sum(1)
    hand = torch.nn.functional.smooth_l1_loss(out[:, 6:9], goal[:, 6:9], reduction="none", beta=0.02).sum(1)
    return flags + 10 * place + 3 * face + 10 * goal[:, 1] * hand
