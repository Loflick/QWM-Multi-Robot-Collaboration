"""How fast is a small vision-language model as the brain of the robot, alone and beside its own training?

The input is what the robot has at one moment: two camera pictures and the last words. The output is one command, from a
new linear layer on the last hidden state, with no text generation. The numbers are for speed and memory only: the new
layer is random, so the commands mean nothing.

Usage: brain_speed.py --model <folder of Qwen3.5-0.8B> --film <film of check_sonic.py> [--size 320x240] [--batch 8]
The script needs a free GPU. It stops when less than 12 GB of GPU memory is free.
"""
import argparse
import multiprocessing as mp
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

WORDS = "Last words: go to the red one. no, more to the left. yes. now push it. What does the robot do now?"
OUTPUTS = 16  # a command of Sonic: mode, direction, facing, speed, height, and two hand points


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
        self.body = AutoModelForImageTextToText.from_pretrained(folder, dtype=torch.bfloat16, attn_implementation="sdpa").model
        self.body.visual.patch_embed = Patches(self.body.visual.patch_embed.proj)
        self.head = torch.nn.Linear(self.body.config.text_config.hidden_size, OUTPUTS, dtype=torch.bfloat16)

    def forward(self, **inputs):
        return self.head(self.body(**inputs, use_cache=False).last_hidden_state[:, -1])


def moment(folder: Path, film: Path, size: tuple[int, int]):
    """Return the processor and the prompt with two pictures that are 0.2 s apart."""
    frames = iio.imread(film)[:, :, 640:]
    pictures = [Image.fromarray(frames[i]).resize(size) for i in (200, 205)]
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": WORDS}]}]
    processor = AutoProcessor.from_pretrained(folder)
    return processor, processor.apply_chat_template(chat, add_generation_prompt=True), pictures


def act(a, label: str) -> None:
    """Measure the whole way from two pictures to one command, with the preparation of the pictures."""
    brain = Brain(a.model).cuda().eval()
    processor, text, pictures = moment(a.model, a.film, a.size)
    times = []
    with torch.inference_mode():
        for i in range(a.rounds + 20):
            start = time.perf_counter()
            x = processor(text=[text], images=[pictures], return_tensors="pt").to("cuda")
            x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
            brain(**x).float().cpu()
            if i >= 20:  # the first rounds load the kernels
                times.append(1000 * (time.perf_counter() - start))
    p = np.percentile(times, [50, 95, 100])
    print(f"{label}: {x['input_ids'].shape[1]} tokens; one command {p[0]:.0f} ms in the median, {p[1]:.0f} ms at 95%, "
          f"{p[2]:.0f} ms at most; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def train(a, ready, stop) -> None:
    """Change all weights, again and again, on one repeated batch."""
    brain = Brain(a.model).cuda().train()
    processor, text, pictures = moment(a.model, a.film, a.size)
    x = processor(text=[text] * a.batch, images=[pictures] * a.batch, return_tensors="pt").to("cuda")
    x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
    optimizer, times = torch.optim.AdamW(brain.parameters(), lr=1e-6), []
    while not stop.is_set():
        start = time.perf_counter()
        brain(**x).float().square().mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
        if len(times) == 10:
            ready.set()
    print(f"training: batch of {a.batch}, {np.median(times[10:] or times):.0f} ms for one step of all weights; "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def beside(a, label: str, work) -> None:
    """Run `work` while another process trains."""
    context = mp.get_context("spawn")
    ready, stop = context.Event(), context.Event()
    trainer = context.Process(target=train, args=(a, ready, stop))
    trainer.start()
    while not ready.wait(1):
        if not trainer.is_alive():
            raise SystemExit("the training stopped before its 10th step; see the error above")
    work(a, label)
    stop.set()
    trainer.join(60)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--film", type=Path, required=True)
    p.add_argument("--size", type=lambda s: tuple(int(v) for v in s.split("x")), default=(320, 240))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--rounds", type=int, default=200)
    a = p.parse_args()
    free = torch.cuda.mem_get_info()[0] / 2**30
    if free < 12:
        raise SystemExit(f"only {free:.1f} GiB of GPU memory is free; the script needs 12")
    act(a, "alone")
    torch.cuda.empty_cache()
    beside(a, "beside the training", act)


if __name__ == "__main__":
    main()
