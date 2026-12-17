"""What the robot hears when a person says each sentence of `words.py`. Three steps, because they need two environments.

1. heard.py list --out sentences.txt                                          (environment of the simulator)
2. heard.py say  --texts sentences.txt --voice <file of libritts_r> --out <folder> [--speakers 8]   (with piper-tts)
3. heard.py hear --texts sentences.txt --sound <folder> --model <folder of Nemotron> --out heard.json       (with a GPU)

The result maps each sentence to the texts that Nemotron Speech Streaming gives for it, with pieces of 80 ms, for some random
speakers of LibriTTS-R, speeds, and levels of noise. The practice uses these texts in place of the perfect ones.
"""
import argparse
import itertools
import json
import wave
from pathlib import Path

import numpy as np

RATE = 16000


def sentences() -> list[str]:
    from routine import BOARDS
    from words import LITTLE, SAYINGS, SIDES, WAYS
    amounts, result = [a for options in LITTLE.values() for a in options], set()
    for kind, options in SAYINGS.items():
        for text, color, side, way, amount in itertools.product(options, BOARDS, SIDES, WAYS, amounts):
            if not ("to the {way}" in text and way in ("higher", "lower")):
                result.add(" ".join(text.format(color=color, side=", " + side, way=way, amount=amount).split()))
    return sorted(result)


def say(a) -> None:
    from piper import PiperVoice, SynthesisConfig
    from scipy.signal import resample_poly
    voice, rng = PiperVoice.load(str(a.voice)), np.random.default_rng(0)
    a.out.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(a.texts.read_text().splitlines()):
        for k in range(a.speakers):
            how = SynthesisConfig(speaker_id=int(rng.integers(voice.config.num_speakers)), length_scale=float(rng.uniform(0.8, 1.2)))
            sound = np.concatenate([c.audio_float_array for c in voice.synthesize(text, how)])
            sound = resample_poly(sound, RATE, voice.config.sample_rate)
            sound = np.concatenate([np.zeros(RATE // 2), sound, np.zeros(RATE)])
            sound = sound * rng.uniform(0.3, 1.0) + rng.normal(size=len(sound)) * rng.uniform(0, 0.01)
            with wave.open(str(a.out / f"{i:04d}_{k}.wav"), "wb") as f:
                f.setparams((1, 2, RATE, 0, "NONE", ""))
                f.writeframes((np.clip(sound, -1, 1) * 32767).astype(np.int16).tobytes())


def hear(a) -> None:
    import torch
    from scipy.io import wavfile
    from transformers import AutoModelForRNNT, AutoProcessor
    import hearing_speed
    processor = AutoProcessor.from_pretrained(a.model)
    processor.set_num_lookahead_tokens(0)
    model = AutoModelForRNNT.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    hearing_speed.time.sleep = lambda seconds: None  # the text does not depend on the clock
    result, exact = {}, 0
    for i, text in enumerate(a.texts.read_text().splitlines()):
        result[text] = []
        for file in sorted(a.sound.glob(f"{i:04d}_*.wav")):
            pieces = hearing_speed.listen(model, processor, wavfile.read(file)[1].astype(np.float32) / 32768)
            result[text].append(hearing_speed.plain(pieces[-1][1]) if pieces else "")
        exact += sum(h == hearing_speed.plain(text) for h in result[text])
    a.out.write_text(json.dumps(result, indent=0))
    total = sum(len(v) for v in result.values())
    print(f"{len(result)} sentences, {total} sounds, {100 * exact / total:.0f}% exact, "
          f"{100 * sum(not h for v in result.values() for h in v) / total:.1f}% silent")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("list", "say", "hear"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--texts", type=Path)
    p.add_argument("--voice", type=Path)
    p.add_argument("--speakers", type=int, default=8)
    p.add_argument("--sound", type=Path)
    p.add_argument("--model", type=Path)
    a = p.parse_args()
    if a.step == "list":
        a.out.write_text("\n".join(sentences()) + "\n")
    else:
        {"say": say, "hear": hear}[a.step](a)


if __name__ == "__main__":
    main()
