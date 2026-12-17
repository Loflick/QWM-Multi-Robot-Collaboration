"""How fast and how exactly does the robot hear short spoken corrections?

The sound comes in at the speed of speech, in pieces of 80 ms. The delay is the time from the end of a spoken phrase to
its last word as text. The voice is synthetic and clean, with no noise: this is the easy case.

Usage: hearing_speed.py --model <folder of nemotron-speech-streaming-en-0.6b> --voice <wav files, one for each phrase>
Each wav file has 16 kHz mono sound, and its name is the phrase with "_" for a space.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from transformers import AutoModelForRNNT, AutoProcessor

RATE, PAUSE = 16000, 1.5  # samples per second; seconds of silence after each phrase


def load(folder: Path) -> tuple[np.ndarray, list[tuple[str, float, float]]]:
    """Return one sound with all phrases, and the start and end of each phrase in seconds."""
    parts, marks, at = [np.zeros(RATE, np.float32)], [], RATE
    for file in sorted(folder.glob("*.wav")):
        rate, sound = wavfile.read(file)
        if rate != RATE or sound.ndim != 1:
            raise SystemExit(f"{file.name} needs 16 kHz mono sound; it has {rate} Hz and shape {sound.shape}")
        sound = sound.astype(np.float32) / 32768
        loud = np.flatnonzero(np.abs(sound) > 0.02)  # the file can have silence at its ends
        marks.append((file.stem.replace("_", " "), (at + loud[0]) / RATE, (at + loud[-1]) / RATE))
        parts += [sound, np.zeros(int(PAUSE * RATE), np.float32)]
        at += len(sound) + int(PAUSE * RATE)
    if not marks:
        raise SystemExit(f"no wav file in {folder}")
    return np.concatenate(parts), marks


def listen(model, processor, sound: np.ndarray) -> list[tuple[float, str]]:
    """Play the sound in real time. Return each piece of text with the moment at which it came out."""
    make = lambda a, first: processor(a, sampling_rate=RATE, is_streaming=True, is_first_audio_chunk=first,
                                      return_tensors="pt").to(model.device, dtype=model.dtype)
    hop, window = processor.feature_extractor.hop_length, processor.feature_extractor.n_fft
    begin = time.perf_counter()

    def wait(samples: int) -> None:
        """A piece exists only after its last sample was spoken."""
        time.sleep(max(0.0, begin + samples / RATE - time.perf_counter()))

    first = make(sound[:processor.num_samples_first_audio_chunk], True)

    def pieces():
        wait(processor.num_samples_first_audio_chunk)
        frame = processor.num_mel_frames_first_audio_chunk
        yield first.input_features[:, :frame, :]
        while (start := frame * hop - window // 2) + processor.num_samples_per_audio_chunk < len(sound):
            end = start + processor.num_samples_per_audio_chunk
            wait(end)
            # With the shortest setting the second piece starts before the sound does.
            yield make(np.concatenate([np.zeros(max(0, -start), np.float32), sound[max(0, start):end]]), False).input_features
            frame += processor.num_mel_frames_per_audio_chunk

    heard: list[tuple[float, str]] = []
    ids: list[int] = []

    class Now:
        """Takes each token at once. The streamers of the library hold a word back until the next one starts."""

        def put(self, value):
            for token in value.reshape(-1).tolist():
                ids.append(token)
                heard.append((time.perf_counter() - begin, processor.tokenizer.decode(ids, skip_special_tokens=True)))

        def end(self):
            pass

    model.generate(**{**first, "input_features": pieces(), "streamer": Now()})
    return heard


def plain(text: str) -> str:
    return " ".join("".join(c for c in text.lower() if c.isalnum() or c == " ").split())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--voice", type=Path, required=True)
    p.add_argument("--ahead", type=int, nargs="+", default=[0, 1, 6], help="pieces that the model waits for")
    a = p.parse_args()
    processor = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForRNNT.from_pretrained(a.model, dtype=torch.float32).cuda().eval()
    sound, marks = load(a.voice)
    for ahead in a.ahead:
        processor.set_num_lookahead_tokens(ahead)
        listen(model, processor, sound[: 4 * RATE])  # the first run loads the kernels
        heard, delays, right = listen(model, processor, sound), [], 0
        print(f"\nahead {ahead}: pieces of {processor.streaming_latency_ms} ms")
        for (phrase, start, end), after in zip(marks, [m[1] for m in marks[1:]] + [len(sound) / RATE]):
            before = [t for at, t in heard if at < start]
            mine = [(at, t) for at, t in heard if start <= at < after]
            # Text can change nothing at the end (blank tokens). The delay counts to the last change of the words.
            last = next((at for at, t in mine if mine and plain(t) == plain(mine[-1][1])), None)
            got = plain(mine[-1][1][len(before[-1]) if before else 0:]) if mine else ""
            good = got == plain(phrase)
            right += good
            if last is not None:
                delays.append(1000 * (last - end))
            print(f"  {phrase!r:42} {'ok' if good else 'heard ' + repr(got)}  {'' if last is None else f'{delays[-1]:.0f} ms'}")
        if not delays:
            raise SystemExit("the model gave no text at all; check the sound and the sizes of the pieces")
        print(f"  {right} of {len(marks)} phrases exact; delay {np.median(delays):.0f} ms in the median, {max(delays):.0f} ms at most; "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
