"""Measure which weights a training changes, and how much (WEIGHTS.md section 3, measure 4).

The script compares each saved student with the unchanged brain, one tensor at a time, on the CPU.
It writes a JSON result and prints one line for each group: the ratio and the share of the change.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # A training can run on the GPU. This script must not take GPU memory.

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

NEED_GIB = 14.0
LAYER = re.compile(r"layers\.(\d+)\.")


def available() -> float:
    """GiB of main memory that a program can still take. A copy of weights.available: weights imports heavy modules."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise OSError("/proc/meminfo has no line MemAvailable")


def place(key: str) -> tuple[str, str]:
    """Return the group (layer number or top-level part) and the kind (the key without the layer part)."""
    key = key.removeprefix("body.language_model.")
    found = LAYER.search(key)
    if found:
        return f"layer{int(found[1]):02d}", LAYER.sub("", key, count=1)
    return key.split(".")[0], key


def spectrum(delta: torch.Tensor) -> dict:
    """Stable rank and the count of singular values that hold 90% of the squared norm of a matrix."""
    if delta.ndim != 2:
        return {}
    sq = torch.linalg.svdvals(delta).square()
    total = sq.sum()
    k90 = int(torch.searchsorted(torch.cumsum(sq, 0) / total, 0.9).item()) + 1
    return {"stable_rank": (total / sq[0]).item(), "k90": min(k90, len(sq)), "dims": min(delta.shape)}


def norm(t: torch.Tensor) -> float:
    """Euclidean norm with a float64 sum: a float32 sum loses 10% on the 254 M numbers of embed_tokens."""
    return t.square().sum(dtype=torch.float64).sqrt().item()


def add(acc: dict, name: str, **parts: float) -> None:
    entry = acc.setdefault(name, dict.fromkeys(parts, 0.0))
    for part, value in parts.items():
        entry[part] += value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", required=True, help="full state dict of the unchanged brain")
    parser.add_argument("--weights", required=True, nargs="+", help="saved students (state dicts)")
    parser.add_argument("--out", required=True, help="JSON result file; must not exist")
    args = parser.parse_args(argv)
    names = [Path(w).stem for w in args.weights]
    problems = [f"the result file {args.out} exists"] if Path(args.out).exists() else []
    problems += [f"the input file {f} does not exist" for f in [args.load, *args.weights] if not Path(f).is_file()]
    problems += ["two students have the same file name"] if len(set(names)) < len(names) else []
    if not problems and (free := available()) < NEED_GIB:
        problems.append(f"only {free:.1f} GiB of main memory is available, and the script needs {NEED_GIB}")
    if problems:
        sys.exit("moved.py refuses to start: " + "; ".join(problems) + ". Nothing ran.")

    torch.set_num_threads(4)
    load = lambda path: torch.load(path, map_location="cpu", mmap=True, weights_only=True)  # noqa: E731
    base, students = load(args.load), [load(w) for w in args.weights]
    keys = sorted(students[0])
    for name, student in zip(names, students):
        if set(student) != set(keys) or not set(keys) <= set(base):
            sys.exit(f"moved.py stops: the keys of {name} do not match the other files. Nothing is written.")
    res = {n: {"tensors": {}, "groups": {}, "kinds": {}, "unchanged": []} for n in names}
    pairs = {(x, y): {"tensors": {}, "groups": {}, "kinds": {}} for x, y in itertools.combinations(names, 2)}
    start = time.time()
    for i, key in enumerate(keys):
        b = base[key].float()
        group, kind = place(key)
        b_norm = norm(b)
        deltas = {}
        for name, student in zip(names, students):
            if student[key].shape != b.shape:
                sys.exit(f"moved.py stops: {key} of {name} has shape {tuple(student[key].shape)}. Nothing is written.")
            d = student[key].float() - b
            d_norm = norm(d)
            for acc, where in ((res[name]["groups"], group), (res[name]["groups"], "all"), (res[name]["kinds"], kind)):
                add(acc, where, delta_sq=d_norm**2, base_sq=b_norm**2)
            if d_norm == 0.0:
                res[name]["unchanged"].append(key)
                continue
            deltas[name] = d
            res[name]["tensors"][key] = {"numel": d.numel(), "changed": int(torch.count_nonzero(d)), "delta_norm": d_norm,
                                         "base_norm": b_norm, "ratio": d_norm / b_norm if b_norm else None, **spectrum(d)}
        for (x, y), pair in pairs.items():
            if x in deltas and y in deltas:
                dot = (deltas[x] * deltas[y]).sum(dtype=torch.float64).item()
                pair["tensors"][key] = dot / (res[x]["tensors"][key]["delta_norm"] * res[y]["tensors"][key]["delta_norm"])
                for acc, where in ((pair["groups"], group), (pair["groups"], "all"), (pair["kinds"], kind)):
                    add(acc, where, dot=dot)
        del b, d, deltas
        if i % 40 == 0:
            print(f"{i}/{len(keys)} tensors, {time.time() - start:.0f} s", file=sys.stderr, flush=True)

    for r in res.values():
        total = r["groups"]["all"]["delta_sq"]
        r["changed_numbers"] = sum(t["changed"] for t in r["tensors"].values())
        r["numbers_in_changed_tensors"] = sum(t["numel"] for t in r["tensors"].values())
        for v in [*r["groups"].values(), *r["kinds"].values()]:
            v["ratio"] = math.sqrt(v["delta_sq"] / v["base_sq"]) if v["base_sq"] else None
            v["share"] = v["delta_sq"] / total if total else None
    for (x, y), pair in pairs.items():
        for part in ("groups", "kinds"):
            for where, v in pair[part].items():
                norms = math.sqrt(res[x][part][where]["delta_sq"] * res[y][part][where]["delta_sq"])
                v["cos"] = v["dot"] / norms if norms else None
    result = {"load": args.load, "weights": args.weights, "seconds": time.time() - start, "students": res,
              "pairs": {f"{x}|{y}": p for (x, y), p in pairs.items()}}
    with open(args.out, "x") as f:
        json.dump(result, f, indent=1)

    print("  ".join(f"s{i}={n}" for i, n in enumerate(names)))
    cols = [f"s{i} ratio  s{i} share" for i in range(len(names))]
    cols += [f"cos s{names.index(x)}s{names.index(y)}" for x, y in pairs]
    print(f"{'group':14}" + "  ".join(cols))
    fmt = lambda v, spec: "n/a".rjust(9) if v is None else format(v, spec)  # noqa: E731
    for g in sorted(res[names[0]]["groups"]):
        line = [fmt(res[n]["groups"][g]["ratio"], "9.2e") + " " + fmt(res[n]["groups"][g]["share"], "9.4f") for n in names]
        line += [fmt(pair["groups"].get(g, {}).get("cos"), "9.4f") for pair in pairs.values()]
        print(f"{g:14}" + "  ".join(line))


if __name__ == "__main__":
    main()
