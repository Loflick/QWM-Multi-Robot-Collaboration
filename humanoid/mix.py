"""Write a brain from parts of saved students. No weight learns here, and the script uses no GPU.

The result is the mean of the students. With --only the mean stays in the named groups, and each other tensor is that of the
unchanged brain. With --scale the result has that share of the change: unchanged brain + scale x (mean - unchanged brain).
A group is a layer of the text model (`layer23`) or a top-level part (`head`, `state`, `norm`,
`embed_tokens`), as `moved.place` names it. `elsewhere.py` and `stall.py` test the result as they test a saved student.

Three questions use it (WEIGHTS.md 6.14, 6.15): does the mean of two runs keep the routine, which groups carry it, and what
does a smaller change of one run keep (the mean of two runs is also a smaller change).

Usage: mix.py --load <weights of the unchanged brain> --weights <student> [<student> ...] [--only <group> ...]
              [--scale <share of the change>] --out <new file>
"""
import argparse
import shutil
from pathlib import Path

from moved import available, place  # first: it sets the environment that torch reads at import

import torch  # noqa: E402

NEED_GIB = 10.0                          # the unchanged brain and one student are mapped; the result is in main memory
NEED_DISK_GIB = 5.0                      # a saved student has 3 GiB


def mix(base: dict, students: list[dict], only: set[str], scale: float = 1.0) -> dict:
    """The mean of the students in the groups of `only` (all groups when it is empty), the unchanged brain elsewhere.

    `scale` is the share of the change that the result keeps: 1 gives the mean, 0 the unchanged brain."""
    keys = list(students[0])
    for number, student in enumerate(students, 1):
        if list(student) != keys:
            raise ValueError(f"student {number} has other tensors than student 1")
        for key in keys:
            # A student of `--weights low` has two factors for each matrix: the mean of factors is not the mean of products.
            if key not in base or key.endswith((".down", ".up")):
                raise ValueError(f"student {number} has the tensor {key}, which the unchanged brain lacks")
            if student[key].shape != base[key].shape:
                raise ValueError(f"{key}: the unchanged brain has shape {tuple(base[key].shape)}, student {number} has {tuple(student[key].shape)}")
    unknown = only - {place(key)[0] for key in keys}
    if unknown:
        raise ValueError(f"no tensor is in the groups {sorted(unknown)}")
    out = {}
    for key in keys:
        mean = (not only or place(key)[0] in only) and base[key].is_floating_point()
        if not mean:
            out[key] = base[key].clone()
            continue
        new = sum(s[key].double() for s in students) / len(students)
        out[key] = (new if scale == 1 else torch.lerp(base[key].double(), new, scale)).to(base[key].dtype)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--load", type=Path, required=True, help="full state dict of the unchanged brain")
    p.add_argument("--weights", type=Path, required=True, nargs="+", help="saved students")
    p.add_argument("--only", nargs="*", default=[], help="groups that get the mean; each other group stays unchanged")
    p.add_argument("--scale", type=float, default=1.0, help="share of the change that the result keeps, above 0")
    p.add_argument("--out", type=Path, required=True, help="the new file; it must not exist")
    a = p.parse_args(argv)
    bad = [f"no file {x}" for x in (a.load, *a.weights) if not x.is_file()]
    bad += [f"--scale is {a.scale}; it must be above 0 and at most 4"] * (not 0 < a.scale <= 4)
    bad += [f"{a.out} exists"] * a.out.exists() + [f"no folder {a.out.parent}"] * (not a.out.parent.is_dir())
    if not bad and (free := available()) < NEED_GIB:
        bad.append(f"only {free:.1f} GiB of main memory is available, and the script needs {NEED_GIB}")
    if not bad and (room := shutil.disk_usage(a.out.parent).free / 2**30) < NEED_DISK_GIB:
        bad.append(f"only {room:.1f} GiB of disk is free in {a.out.parent}, and the script needs {NEED_DISK_GIB}")
    if bad:
        raise SystemExit("; ".join(bad) + ". Nothing ran.")
    torch.set_num_threads(4)
    load = lambda path: torch.load(path, map_location="cpu", mmap=True, weights_only=True)  # noqa: E731
    try:
        out = mix(load(a.load), [load(x) for x in a.weights], set(a.only), a.scale)
    except ValueError as error:
        raise SystemExit(f"{error}. Nothing is written.")
    part = a.out.with_name(a.out.name + ".part")   # a stopped run leaves no file with the final name
    torch.save(out, part)
    part.replace(a.out)
    print(f"{len(out)} tensors, mean of {len(a.weights)} students in {sorted(a.only) or 'all groups'}, scale {a.scale}; {a.out}")


if __name__ == "__main__":
    main()
