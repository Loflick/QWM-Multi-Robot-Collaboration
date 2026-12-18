# Faster training follow-up on the second machine (2026-12-17 to 2026-12-18)

The 16 trainings of `FASTER_TRAINING.md` section 11 ran with the given command and settings, and the run
ended with "all done". No training failed and no restart was needed.

## Versions

| Item | Value |
|---|---|
| Code | branch `jev`, commit `8ceae05`, detached checkout with `lgt/` left out, clean tree |
| Machine | Windows 11 Pro, RTX 5090, driver 621.47 (WDDM) |
| Python | 3.13.13, torch 2.9.0+cu128 (CUDA 12.8), numpy 2.5.3 |
| Shell | Git Bash 5.2.37, git 2.51.0 |

## Environment

- The environment of the Fetch and Build runs, made from `uv.lock` with `uv sync --frozen --no-install-project`.
  `uv.lock` and `pyproject.toml` are the same at `8ceae05` as at the Fetch commit. Nothing changed.
- Git Bash stand-ins: `flock` (no-op; one run at a time on this machine), `free` (reads `/proc/meminfo`).
- The checkout has `core.autocrlf false`, so the scripts keep LF line ends.
- No file under `qwm/`, `scripts/`, or `jev/workshop/` changed.

## Checks

- `python -m pytest -q tests/test_practice.py`: 14 passed.
- Smoke run (`STEPS=1000`, `runs/smoke_followup`): "all done" in 15 minutes (7 on the first machine).

## Time per training (`wall_min` of the last line of `train_belief.jsonl`)

| Seed | none | end | learn | learnall |
|---|---|---|---|---|
| 3 | 73.5 | 74.0 | 73.9 | 74.2 |
| 4 | 80.1 | 74.3 | 73.9 | 76.2 |
| 5 | 73.4 | 170.1 | 77.3 | 75.7 |
| 6 | 75.5 | 74.3 | 76.2 | 75.4 |

The data collection took about 1 minute per seed. The whole run took 21 h 42 min (08:38:49 to 06:20:57).

## What went wrong

- `reach_end_s5` took 170 minutes, not about 75. Steps 2,000 to 12,000 ran at about half speed
  (roughly 20:00 to 22:00 on 2026-12-17); the steps before and after ran at the usual speed. The cause is not
  recorded; most likely other use of the computer in that time. Only the wall time is affected.
- Nothing else.

The folder `runs/followup` (checkpoints and data) stays on the second machine.
