# What the second machine holds (task 0 of `jev/LOGAN.md`)

Checked on 2026-12-11 in the main checkout of the second machine (Windows 11, RTX 5090).

## 1. QWM team checkpoints (`checkpoints/belief_best.pt`)

| Simulator | run1 | Other |
|---|---|---|
| `2d` | no | none |
| `2d_momentum` | no | none |
| `mjlab` | no | `results/run0/final_mjlab_s0`, `_s1`, `_s2`: seeds 0, 1, 2 |

- The folders `results/run1/<variant>/` here hold `results/` and `figures/` only, for every variant
  (`2d`, `2d_momentum`, `mjlab`, the seed and `nstep` variants). No run1 checkpoint is on this machine.
- `results/run0/final_mjlab_s<seed>/checkpoints/` holds `belief.pt` and `belief_best.pt` (11 MB each,
  dated 2026-11-19), with `data/`, `results/` (h2, h3, h4), and `figures/`. `results/run0/analysis.md`
  is the final analysis of these three seeds.
- The `runs/obst_smoke_*` folders also hold `belief_best.pt` files. They are smoke runs (seed 0, a few
  steps) and are of no use.

## 2. `import mjlab` in the root `.venv`

Yes. Python 3.13.13, torch 2.9.0+cu128, CUDA available. On Windows the interpreter is
`.venv/Scripts/python.exe`, not `.venv/bin/python`.

## 3. Free resources

- GPU: RTX 5090, 30.4 GB free of 32.6 GB.
- Disk: 1.4 TB free.

## 4. The obstacle experiment of `docs/obstacles.md`

Only the smoke run ran (2026-12-02): `runs/obst_smoke_2d_*`, `runs/obst_smoke_mjlab_*`, and their
analysis files. The full run did not run, and no `runs/obst_<sim>_analysis.md` exists.

So O3 has no answer from this machine. In the smoke analysis every trained arm has a success of 0 to
6 percent at lag 1, and every contrast is +0.0. `docs/obstacles.md` says the numbers of the smoke run
mean nothing. The smoke files are not copied here for that reason.
