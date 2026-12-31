> **The active work (since 2026-12-16) is a paper on teaching a simulated humanoid by speech.** Start with
> [`PAPER.md`](PAPER.md) for the claims, the evidence, and the progress, and with
> [`humanoid/MAP.md`](humanoid/MAP.md) for the map of the folder `humanoid/`. The text below describes the first
> direction of this repository, which is done.

# QWM: Decentralized World Model Search for Heterogeneous Cooperative Transport

A team of heterogeneous robots (pushers, grippers, a scout) moves a payload to a goal pose under
sparse reward and partial observability. Each robot keeps its own belief from stale teammate
messages, trains a Q function with RLPD, and runs a short tree search over a learned latent world
model at decision time, imagining what its teammates do.

**Current state** (mjlab, three training seeds each; `results/run0/analysis.md`, `results/run1/nstep5_analysis.md`):

| Hypothesis | Measure | run0 | run1 |
|---|---|---|---|
| H1: search beats the policy | depth 2 minus sampled policy, lag 1 | +18.4 points [+17.0, +19.9], confirmed | not measured under these rules |
| H2: the world model gain falls with staleness | g(1) minus g(4) | +0.5 [-1.3, +2.1], not resolved | +5.8 [+3.1, +8.5], confirmed |
| H3: the imagined value weight should fall with staleness | h(1) minus h(4) | +1.0 [-0.1, +2.1], not resolved | +2.4 [+0.7, +4.2], confirmed |
| H4: an elected leader beats independent search | leader minus independent, lag 1 | -22.3 [-23.8, -20.8], refuted | -22.0 [-24.2, -19.7], refuted |

Depth 2 search reaches 87 to 95 percent success against 68 to 78 for the sampled policy. The rules
are `docs/methodology.md` section 7b; intervals are paired bootstrap 95 percent.

## Setup

Python 3.13 and [uv](https://docs.astral.sh/uv/). The lock installs the CUDA 12.8 build of PyTorch
2.9 where PyPI does not ship it.

```
uv sync                       # 2D simulator
uv sync --extra mjlab         # adds mjlab (MuJoCo Warp)
uv run pytest tests -q
```

The device is picked in `qwm/compute.py`: CUDA, then Apple MPS, then CPU. mjlab needs CUDA or CPU.
The pipelines are bash scripts; each finds `.venv/bin/python` or `.venv/Scripts/python.exe`.

## Run

Every pipeline skips a step whose output exists, so a stopped run resumes. New runs go to `runs/`.

```
bash scripts/run_all.sh                        # full 2D study, runs/2d/, about 2.5 h on an RTX 5090
QWM_SIM=mjlab bash scripts/run_all.sh 24000    # the same on mjlab, runs/mjlab/
SMOKE=1 bash scripts/final.sh                  # minutes long check of the run0 pipeline
bash scripts/final.sh                          # run0 recipe: mjlab, seeds 0 1 2, runs/final_mjlab_s*/
uv run python scripts/analyze_final.py --runs results/run0/final_mjlab_s0 results/run0/final_mjlab_s1 results/run0/final_mjlab_s2
```

Settings, all read by every script:

| Variable | Values | Effect |
|---|---|---|
| `QWM_SIM` | `2d` (default), `2d_momentum`, `mjlab` | simulator |
| `QWM_TEAM` or `--team` | `default`, `p<N>g<N>s<N>` (e.g. `p10g6s2`) | team size and mix |
| `QWM_ENV_OPTS` | `num_walls=2,num_rough=1,...` | `EnvConfig` fields, including obstacles |
| `QWM_MJ_OPTS` | `robot_collision=true,...` | `MjlabConfig` fields (`docs/mjlab_fidelity.md`) |

Defaults: five step critic target (`--n-step 5`) and pessimistic search score (`--lcb 2.0`).
`--n-step 1 --lcb 0` reproduce `docs/results.md` sections 3 to 20.

## Obstacles

Walls the payload must go around and rough patches it must be pushed across, in both simulators,
off by default. `docs/obstacles.md` gives the rules, the pre-registered questions O1 to O4, and how to
test them:

```
uv run pytest tests/test_obstacles.py -q
SMOKE=1 bash scripts/obstacles.sh              # about 25 minutes
bash scripts/obstacles.sh                      # 2D, about 35 hours; SIM=mjlab about 2.5 to 3 days
```

## Results

| Path | Content |
|---|---|
| `results/run1/` | `2d/` (main 2D study), `mjlab*/`, `2d_*/`, `demo65/`, `figures/`, `nstep5_analysis.md` |
| `results/run0/` | `final_mjlab_s0..s2/` and `analysis.md` |

## Documents

| File | Content |
|---|---|
| [proposal_shared_latent_transport.md](proposal_shared_latent_transport.md) | The proposal and hypotheses H1 to H4 |
| [concepts.md](concepts.md) | Plain language primer on every concept |
| [docs/design.md](docs/design.md) | System design: env, buffer, beliefs, world model, search, protocol |
| [docs/math.md](docs/math.md) | Every equation with its reason |
| [docs/methodology.md](docs/methodology.md) | Experiment methodology and decision rules |
| [docs/obstacles.md](docs/obstacles.md) | The obstacle task, experiment, and tests |
| [docs/results.md](docs/results.md) | Results and verdicts |
| [docs/results_tables.md](docs/results_tables.md), [mjlab](docs/results_tables_mjlab.md), [seeds](docs/results_tables_seeds.md) | Every result table |
| [docs/mjlab_port.md](docs/mjlab_port.md), [docs/mjlab_fidelity.md](docs/mjlab_fidelity.md) | The mjlab mapping and fidelity options |
| [docs/next_steps.md](docs/next_steps.md), [docs/related_work.md](docs/related_work.md), [docs/reviews/](docs/reviews/) | Next steps, prior work, reviews |

Episode replays: `results/run1/2d/figures/viewer.html` and `results/run1/mjlab/figures/viewer.html`.

## Layout

| Path | Content |
|---|---|
| `qwm/env.py`, `qwm/env_mjlab.py` | The task on both simulators, obstacles included |
| `qwm/scripted.py` | Scripted centralized controller (offline data) |
| `qwm/nets.py` | Encoders, attention fusion, actor, critic ensemble, world model, decoder |
| `qwm/buffer.py`, `qwm/belief.py` | Per env timelines, message tables, forward correction, fusion |
| `qwm/rlpd.py`, `qwm/search.py` | The RLPD update and the multi agent tree search |
| `qwm/rollout.py`, `qwm/evaluate.py` | Env loop and evaluation protocol |
| `qwm/compute.py` | Device choice, memory caps |
| `scripts/` | Pipelines, training, evaluation, sweeps, analysis, plots |
| `viewer/` | three.js episode viewer |
| `tests/` | Unit tests |
| `paper/` | Paper source and figures |
