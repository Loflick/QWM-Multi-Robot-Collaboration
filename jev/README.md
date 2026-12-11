# jev

Research design for one pivot idea: an image model that gives each robot, in real time, the velocity of
each object relative to the robot with a calibrated confidence, and a QWM team that uses it to keep
stale messages useful.

Status on 2026-12-10, evening: Munish decided the open points of the design, and the target is ICML
2027. The work on E0 starts on the first machine. Logan starts the perception side on the second
machine. No experiment has run.

## Files

| File | Content |
|---|---|
| `DESIGN.md` | Problem, hypotheses J0 to J4, environment, the form of the model, experiments E0 to E6 with expected and hoped findings, controls, failure modes, open decisions |
| `LOGAN.md` | The tasks for the second machine, with the scene format that both machines use |
| `LITERATURE.md` | The synthesis: what the literature decides for the design, the baselines to compare against, the nearest prior work for each part of the claim, the points that are not verified, and the reading list |
| `literature/part_A_class_and_calibration.md` | 44 entries: the System One class, open training recipes, robot uses, calibration of a continuous output |
| `literature/part_B_perception.md` | 63 entries: perception methods with speed and licence, data sets, metrics, uncertainty for motion |
| `literature/part_C_teams_and_world_models.md` | 42 entries: delay in teams, multi-agent world models, classical estimation, calibration and decisions, benchmarks |

Each entry of a part file has a read mark. No work was read in full.

## Where this came from

Munish proposed the idea on 2026-12-10. Three rounds of novelty checks followed. Their record is in
`lgt/NEXT.md` sections 4.10, 4.10.1, and 4.10.2.

## State of the git work

The branch `jev` holds this folder. It starts from commit `bcf669e` of the branch `Munish`.

- First push: 2026-12-10, while the last part of the small latent test of `lgt/NEXT.md` section 4.8
  still runs.
- Second push: when that part ends. It merges the branch `Munish` of that time, so `jev` then holds
  the final results of `lgt/`.

On the first machine this folder lives in a git working tree apart from the main checkout, so that
it does not touch the tree of the jobs that run.

## Rules

- `DESIGN.md` section 15 holds the decisions. A change of a decision belongs to Munish and Logan.
- Logan pushes to the branch `jev-logan` and works in `jev/perception/`. The first machine pushes to
  `jev` and merges `jev-logan` into it.
- A threshold changes only by their decision.
- New work goes into new files. The switches of `DESIGN.md` section 4.2 are off by default, so every
  earlier QWM result stays valid.
- Read each cited work in full before a claim enters a paper. `LITERATURE.md` marks how each source
  was read.
