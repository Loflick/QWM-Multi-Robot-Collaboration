# jev

Research design for one pivot idea: an image model that gives each robot, in real time, the velocity of
each object relative to the robot with a calibrated confidence, and a QWM team that uses it to keep
stale messages useful.

Status on 2026-12-10: design and literature review only. No code. No experiment has run.

## Files

| File | Content |
|---|---|
| `DESIGN.md` | Problem, hypotheses J0 to J4, environment, the form of the model, experiments E0 to E6 with expected and hoped findings, controls, failure modes, open decisions |
| `LITERATURE.md` | The literature that supports each decision, and the baselines to compare against, with a read mark for each source |

## Where this came from

Munish proposed the idea on 2026-12-10. Three rounds of novelty checks followed. Their record is in
`lgt/NEXT.md` sections 4.10, 4.10.1, and 4.10.2.

## State of the git work

This folder lives in a git working tree apart from the main checkout, so that it does not touch the
tree of the jobs that run. The working tree becomes the branch `jev` when the present experiments end.

## Rules

- A decision marked OPEN in `DESIGN.md` belongs to Munish and Logan.
- A threshold changes only by their decision.
- New work goes into new files. The switches of `DESIGN.md` section 4.2 are off by default, so every
  earlier QWM result stays valid.
- Read each cited work in full before a claim enters a paper. `LITERATURE.md` marks how each source
  was read.
