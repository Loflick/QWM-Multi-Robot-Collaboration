# jev

Research design for one pivot idea: an image model that gives each robot, in real time, the velocity of
each object relative to the robot with a calibrated confidence, and a QWM team that uses it to keep
stale messages useful.

Since 2026-12-12 the active direction is another one: a model that labels the failures of a robot from a
fixed list for the task (`LABELS.md`), on a new 2D world (`WORKSHOP.md`). The status below first
describes the earlier direction and then the change.

**SECOND IDEA, 2026-12-13 (`SECOND_IDEA_WIFI.md`).** Munish named a second idea: data sets for
robot simulation from Wi-Fi sensing of people who do household tasks at home. It is the idea to come
back to when the labels work does not give a result: a possible pivot for ICML, or a second paper.
The labels work stays the active direction.

Status on 2026-12-12: the literature is read in full (`LITERATURE.md` section 1). E0a ran. The mover
option, the oracle path P1, and the first form of P2 are built. E0b runs on the first machine
(`e0/e0b_queue.sh`); for seed 0 an old message costs each team trained at lag 1 7 to 19
points at lag 4, a team trained at lag 4 has no such loss in three of the four variants, and a team
trained at lag 8 keeps a loss of 6 to 13 points in three (`e0/README.md`). A second seed of three
variants gives the same order: the loss at lag 4 is 0 to 8 points and at lag 8 it is 5 to 17 points,
and one training has a noise of about 4 points. The first velocity condition (P1, seed 0) is 7 to 21 points below the comparison of
J0 at lag 4 in each variant; it trains at lag 1, so the comparison is not like for like. A training
with 24,000 steps (slow movers, seed 0) removes the loss of the teams trained at lag 4 and lag 8, so
that loss was a training that did not end (`e0/README.md`, last section). Three tests
without training show where a stale message matters
(`e0/README.md`). A gap test refuted the first proposal for P2 and P3, and seven points wait for a
decision (`e0/ORACLE.md` sections 5.6 and 5.7). Logan started the perception side (`perception/`).

Change of direction on 2026-12-12 (afternoon): Munish said to drop the QWM integration and gave a new
idea, which `LABELS.md` records. `DESIGN.md` is not rewritten yet.
For that idea a new 2D world exists (`WORKSHOP.md`, `qwm/workshop.py`): five robot bodies and the task
Deliver. The first run (plain training, seed 0) gives a success of 0.98 to 1.00 for four bodies and 0.17
for the dozer, so the task in this form leaves too few failures to label (`WORKSHOP.md` section 11).
Munish then asked for walls and obstacles. The second run, in the layout `door` (one wall with a door,
two pillars), gives 0.69 to 0.94 for four bodies and 0.00 for the dozer (`WORKSHOP.md` section 13).
The failed scenes of the car are on a page with pictures: `workshop/failures/door_car_s0/README.md`.
A review of the code ended and its fixes are in (`WORKSHOP.md` section 13.4). A training of the car
that is three times longer reaches 0.94 (section 13.6). The open questions before the build of the
loop are in `LABELS.md` section 9.

## Files

| File | Content |
|---|---|
| `DESIGN.md` | Problem, hypotheses J0 to J4, environment, the form of the model, experiments E0 to E6 with expected and hoped findings, controls, failure modes, open decisions |
| `LOGAN.md` | The tasks for the second machine, with the scene format that both machines use |
| `LABELS.md` | A new idea of Munish of 2026-12-12: a Jev model labels the failures of a robot from a fixed list for the task, and the labels drive a rule file and a practice loop. Record of the talk, with the decisions |
| `SECOND_IDEA_WIFI.md` | **The second idea**, of Munish, of 2026-12-13: robot simulation data from Wi-Fi sensing of people at home. A possible pivot or a second paper. Nothing is built; the file holds the idea in his words, the prior work, and the open questions |
| `design/` | The design files of 2026-12-13 for the three pieces of `LABELS.md` decision 30: the task seam and the kit, the four new tasks (Route, Fetch, Cook, Build), the fixed camera, and the planner hook for a penalty. Not built yet. `design/README.md` holds the index and the frame decisions |
| `WORKSHOP.md` | The workshop world for the idea of `LABELS.md`: the contract with the learner, five bodies, the task Deliver, scripted controllers, tests, the result of the first run (section 11), the walls and pillars (section 12), and the result of the door run (section 13) |
| `workshop/first_run.sh`, `workshop/first_run_summary.py`, `workshop/results/` | The run script of the five bodies, the script that collects the numbers of a run, and the numbers of the two runs |
| `workshop/action_rules.py` | The script that measures a checkpoint with four action rules (mean action, sampled action, search with a random pick, search with the critic) and selects the rule of each body |
| `workshop/rule_scenes.py` | The script that evaluates each body with its selected rule on another set of scenes and records each scene. It refuses the scenes of the rule selection and of the report |
| `workshop/readout.py` | The script that trains read-outs of the pose of the robot and measures them on the states that the planner predicts, against the true states (`LABELS.md` decision 19) |
| `workshop/notes_page.py`, `workshop/notes/` | The script that writes the page of clips for the notes of two persons (`LABELS.md` section 10.3, step 2), and the pages |
| `workshop/deliver_labels.py`, `workshop/deliver_notes_check.py` | The draft written tests of the failure labels of the task Deliver on the state of the simulator, and the comparison of the notes of two persons with each other and with these tests (`LABELS.md` sections 11 and 12) |
| `workshop/jev_probe.py`, `workshop/failure_score.py` | The probe that asks a hosted decision model questions about the camera pictures (the Jev model of TypeSafe, or `gemini-decision-2` of Google with `--service gemini`), and the scores of a failure label round against the written tests, with the paired differences of two rounds (`design/JEV_PROBE.md`) |
| `workshop/record_scenes.py`, `workshop/failure_page.py`, `workshop/failures/` | The script that records each step of a saved evaluation, the script that draws the failed scenes, and the pages with the pictures (one folder for each body and run) |
| `workshop/retry_loop.py` | The fast loop of `LABELS.md` section 4 for one body: it labels each failed development scene, retries the scenes with the penalties of the labels (the planner hook, the same seeds), records each retry with `record_scenes.py --hook-run`, and labels a failed retry again. The design is `design/RETRY_LOOP.md`. `--only` limits a loop to a part of the label list |
| `workshop/penalty_control.py` | A control of a penalty: one evaluation with the penalty on in each scene, or in the scenes of a rule file, with the motion model or with the true poses. It counts the failed scenes that the penalty fixes, with and without the label, and the solved scenes that it breaks (`design/STUCK_PILOT.md` section 6) |
| `workshop/penalty_summary.py` | The table of a penalty against plain second tries, from the control files of `penalty_control.py`, with a test that exchanges the outcomes of each scene |
| `workshop/deliver_penalties.py` | The draft penalty of the label `stuck` for Deliver: a pull to the door when the goal is beyond the wall, and a cost for a free gap below 0.2 m. A draft of Claude for the pilot of `design/STUCK_PILOT.md`; the persons write the penalties of the task card (decision 10) |
| `LITERATURE.md` | The synthesis: what the literature decides for the design, the baselines to compare against, the nearest prior work for each part of the claim, the points that are not verified, and the reading list |
| `literature/part_A_class_and_calibration.md` | 44 entries: the System One class, open training recipes, robot uses, calibration of a continuous output |
| `literature/part_B_perception.md` | 63 entries: perception methods with speed and licence, data sets, metrics, uncertainty for motion |
| `literature/part_C_teams_and_world_models.md` | 42 entries: delay in teams, multi-agent world models, classical estimation, calibration and decisions, benchmarks |

| `e0/README.md` | Results of E0a and of the tests without training |
| `e0/MOVERS.md` | The mover option of the env: rules, tests, and the points to decide |
| `e0/ORACLE.md` | The oracle path of E0b (P1, P2, P3): design, findings, the gap test, open decisions |
| `e0/e0b_queue.sh`, `e0/e0b_table.py` | The trainings and evaluations of E0b, and the table of their results |
| `e0/explore/` | Small scripts and logs behind the findings of `e0/ORACLE.md` section 5 |
| `perception/` | The work of the second machine |

Each entry of a part file has a read mark. `LITERATURE.md` section 1 holds the counts.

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

- `DESIGN.md` section 15 holds the decisions of the earlier direction (the velocity model). `LABELS.md` section 3 holds the decisions of the present direction (failure labels). A change of a decision belongs to Munish and Logan.
- Logan pushes to the branch `jev-logan` and works in `jev/perception/`. The first machine pushes to
  `jev` and merges `jev-logan` into it.
- A threshold changes only by their decision.
- Runs on two machines: a machine gets whole tasks, the tasks are split evenly, and all runs of one
  body of one task (the baseline, the run with the labels, the ablations, the evaluations) stay on
  one machine. `LABELS.md` section 10.6 holds the rule and its reason (decisions 27 and 28).
- New work goes into new files. The switches of `DESIGN.md` section 4.2 are off by default, so every
  earlier QWM result stays valid.
- Read each cited work in full before a claim enters a paper. `LITERATURE.md` marks how each source
  was read.
