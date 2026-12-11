# Next steps

Written on 2026-12-09, 01:30 EST. Branch `Munish`. This file is the handover for Munish and Logan.
It states what runs now, what the plan is until the evening of 2026-12-09, and what comes after
it if the results of that evening do not support the hypotheses.

Read `PLAN.md` for the registered experiment and `results/gate/report.md` for its result. Every
test below is outside the registered plan. Each has a line in `results/gate/deviations.md`.

## 1. Where we are

The gate of `PLAN.md` ended on 2026-12-08 with the verdict NO CLAIM.

- A linear (ridge) map moves a goal between the two robots. The recipient keeps almost all of its
  own search success (0.86 to 0.99 against 0.87 to 1.00), in all three arms.
- The registered rotation and scale keeps about half (median retention 0.53 in arm on).
- H2 is not supported. The arm without the world model loss on the encoder transfers as well.
- A rotation between whitened latents (the map `whitened` of the report) does about as well as
  the ridge map (search success 0.86 to 0.99). So the two latent spaces have the same content
  and a different shape. The pusher latent has about 6 effective dimensions, the gripper 2.5.

A control of 2026-12-08 (`explore/pixel_control.py`, table in `explore/out/pixel_control.txt`):

- Both robots see the arena through the same top-down camera. Raw pixels already relate the two
  robots by a rotation (box position read 0.08 to 0.09 m). An encoder at its first random
  weights does too (0.14 to 0.21 m).
- With a camera of its own for the gripper (`view side` in `explore/scratch.py`) the rotation
  control fails (0.34 to 0.64 m). The ridge control still passes (0.11 to 0.32 m).
- So a claim "a linear map works" can never beat its control in this environment. Only a claim
  about a rotation, with separate cameras, is a real test.

## 2. What runs now

Two pilots share the one GPU of the machine of Munish. Seed 0, arms on and off.

| Pilot | Job script | Files | Runs |
|---|---|---|---|
| Unfrozen pretrained backbones | `explore/run_ft.sh` | `explore/runs_ft/` | pusher 12,000 steps, gripper 3,000 steps |
| Encoder from random weights | `explore/run_scratch.sh` | `explore/runs_scratch/` | pusher 12,000 steps; gripper with the shared camera and gripper with the side camera, 3,000 steps each |

Each job trains, runs the own task on the report seeds of the gate, and then makes the pairs,
the maps, and the swaps in both directions. The second pilot also makes the pairs and the maps
of the first weights (the control without training).

How to read the state:

- `explore/<runs_ft|runs_scratch>/logs/status` has one line for each finished step. The last
  line is `all done` or names a failure.
- `explore/<...>/logs/train_*.log` has one `step=` row for each 500 steps (`train_<form>_<arm>.log` in the
  first pilot, `train_<run directory>.log` in the second).
- Exit code 2 of a step is a rule failure (P2 or G1). The job records it and continues.
- A second start of a job script continues after the finished steps.

State on 2026-12-09, 23:45: both pilots ended with no failure (sections 3.1 and 3.2).
The pivot job ended at 23:42 with the line `pivot done` and no job failure. Experiment A is in
sections 4.3.1 and 4.3.2. Experiment B on the new pairs files is at the end of section 4.4.
State on 2026-12-10, 07:45: the test of section 4.8 (`explore/run_small.sh`) runs on this
machine. Its state is in `explore/runs_small/r<R>_w<W>/logs/status` and, at the end,
`explore/runs_small/job_status`. The second machine has finished weight 0.005 of experiment C
(section 4.7.1) and runs weight 0.
State on 2026-12-10, 11:25: the second machine has finished weight 0 of experiment C (section
4.7.2). The test of section 4.8 has finished rank 4 with both weights (sections 4.8.1 and 4.8.2)
and runs rank 8 with weight 0.005. Rank 8 with weight 0 follows.
State on 2026-12-10, 13:15: rank 8 with weight 0.005 has ended (section 4.8.3). Rank 8 with weight 0
runs and is the last part of the job.
State on 2026-12-10, 15:00: the job of section 4.8 ended at 14:53 with the line `job done` (section
4.8.4 holds the last part and the four parts together). No GPU job runs on this machine.
State on 2026-12-10, 15:04: seeds 1 and 2 of rank 8 run on this machine (section 4.8.5). Do not
start another GPU job on this machine while they run.
State on 2026-12-10, 22:15: seeds 1 and 2 of rank 8 ended at 22:10 (sections 4.8.6 and 4.8.7). No
GPU job runs on this machine.

Do not start another GPU job on that machine while the pivot runs. The machine cannot be
recovered at present if it runs out of memory.

## 3. Plan until the evening of 2026-12-09

Rough times, both pilots on one GPU:

- Encoder from random weights: trainings end about 14:00, pairs and swaps about 17:00.
- Unfrozen backbones: trainings end in the evening, pairs and swaps late in the evening.

When a pilot ends I read these numbers and compare them with the gate:

1. Own task: search success on the report seeds, and the participation ratio of the saved
   checkpoint (rules G1 and P2).
2. Offline maps (`align/*.json`): position read through `rotation_k`, `whitened`, and `ridge`,
   against the native read and against the raw feature control.
3. Swap (`swap/*.json`): search success of `rotation_k`, `whitened`, `ridge`, and the controls.
4. Arm on against arm off, for each of the three.
5. For the second pilot: the trained runs against their first weights, and the side camera
   against the shared camera.

What the results can mean. One seed is a sign, not a verdict.

| Result | Reading | Next |
|---|---|---|
| The rotation keeps most of the native success with trained perception, and most clearly with the side camera | H1 holds where the control fails | Repeat on seeds 1 and 2, then write a new registered plan for it |
| Arm on clearly beats arm off | H2 holds when perception trains | Same |
| The ridge map works and the rotation does not, as in the gate; on and off are equal | The results do not hold | Section 4 |

One early sign: the pusher with the unfrozen backbone loses latent dimensions during training
(participation ratio 4.4 at step 3,000, 1.5 at step 5,000). Its run can fail rule P2.

### 3.1 Result: the encoder from random weights (ended 2026-12-09, 13:30)

No step failed. All 6 runs pass rule G1. Own task, search success: gripper 1.000 in both arms,
pusher 0.921 (on) and 0.926 (off), gripper with the own camera 0.997 (on) and 0.999 (off).
Files: `explore/runs_scratch/`. Result lines: `explore/runs_scratch/summary_machine1.txt`.

Swap, search success on the report seeds, 1,536 episodes for each cell. `rotation_k` is the
value at the chosen `k`.

| Camera | Arm | Direction | `rotation_k` | ridge | `whitened` | robot itself | random map |
|---|---|---|---|---|---|---|---|
| shared | on | pusher to gripper | 0.337 | 0.991 | 0.992 | 1.000 | 0.089 |
| shared | on | gripper to pusher | 0.630 | 0.930 | 0.937 | 0.921 | 0.157 |
| own | on | pusher to gripper | 0.323 | 0.975 | 0.976 | 0.997 | 0.103 |
| own | on | gripper to pusher | 0.620 | 0.929 | 0.935 | 0.921 | 0.232 |
| shared | off | pusher to gripper | 0.201 | 0.992 | 0.992 | 1.000 | 0.089 |
| shared | off | gripper to pusher | 0.434 | 0.936 | 0.940 | 0.926 | 0.135 |
| own | off | pusher to gripper | 0.210 | 0.986 | 0.986 | 0.999 | 0.093 |
| own | off | gripper to pusher | 0.415 | 0.937 | 0.931 | 0.926 | 0.113 |

Box position read, median in meters, both directions. The `whitened` value is in the align
result file, not in the log line.

| Pair | `rotation_k4` | ridge | `whitened` | robot itself |
|---|---|---|---|---|
| shared camera, on | 0.415 / 0.413 | 0.103 / 0.068 | 0.103 / 0.067 | 0.040 / 0.086 |
| own camera, on | 0.395 / 0.406 | 0.105 / 0.097 | 0.105 / 0.097 | 0.086 / 0.086 |
| shared camera, off | 0.551 / 0.584 | 0.117 / 0.083 | 0.117 / 0.080 | 0.047 / 0.099 |
| own camera, off | 0.549 / 0.619 | 0.115 / 0.106 | 0.116 / 0.105 | 0.087 / 0.099 |
| shared camera, on, first weights | 0.397 / 0.374 | 0.183 / 0.189 | 0.182 / 0.188 | 0.135 / 0.125 |
| own camera, on, first weights | 0.398 / 0.463 | 0.252 / 0.329 | 0.252 / 0.330 | 0.236 / 0.125 |

What the result says. One seed is a sign, not a verdict.

1. The result repeats the gate with a trained encoder. The ridge map and the `whitened` map
   keep the native success in every camera, arm, and direction. The rotation keeps a part.
2. In the swap the own camera gives the same success as the shared camera, within 0.02 for
   every map. It does not break the ridge map or the `whitened` map. It does not help the
   rotation.
3. Arm on against arm off: equal under the ridge map and the `whitened` map. Under the
   rotation, arm on is higher in all four comparisons (0.34 against 0.20, 0.63 against 0.43,
   0.32 against 0.21, 0.62 against 0.42). The gate showed a smaller difference in the same
   direction (median retention 0.53 against 0.46). This reading follows the result, and the
   four comparisons share one pusher run for each arm. So it is a reason for a test on more
   seeds. It is not support for H2.
4. Training against the first weights: the rotation read does not improve (0.37 to 0.46 m
   before, 0.40 to 0.42 m after). The ridge read and the `whitened` read improve, and the read
   of the robot itself improves with them. With the own camera, in one direction, the
   `whitened` read is near the read of the robot itself before any training (0.252 against
   0.236 m). So the pilot does not show that training makes the `whitened` map possible.
5. In the table above this is the third row for H1, with the sign of point 3 for H2. The pivot
   of section 4 goes on as planned.

### 3.2 Result: the unfrozen backbones (ended 2026-12-09, 18:02)

No step failed. All 4 runs pass rule G1. Own task, search success: gripper 0.998 in both arms,
pusher 0.966 (on) and 0.819 (off). The saved checkpoints have 2.3 to 5.3 effective latent
dimensions; the pusher of arm off has the lowest value. Files: `explore/runs_ft/`. Result
lines: `explore/runs_ft/summary_machine1.txt`.

Swap, search success on the report seeds, 1,536 episodes for each cell:

| Arm | Direction | `rotation_k` | ridge | `whitened` | robot itself | random map |
|---|---|---|---|---|---|---|
| on | pusher to gripper | 0.421 | 0.987 | 0.990 | 0.998 | 0.070 |
| on | gripper to pusher | 0.726 | 0.964 | 0.968 | 0.966 | 0.089 |
| off | pusher to gripper | 0.319 | 0.986 | 0.979 | 0.998 | 0.084 |
| off | gripper to pusher | 0.472 | 0.811 | 0.799 | 0.819 | 0.113 |

Box position read, median in meters, both directions:

| Arm | `rotation_k4` | ridge | `whitened` | robot itself |
|---|---|---|---|---|
| on | 0.372 / 0.345 | 0.112 / 0.119 | 0.109 / 0.120 | 0.043 / 0.077 |
| off | 0.485 / 0.516 | 0.113 / 0.117 | 0.110 / 0.118 | 0.050 / 0.077 |

What the result says. One seed is a sign, not a verdict.

1. The pattern is that of the gate and of section 3.1. The ridge map and the `whitened` map
   keep the native success. The rotation keeps a part: retention 0.42 and 0.75 in arm on, 0.32
   and 0.58 in arm off.
2. Training the backbones does not make the rotation work. Both pilots give the third row of
   the table above for H1.
3. Arm on is again higher than arm off under the rotation, in both directions. The pusher of
   arm off is also the weaker robot on its own task, and the retention takes that into account
   (0.75 against 0.58). This is the second pilot with this sign: other encoders, the same seed
   0. The gate with frozen backbones gave 0.53 against 0.46. The reading still follows the
   results. It is a reason for a registered test on more seeds. It is not support for H2.

## 4. The pivot: a Gaussian anchor

### 4.1 The idea

In "Plato's Key" and in diffusion models, the two spaces share an anchor.

- A diffusion model maps its data to isotropic Gaussian noise. That map depends on the data and
  not on the network or the seed (Zhang et al. 2023). Dual Diffusion Implicit Bridges (Su et al.
  2022) translate between two models through the shared noise.
- A latent with an isotropic Gaussian regularizer is fixed up to a rotation (arXiv 2605.26379).
- Our latents have no anchor. Their shapes differ, and the rotation fails for that reason. The
  `whitened` map of the gate shows it: after a whitening of each space the rotation works.

So the pivot is: give each robot the same anchor, an isotropic Gaussian, and then the key is a
rotation. There are two ways to get the anchor, and we test both.

### 4.2 A correction to the first form of the idea

The first form of the idea said: "with diffusion the key needs no fitted rotation and no paired
scenes". This is true only when the two models live in the same coordinates, for example two
image models on the same pixel grid. It is not true for two latent spaces that train apart. If
the latent of robot B is a rotation R of the latent of robot A, then the noise of B is the same
rotation R of the noise of A, because the Gaussian has no preferred direction. The unknown
rotation stays. The noise space removes the difference in shape, not the rotation.

The script of experiment B cannot test this statement directly: it runs a PCA before the flow, and a
PCA removes a rotation up to signs, order, and rotations inside directions of equal variance.

So the claim that we can test is narrower and still useful: after each robot maps its latent to
Gaussian noise, without any paired data, the only thing left to fit is one rotation, and a
rotation needs few paired scenes.

### 4.3 Experiment A: the anchor in training (`explore/anchor.py`)

Each robot trains as in the gate (frozen backbones, same networks, same learner), with one more
loss term on the world latent: a sketched isotropic Gaussian regularizer (the Epps-Pulley
statistic on random directions, as in LeJEPA). Nothing else changes in the code.

The term acts on the shape of the latent only. Each batch is centered and scaled first. Reason:
the latents of the gate hold a large constant part (the mean latent has 68 to 89 percent of the
squared norm). A term on the raw latent would first remove that mean. The term on the shape
leaves the mean and the size free. What then stays free between two robots is a rotation, one
scale, and a shift, and that is the registered map.

- Runs: seed 0, both forms, arms on and off, two weights of the new term (0.005 and 0.05).
- Why these weights: measured on real rows of the gate, at the first weights of the networks.
  The term is 15 to 21 there (17 to 89 for a trained gate run, about 0.63 for an isotropic
  latent with the 512 latent rows of one update). Its gradient on the encoder is 190 to 440 times the gradient of all other loss terms.
  So the weight 0.005 makes the two gradients about equal at the start, and 0.05 makes the
  anchor ten times stronger. No training has tested the weights yet. Read rule G1 and the
  `anchor` column of the training log first.
- Limit: Adam scales each step by the size of the whole gradient. While the anchor term is
  large, the other terms move the encoder less than in the gate. So the arms can differ less
  than in the gate for a reason that is not the hypothesis.
- Then the registered pipeline, unchanged: own task, pairs, maps, swaps.
- Files: `explore/runs_anchor/w<weight>/`. Job: `explore/run_anchor.sh`.
- Question 1: does the registered `rotation_k` now keep the native success, as `whitened` and
  `ridge` do in the gate?
- Question 2: does each robot still solve its own task (rule G1)?
- Question 3: with the anchor, does the arm on differ from the arm off?

The honest limit: with a shared camera, "the rotation works after an anchor" follows from "a
linear map works". The result that would carry a paper is experiment C (section 4.7): the same
anchor on the encoder from random weights, where one robot has a camera of its own and the pixel
controls fail under a rotation. On 2026-12-09 Munish asked for its code for the second machine,
so experiment C does not wait for questions 1 and 2.

#### 4.3.1 Result: weight 0.005, seed 0 (ended 2026-12-09, 21:46)

No job failure. All four runs pass rule G1. Tables: `explore/runs_anchor/w0.005/summary_machine1.txt`.

Own task, search success (gate, seed 0, in brackets): pusher on 0.846 (0.939), pusher off 0.891
(0.933), gripper on 0.986 (0.999), gripper off 0.914 (0.998). The anchor term ends at 0.75 to
1.17 (floor about 0.63), and the participation ratio in the training log is about 28.

Swap, search success. P is the pusher and G is the gripper.

| Arm | Direction | Run | `rotation_k` | ridge | `whitened` | oracle | native |
|---|---|---|---|---|---|---|---|
| on | P to G | gate | 0.354 | 0.986 | 0.987 | 1.000 | 0.999 |
| on | P to G | anchor 0.005 | 0.303 | 0.769 | 0.766 | 0.992 | 0.986 |
| on | G to P | gate | 0.544 | 0.908 | 0.902 | 0.940 | 0.939 |
| on | G to P | anchor 0.005 | 0.303 | 0.633 | 0.635 | 0.837 | 0.846 |
| off | P to G | gate | 0.295 | 0.988 | 0.988 | 0.997 | 0.998 |
| off | P to G | anchor 0.005 | 0.322 | 0.650 | 0.665 | 0.867 | 0.914 |
| off | G to P | gate | 0.596 | 0.927 | 0.936 | 0.944 | 0.933 |
| off | G to P | anchor 0.005 | 0.410 | 0.727 | 0.729 | 0.908 | 0.891 |

Position read, median error in m, P to G / G to P:

| Arm | Run | `rotation_k4` | ridge | native | Shared directions |
|---|---|---|---|---|---|
| on | gate | 0.455 / 0.376 | 0.106 / 0.097 | 0.062 / 0.078 | 3 |
| on | anchor 0.005 | 0.522 / 0.320 | 0.258 / 0.264 | 0.090 / 0.119 | 2 |
| off | anchor 0.005 | 0.483 / 0.391 | 0.275 / 0.262 | 0.132 / 0.147 | 2 |

Answers to the questions of section 4.3, for this weight and this one seed:

- Question 1: no. `rotation_k` keeps 0.31 to 0.46 of the native success. The anchor does not
  make the registered rotation work.
- The anchor does flatten each latent. On the pair scenes the ratio of the largest to the 28th
  eigenvalue is 6 and 8, against 511 and 22,734 in the gate. So the shape was not the missing
  part.
- The linear maps get worse. Ridge and `whitened` keep 0.71 to 0.82 of the native success. In
  the gate they keep 0.96 to 1.00.
- Question 2: yes at this weight, with a cost. The pusher and the gripper of arm off lose 0.04
  to 0.09 of own task success against the gate.
- Question 3: no steady difference between the arms. Under `rotation_k`, arm off is equal or
  higher (0.322 and 0.410 against 0.303 and 0.303). This is the reverse of the two pilots.
- A reading, not a test: the anchor fills about 28 directions with variance, and the two robots
  share 2 of them. The note at the end of section 4.4 names this risk. Its next variant is an
  anchor on a latent with few dimensions. No such run is planned yet.

#### 4.3.2 Result: weight 0.05, seed 0 (ended 2026-12-09, 23:28)

No job failure. The pusher fails rule G1 in both arms, so the job makes no swap at this weight,
as in the gate. Tables: `explore/runs_anchor/w0.05/summary_machine1.txt`.

Own task, search success (gate, seed 0, in brackets): pusher on 0.299 (0.939), pusher off 0.520
(0.933), gripper on 0.967 (0.999), gripper off 0.993 (0.998). The limit of rule G1 is 0.7. The
anchor term ends at 0.66 to 0.82, and the participation ratio in the training log is about 29.

Position read, median error in m, P to G / G to P:

| Arm | `rotation_k4` | ridge | mean (no information) | native | Shared directions |
|---|---|---|---|---|---|
| on | 0.986 / 0.609 | 0.915 / 0.578 | 1.267 / 1.306 | 0.112 / 0.160 | 0 |
| off | 0.720 / 0.581 | 0.647 / 0.472 | 1.278 / 1.286 | 0.114 / 0.203 | 0 |

- Question 2: no at this weight. The pusher loses its own task in both arms.
- The maps get much worse. The ridge map reads the box at 0.47 to 0.92 m. It gives 0.26 m at
  weight 0.005 and 0.10 m in the gate. Each robot still reads the box from its own latent
  (0.11 to 0.20 m).
- The two latents share no direction by the rule of the align step (2 at weight 0.005, 3 in the
  gate).
- So a stronger anchor moves the two latents apart. The trend with the weight has the wrong
  direction for question 1. A larger weight is not a variant to try.

Experiment A on seed 0, both weights: the anchor on the full latent in training does not lead
to the registered rotation, and it costs the linear maps and the own task of the pusher. Seed 1
runs on the second machine (section 5.2). The open variant is the anchor on a latent with few
dimensions (end of section 4.4). No such run is planned yet.

### 4.4 Experiment B: the anchor after training (`explore/noise_key.py`)

No robot trains again. For each robot of an existing pair, a small flow model learns the map
between its latent and Gaussian noise, from scenes of that robot alone. Then one rotation between
the two noise spaces is fit on paired scenes. A goal goes: latent of A, noise of A, rotation,
noise of B, latent of B.

- Input: one pairs file of `scripts/pairs.py`. It runs on the CPU.
- Output: the position read of the mapped goal on the report scenes, next to `rotation`,
  `whitened`, and `ridge` on the same split, and the same numbers for 8 to 4,000 paired scenes.
- Question 1: does the noise key reach the ridge map?
- Question 2: does it need fewer paired scenes than the ridge map?
- Question 3: with no fitted rotation (identity between the noise spaces) it must fail. This row
  tests the correction of section 4.2.
- If the offline read passes, the next step is the swap with this map. That needs a new map
  kind in the swap script and is not built yet.

First result (2026-12-09, the gate pairs of seed 0, arms on and off; tables in
`explore/out/noise_key/gate/` and `explore/out/noise_key/self_test.txt`). Two reviewers checked
the script and the reading. They found no arithmetic defect and no leak of the report scenes.
They corrected the reading, and the script now holds the rows that they asked for.

Median error of the box position on the report scenes, arm on, pusher to gripper / gripper to pusher:

| Map | Error (m) |
|---|---|
| native read of the recipient | 0.06 / 0.08 |
| ridge on the 32 dimensions | 0.11 / 0.10 |
| registered `whitened` map of the gate | 0.10 / 0.10 |
| ridge inside the whitened space, 8 dimensions | 0.14 / 0.11 |
| whitening, then a rotation on the 3 shared directions, 8 dimensions | 0.15 / 0.13 |
| whitening, then a rotation on all 4 to 8 dimensions | 0.17 to 0.31 / 0.14 to 0.17 |
| noise key (flow, then a rotation), 4 to 8 dimensions | 0.28 to 0.41 / 0.23 to 0.38 |
| noise key, rotation on the 3 shared directions | 0.25 to 0.32 / 0.22 to 0.36 |
| registered `rotation_k`, best k; all 31 dimensions | 0.39 / 0.38; 0.53 / 0.41 |
| controls: signs only; a random rotation; no rotation | 0.94 / 0.88; about 1.1; 2.2 to 2.4 |

- Question 1: no. The flow is a cost. The noise key is worse than the whitening in every row,
  and its extra error grows with the number of dimensions. More flow training does not help.
- The useful part is the stage without pairs. After a whitening of each robot alone, a rotation
  on the directions that both robots share is close to a ridge map in the same space. The two
  robots share about 3 directions (singular values 1.0, 0.99, 0.90, then 0.31 and below).
- Question 2: no. With the weight chosen inside the n pairs and 5 random subsets for each n, the
  ridge map on the raw latents is the best map at every pair count from 8 to 4,000. No whitened
  map and no rotation needs fewer pairs. One early number of a reviewer suggested a saving at 8
  pairs; it did not repeat. At 8 pairs the spread between subsets is large.
- Question 3: the row cannot answer it. The row "no fitted rotation" fails (2.2 to 2.4 m), but a
  plain whitening without a rotation fails as badly. The two PCA frames differ in sign and in
  the mix inside the shared directions. The flow has no part in that failure. A real test needs
  a pair where one latent is a known rotation of the other.
- The pusher latent mixes the robot position into its largest directions. The gripper latent has
  almost two dimensions. That is why no number of dimensions fits both robots.
- The arm off pair gives the same picture.
- So experiment B does not support the noise key. It supports a weaker statement: the shape of
  each latent can be removed without pairs, and then a rotation on the shared directions is
  close to a linear map. It does not support "a rotation needs fewer paired scenes".

Note for experiment A: this result is a reason to expect that the anchor helps the registered
`rotation_k`, because `rotation_k` keeps the largest shared directions and the anchor does the
whitening during training. The risk is the unshared content: an anchor on all 31 free dimensions
makes it as large as the shared content. If the rotation then fails, the next variant is an
anchor on a latent with few dimensions, not a larger weight.

Second result (2026-12-09, 23:42): experiment B on the four pairs files of experiment A (seed 0,
weights 0.005 and 0.05, arms on and off). Tables: `explore/out/noise_key/w0.005/` and
`explore/out/noise_key/w0.05/`.

Median error of the box position on the report scenes, pusher to gripper / gripper to pusher:

| Pairs | ridge | registered `whitened` | whitening and rotation, 8 dimensions | noise key, 8 dimensions | native | no information |
|---|---|---|---|---|---|---|
| gate, arm on | 0.11 / 0.10 | 0.10 / 0.10 | 0.17 / 0.14 | 0.41 / 0.38 | 0.06 / 0.08 | 1.27 / 1.28 |
| anchor 0.005, arm on | 0.26 / 0.27 | 0.25 / 0.27 | 0.81 / 0.65 | 1.06 / 0.81 | 0.09 / 0.12 | 1.28 / 1.28 |
| anchor 0.005, arm off | 0.28 / 0.26 | 0.27 / 0.26 | 0.69 / 0.53 | 0.76 / 0.66 | 0.13 / 0.15 | 1.27 / 1.28 |
| anchor 0.05, arm on | 0.92 / 0.58 | 0.92 / 0.58 | 1.02 / 0.84 | 1.07 / 0.92 | 0.11 / 0.16 | 1.26 / 1.30 |
| anchor 0.05, arm off | 0.65 / 0.46 | 0.64 / 0.46 | 0.83 / 0.66 | 0.87 / 0.74 | 0.11 / 0.20 | 1.28 / 1.29 |

- On the anchor latents the noise key is close to the map without information. It is worse than
  the ridge map in every row, and it is not better than the whitening without the flow.
- The largest directions of an anchor latent hold little shared content. The three largest
  singular values of the whitened cross covariance (8 dimensions) are 1.04, 0.99, 0.90 in the
  gate. They are 0.71, 0.54, 0.23 at weight 0.005 and 0.55, 0.45, 0.21 at weight 0.05 (arm on).
- So the anchor in training does not prepare the latents for the noise key. Both halves of the
  pivot give no support on this seed: the anchor in training (experiment A) and the anchor
  after training (experiment B).

### 4.5 Deployment

`explore/run_pivot.sh` waits until both pilots of section 2 end. Then it starts experiment A on
the free GPU, and runs experiment B on the two cross-form pairs files of the gate for seed 0 and
on the new pairs files. Its state is in `explore/runs_anchor/pivot_status`. It needs no person at the keyboard.

Rough cost on one RTX 5090: experiment A has 8 trainings with frozen backbones, then the pairs
and the swaps; less than a day. Experiment B takes minutes for each pairs file.

Experiment A started on 2026-12-09 at 18:03. Its gripper lane failed in the first second with
`FileExistsError`: the two lanes made the link to `runs/step0` in the same moment. Commit
`60884cd` corrects `explore/run_anchor.py`. The job started again at 18:07 with both lanes,
and each training starts at step 0. The second machine needs commit `60884cd` or later for
experiment A. Experiment C has no such link.

### 4.6 What the pivot can claim

If it works: "Two robots of different form that train apart, each with a world model whose
latent has a Gaussian anchor, exchange goals through one rotation." The world model stays the
subject. The closest prior work is the theory of arXiv 2605.26379; our part is the test across
two robot forms with a goal handover in closed loop.

If the rotation works with the anchor in both arms, the anchor is the cause and not the
prediction loss. H2 then has to change or go. Decide this before the next registered plan.

### 4.7 Experiment C: the anchor with a shared camera and with an own camera

Munish asked for this code on 2026-12-09, for the second machine. It is the pilot with the encoder
from random weights (section 2) again, with the anchor term of experiment A. One job holds both
camera settings.

- Robots, for each arm: the pusher with the shared top-down camera (12,000 steps), the gripper
  with the shared camera (3,000 steps), and the gripper with a camera of its own (3,000 steps).
  The own camera is `--view side`: turned 90 degrees, tilt 0.6.
- Two pairs for each arm. Pusher with `gripper_...`: no own camera. Pusher with
  `side_gripper_...`: own camera. One pusher run serves both pairs.
- The anchor gradient goes through the features. So the anchor moves the encoder too.
- The job needs no step 0, no PCA file, and no offline file of the gate. Each run collects its
  own scene file.
- Each arm trains and gives its result before the next arm trains.
- Then the registered pipeline, unchanged: own task, pairs, maps, swaps. Last, the maps of the
  first weights (the control without training).
- Files: `explore/runs_scratch_anchor/w<weight>/`. Job: `explore/run_scratch_anchor.sh`.
  Launcher: `explore/run_scratch_anchor.py`. Result lines: `bash explore/summary.sh <folder>`.

**What the anchor can add, and its control.** When each latent has the shape of the anchor, the
registered `rotation_k` map and the `whitened` map are the same map. `whitened` needs no anchor
and no pair for its first step: each robot whitens its own latent with its own scenes. In the
pilot without the anchor, `whitened` already keeps the swap success with the shared camera (0.99
against 1.00 native, arm on). So the anchor cannot beat `whitened`. It moves the whitening step
into training, and it can change what the latent holds. The control for each number of this job
is therefore `whitened` and `ridge` of the pilot without the anchor, not `rotation_k` of that
pilot. The anchor also does not make two latents correspond: it fixes the shape of each one. A
rotation is enough only if both latents hold the same content in a linear form.

**The weight.** The first weight is 0.005. Measured at the first weights, with the 256 rows of
one update (512 latent rows for the term): the term is 23 to 31. Its gradient is 200 to 650
times the gradient of all other terms on `E_w`. On the encoder weights it is 235 times (gripper,
shared camera), 328 times (gripper, own camera), and 1,134 times (pusher). So 0.005 gives the
encoder an anchor gradient 1.2 to 5.7 times the other terms at the start. The term is about 0.63
(plus or minus 0.08) for a latent with the shape of the anchor, and 20 to 61 for a trained pilot
run without the anchor.

No rule fixes the run after the first one. After the first `all done`, the authors choose:
weight 0 on the same machine (the exact baseline), a second seed, or another weight (0.05 if the
`anchor` value stays far above 0.63, 0.0005 if a robot fails rule G1). A choice that follows a
result must say so in each write-up.

**The baseline.** It is the pilot without the anchor on the first machine (`explore/runs_scratch/`,
seed 0, the same code, the same first weights). Section 3.1 has its complete result. In short:
the rotation reads the box position at 0.40 to 0.42 m in arm on with either camera, and the
ridge map and the `whitened` map at 0.07 to 0.11 m. Swap, search success in arm on: rotation
0.32 to 0.34 (pusher to gripper) and 0.62 to 0.63 (gripper to pusher), ridge and `whitened`
0.93 to 0.99, the robot itself 0.92 to 1.00. So without the anchor, `whitened` already hands
goals over across two cameras as well as the ridge map does. The baseline has limits: one seed,
another machine, and a GPU run does not repeat bit for bit. So only a large difference counts.
`WEIGHTS="0"` on the second machine removes the machine difference. Only more seeds give the
spread between runs.

**The pixel controls** (`explore/out/pixel_control.txt`). With the own camera a rotation reads the
box position at 0.34 m from raw pixels and at 0.43 to 0.64 m from the encoder at first weights.
A ridge map reads 0.11 to 0.15 m and 0.16 to 0.32 m. These numbers come from encoder features
after a PCA, not from z_w. The maps of the first weights at the end of the job give the control
in z_w.

**The own camera is also a weaker camera.** Only 39 percent of its picture shows the arena, and
the far edge has far fewer pixels than the near edge. At first weights the gripper reads its own
box position at 0.17 to 0.25 m with the own camera, against 0.09 to 0.11 m with the shared
camera. So compare each map with `native` and `ridge` of the same pair. Do not compare the two
camera settings by their raw numbers.

- Question C1: with the own camera, does `rotation_k` with the anchor reach `whitened` and
  `ridge` of the pilot without the anchor, in the position read and in the swap success?
- Question C2: does each robot pass rule G1, and does the encoder still learn? The encoder drift
  of the pilot is 1.14 to 1.41. A drift far below that leaves a simpler cause open: the anchor
  holds the encoder near its first weights, and with the shared camera the first weights already
  relate the two robots.
- Question C3: does the arm on differ from the arm off? A missing difference is weak evidence.
  The anchor gradient is the same in both arms, and it makes the part of the world model loss
  smaller.
- Question C4: the same with the shared camera. There a pass follows from "`whitened` works", so
  it tests the mechanism only.

Checks done on 2026-12-09: the five step kinds pass a CPU smoke test through the launcher, also
in a fresh clone. The job script passes a flow test (order of steps, rule failure, failed lane,
restart, lock, stop). Weight 0 trains bit for bit the same weights as the trainer alone, on the
CPU. Two reviewers told to refute read the code and this section, and their findings are in this
text. No full run on a GPU exists yet. The first minutes of the first training on the second
machine are that test.

Limits: one seed. The limit of section 4.3 on Adam holds here too.

#### 4.7.1 Result: weight 0.005, seed 0, second machine (ended 2026-12-10, 04:02)

No job failure. All six runs fail rule G1, so the job makes no swap. Tables:
`explore/runs_scratch_anchor/w0.005/summary_machine2.txt`.

- Own task, search success: 0.008 to 0.044 in all six runs. Without the anchor the same runs
  give 0.90 to 1.00 (section 3.1, and weight 0 of this job).
- The anchor term ends at 1.6 to 3.6 and does not reach its floor of about 0.63. The
  participation ratio is 18 to 25 (2.1 to 6.3 at weight 0).
- Position read, median error: each robot reads the box from its own latent at 0.86 to 1.24 m. A
  map without information gives 1.26 to 1.41 m. At the first weights the own read is 0.12 to
  0.24 m. So the training with the anchor removes the box position that the encoder holds at its
  first weights.
- The pairs share 0 directions after the training (3 and 2 at the first weights).
- Question C2: no. Questions C1, C3, and C4 have no answer at this weight.
- Limit: the weight 0.005 comes from a measurement with frozen backbones (section 4.3). For an
  encoder that trains it is too strong. No lower weight is tested.

Weight 0 of the same job, arm on (done 2026-12-10, 07:00), repeats section 3.1 on a second
machine. Swap, search success, pusher to gripper and gripper to pusher: `rotation_k` 0.317 and
0.601 with the shared camera, 0.326 and 0.547 with the own camera; ridge 0.992 and 0.902, 0.981
and 0.893. Own task: 1.000, 0.895, 0.998. Arm off runs.

#### 4.7.2 Result: weight 0, seed 0, second machine (ended 2026-12-10, 10:01)

Experiment C with a trained encoder and no anchor. Files: `explore/runs_scratch_anchor/w0/`
(`summary_machine2.txt` and the JSON files). No rule failed. This is the control of section 4.7.1.

Own task, search success: gripper 1.000 (on) and 1.000 (off), pusher 0.895 (on) and 0.781 (off), side
gripper 0.998 (on) and 0.997 (off).

Swap, search success on the report seeds. "Shared" is the pair pusher and gripper with one camera.
"Own" is the pair pusher and side gripper, each with its own camera.

| Arm | Camera | Direction | `rotation_k` | ridge | `whitened` | native | kept by rotation | kept by ridge |
|---|---|---|---|---|---|---|---|---|
| on | shared | P to G | 0.317 | 0.992 | 0.992 | 1.000 | 0.32 | 0.99 |
| on | shared | G to P | 0.601 | 0.902 | 0.900 | 0.895 | 0.67 | 1.01 |
| on | own | P to G | 0.326 | 0.981 | 0.981 | 0.998 | 0.33 | 0.98 |
| on | own | G to P | 0.547 | 0.893 | 0.890 | 0.895 | 0.61 | 1.00 |
| off | shared | P to G | 0.255 | 0.984 | 0.985 | 1.000 | 0.26 | 0.98 |
| off | shared | G to P | 0.396 | 0.781 | 0.774 | 0.781 | 0.51 | 1.00 |
| off | own | P to G | 0.273 | 0.988 | 0.988 | 0.997 | 0.27 | 0.99 |
| off | own | G to P | 0.393 | 0.785 | 0.762 | 0.781 | 0.50 | 1.01 |

Shared directions: 3 to 4 paired in every pair. Position read through ridge: 0.08 to 0.12 m, close to
the read of the own latent (0.04 to 0.10 m).

Reading.

- With a trained encoder and no anchor, a linear map (ridge, `whitened`) keeps the full native success
  in all eight cases. The plain rotation keeps 0.26 to 0.67.
- The own camera does not lower the result against the shared camera.
- Arm on is above arm off for the plain rotation in all four comparisons: 0.32 against 0.26, 0.67
  against 0.51, 0.33 against 0.27, 0.61 against 0.50 (share of native). This is in the direction of the
  narrow form of H2 (prediction helps the plain rotation). It is one seed and no claim.
- Experiment C as a whole: the anchor at weight 0.005 removes the task itself when the encoder trains
  (section 4.7.1: all six runs fail rule G1). Without the anchor the task and the linear handover
  are whole.

### 4.8 Test: the anchor on a latent with few free directions (`explore/small.py`)

Reason. Sections 4.3.1, 4.3.2, and 4.7.1 show one trend: the stronger the anchor, the less the
two robots agree. The reading: the anchor fills about 28 directions with variance, the robots
share 3 of them, and content that only one robot holds takes the other directions. This test
checks a prediction of that reading. If z_w has only as many free directions as the shared
content, the anchor has no room for other content, and the registered rotation works.

Design.

- `SmallNets` is `Nets` with one change. E_w and f_w end in R outputs, and a fixed matrix places
  them in a subspace of the 32 dimensions. z_w keeps its size and its LayerNorm, so own_task,
  pairs, align, and swap run unchanged. The subspace is the same fixed one for every run and
  holds no information about a robot.
- The anchor term of section 4.3 reads the R coordinates, so "isotropic" means isotropic inside
  the subspace.
- All else as experiment A: frozen backbones, the train arguments of the gate, seed 0. Arm on only.
- Configurations, in this order: R = 4 with weight 0.005, R = 4 with weight 0, R = 8 with weight
  0.005, R = 8 with weight 0. Why 4: the robots share 3 directions in the gate, and z_w lies on a
  sphere, so 4 linear directions give 3 free ones. Why weight 0: it separates the effect of the
  size from the effect of the anchor.
- Job `explore/run_small.sh`, launcher `explore/run_small.py`, files
  `explore/runs_small/r<R>_w<W>/`. No file of `scripts/` or `src/` changes, so a pull does not
  change a job of the second machine.
- Read a result with `bash explore/summary.sh explore/runs_small/r4_w0.005`.

Questions.

- S1: does each robot pass rule G1 with R free directions?
- S2: with the anchor and R = 4, does `rotation_k` keep the native success, as ridge does in the gate?
- S3: is that from the anchor or from the size? Weight 0 at the same R answers it.
- S4: does the kept part fall from R = 4 to R = 8 to 31? With 31 it is 0.31 to 0.46 (section 4.3.1).

Limits.

- The LayerNorm keeps z_w on a sphere. With R = 4 that sphere has 3 dimensions, and a Gaussian
  shape in 4 directions cannot be reached. The anchor then pushes the latent to cover the sphere.
- The weight 0.005 comes from the measurement with 31 free directions.
- Two robots that each spread the same content over a sphere can differ by more than a
  rotation. No source of section 4.9 says which outcome to expect.
- Seed 0 only. Rule P2 (participation at least 2) can fail at weight 0.

Checks done before the start, all on the CPU: unit checks of `SmallNets` (subspace, rank, norm,
the floor of the anchor term, a checkpoint does not load into `Nets` or into another rank); the
six step kinds in smoke mode through the launcher; a flow test of the job script (rule failure,
failed lane, restart, lock, bad CONFIGS entry). No full GPU run exists before the start.

#### 4.8.1 Result: rank 4, weight 0.005, seed 0 (ended 2026-12-10, 09:34)

Arm on. Files: `explore/runs_small/r4_w0.005/` (`summary_machine1.txt` and the JSON files). No rule failed.

Training. The anchor term ends at 5.94 (pusher) and 4.92 (gripper). Its floor for rank 4 is about 0.74.
The anchor does not reach its shape at this weight, which is the limit that section 4.8 names (the
LayerNorm holds the latent on a sphere). Participation is 3.98 and 3.95 of 4.

Correction of 2026-12-10, 13:15. The value 0.74 is one draw of a Gaussian batch, and the latent
cannot have that shape. The lowest value that the latent can reach is that of a uniform batch on the
sphere. For the 512 rows of the anchor term it is 5.0 at rank 4 (sd 0.3 over 40 draws), 1.56 at rank
8, and 0.64 with 31 directions. So the gripper is at this floor and the pusher is 0.9 above it. The
anchor did reach the shape that the sphere allows. The answers below do not change.

| Measure | Pusher | Gripper |
|---|---|---|
| Own task, search | 0.771 [0.749, 0.792] | 0.992 [0.988, 0.996] |
| Own task, policy mean | 0.318 | 0.993 |
| Position read of its own latent, median (m) | 0.474 | 0.092 |

Shared directions: 0 paired, 0 reverse.

Position read through the map, median (m). P to G: rotation 0.681, ridge 0.804, map without information
1.486. G to P: rotation 0.476, ridge 0.432, map without information 1.311.

Swap, search success on the report seeds:

| Direction | `rotation_k` | ridge | `whitened` | oracle | native | kept by rotation | kept by ridge |
|---|---|---|---|---|---|---|---|
| P to G | 0.278 (k = 4) | 0.262 | 0.261 | 0.960 | 0.992 | 0.28 | 0.26 |
| G to P | 0.393 (k = 2) | 0.381 | 0.422 | 0.503 | 0.771 | 0.51 | 0.49 |

Controls (P to G, G to P): identity 0.087 and 0.124, random 0.056 and 0.179, shuffled 0.101 and 0.102,
mean 0.125 and 0.127.

Answers to the questions of section 4.8:

- S1: yes. Each robot passes rule G1. The pusher is near the limit: 0.771 with the search and 0.318
  with the policy mean. Its latent reads the box position at 0.47 m only.
- S2: no. `rotation_k` keeps 0.28 and 0.51 of the native success. The rotation is equal to ridge and
  to `whitened` now, but ridge fell to the level of the rotation. The rotation did not rise. With 31
  free directions and this weight, ridge kept 0.71 to 0.82 (section 4.3.1).
- S3 and S4: open. Weight 0 at rank 4 runs now. Rank 8 follows.

Reading. The prediction of section 4.8 (the rotation works on a latent with no room for content of
one robot only) does not hold at rank 4 with the anchor. No linear map hands the goal over well, so
the family of the map is not the limit. The two latents share no content that a linear map reads
(0 shared directions). The oracle of G to P reaches 0.503 only, so the pusher uses even an exact goal
latent badly at this rank. The control at weight 0 decides between two causes: the anchor, or the
size of the latent. This is one seed and no claim.

#### 4.8.2 Result: rank 4, weight 0, seed 0 (ended 2026-12-10, 11:20)

Arm on. Files: `explore/runs_small/r4_w0/` (`summary_machine1.txt` and the JSON files). One rule
failed: P2 for the pusher (participation 1.95, threshold 2). Section 4.8 names this risk. Each robot
passes rule G1. The job continues after a rule failure, so all steps of this part ran.

Training. No anchor acts at weight 0. The anchor term is measured only and ends at 27.4 (pusher) and
25.0 (gripper). Participation is 1.95 and 2.19 of 4. With the anchor it was 3.98 and 3.95.

| Measure | Pusher | Gripper |
|---|---|---|
| Own task, search | 0.919 [0.905, 0.932] | 0.893 [0.878, 0.909] |
| Own task, policy mean | 0.505 | 0.999 |
| Position read of its own latent, median (m) | 0.171 | 0.074 |

The search of the gripper is below its policy mean (0.893 against 0.999). With the anchor at this rank
the two were equal (0.992 and 0.993).

Shared directions: 2 paired, 0 reverse.

Position read through the map, median (m). P to G: rotation 0.638, ridge 0.175, map without information
1.268. G to P: rotation 0.519, ridge 0.091, map without information 1.270.

Swap, search success on the report seeds. The rows below the first two repeat earlier results of seed
0, arm on, for comparison (section 4.8.1 and section 4.3.1).

| Run | Direction | `rotation_k` | ridge | `whitened` | oracle | native | kept by rotation | kept by ridge |
|---|---|---|---|---|---|---|---|---|
| rank 4, weight 0 | P to G | 0.285 (k = 2) | 0.801 | 0.802 | 0.893 | 0.893 | 0.32 | 0.90 |
| rank 4, weight 0 | G to P | 0.715 (k = 2) | 0.950 | 0.947 | 0.956 | 0.919 | 0.78 | 1.03 |
| rank 4, weight 0.005 | P to G | 0.278 | 0.262 | 0.261 | 0.960 | 0.992 | 0.28 | 0.26 |
| rank 4, weight 0.005 | G to P | 0.393 | 0.381 | 0.422 | 0.503 | 0.771 | 0.51 | 0.49 |
| 31 directions, weight 0 (gate) | P to G | 0.354 | 0.986 | 0.987 | 1.000 | 0.999 | 0.35 | 0.99 |
| 31 directions, weight 0 (gate) | G to P | 0.544 | 0.908 | 0.902 | 0.940 | 0.939 | 0.58 | 0.97 |
| 31 directions, weight 0.005 | P to G | 0.303 | 0.769 | 0.766 | 0.992 | 0.986 | 0.31 | 0.78 |
| 31 directions, weight 0.005 | G to P | 0.303 | 0.633 | 0.635 | 0.837 | 0.846 | 0.36 | 0.75 |

Controls of this run (P to G, G to P): identity 0.022 and 0.008, random 0.062 and 0.141, shuffled 0.091
and 0.176, mean 0.071 and 0.132.

Answers to the questions of section 4.8:

- S1: each robot passes rule G1 (0.919 and 0.893). Rule P2 fails for the pusher at weight 0.
- S2: stays no (section 4.8.1).
- S3: the anchor, not the size. At rank 4 with no anchor, ridge keeps 0.90 and 1.03 of the native
  success, and `whitened` is equal to ridge. With the anchor at the same rank they keep 0.26 and 0.49.
  The rotation is not higher with the anchor: 0.28 and 0.51 against 0.32 and 0.78.
- S4: open until rank 8 ends. At weight 0 the rotation keeps 0.32 and 0.78 at rank 4 and 0.35 and 0.58
  with 31 directions. Only G to P is higher at rank 4.

Reading.

- The anchor is the cause of the loss at rank 4. The trend is the one of 31 directions (ridge keeps
  0.99 and 0.97 with no anchor, 0.78 and 0.75 with the anchor), and it is stronger on the small latent.
- With no anchor, the small latent keeps the linear handover. The two latents share 2 directions, and
  each latent uses about 2 of its 4 directions.
- The small size does not make the rotation work from P to G (0.32). From G to P the rotation keeps
  0.78, against 0.58 in the gate. Rank 8 at weight 0 and more seeds can show if this holds.
- The small latent with no anchor has a cost. Rule P2 fails for the pusher, and the search of the
  gripper is 0.11 below its policy mean.
- This is one seed and no claim.

#### 4.8.3 Result: rank 8, weight 0.005, seed 0 (ended 2026-12-10, 13:06)

Arm on. Files: `explore/runs_small/r8_w0.005/` (`summary_machine1.txt` and the JSON files). No rule failed.

Training. The anchor term ends at 2.65 (pusher) and 1.52 (gripper). The floor on the sphere is 1.56 at
rank 8 (see the correction in section 4.8.1), so the gripper is at the floor and the pusher is 1.1
above it. Participation is 7.16 and 7.78 of 8.

| Measure | Pusher | Gripper |
|---|---|---|
| Own task, search | 0.975 [0.967, 0.982] | 0.965 [0.955, 0.974] |
| Own task, policy mean | 0.717 | 0.997 |
| Position read of its own latent, median (m) | 0.136 | 0.078 |

Shared directions: 2 paired, 0 reverse.

Position read through the map, median (m). P to G: `rotation_k4` 0.739, full rotation 0.653, ridge
0.529, map without information 1.298. G to P: `rotation_k4` 0.337, full rotation 0.534, ridge 0.285,
map without information 1.268.

Swap, search success on the report seeds (1536 episodes for each value):

| Direction | `rotation_k` | ridge | `whitened` | oracle | native | kept by rotation | kept by ridge |
|---|---|---|---|---|---|---|---|
| P to G | 0.368 (k = 4) | 0.532 | 0.531 | 0.924 | 0.965 | 0.38 | 0.55 |
| G to P | 0.838 (k = 4) | 0.923 | 0.920 | 0.980 | 0.975 | 0.86 | 0.95 |

Controls (P to G, G to P): identity 0.111 and 0.111, random 0.073 and 0.106, shuffled 0.077 and 0.096,
mean 0.066 and 0.112.

The rotation against k, search success. The selection seeds chose k = 4 in both directions (0.372 and
0.825 on the selection seeds).

| Direction | k = 2 | k = 3 | k = 4 | k = 6 | k = 8 | k = 16 | k = 31 |
|---|---|---|---|---|---|---|---|
| P to G | 0.292 | 0.334 | 0.368 | 0.361 | 0.326 | 0.326 | 0.326 |
| G to P | 0.704 | 0.771 | 0.838 | 0.699 | 0.395 | 0.391 | 0.393 |

Retention as `PLAN.md` defines it (success above the map `mean`, as a part of native above `mean`), for
`rotation_k` and ridge, seed 0, arm on:

| Run | P to G rotation | P to G ridge | G to P rotation | G to P ridge |
|---|---|---|---|---|
| rank 4, weight 0.005 | 0.18 | 0.16 | 0.41 | 0.39 |
| rank 4, weight 0 | 0.26 | 0.89 | 0.74 | 1.04 |
| rank 8, weight 0.005 | 0.34 | 0.52 | 0.84 | 0.94 |

Answers to the questions of section 4.8:

- S1: yes. Each robot passes rule G1 (0.975 and 0.965) and rule P2.
- S2 at rank 8: in one direction. From G to P, `rotation_k` keeps 0.86 of the native success, and ridge
  keeps 0.95. From P to G, `rotation_k` keeps 0.38 and ridge 0.55.
- S3 at rank 8: open. Weight 0 at rank 8 runs now.
- S4: no steady fall. With the anchor, the rotation keeps 0.28 and 0.51 at rank 4, 0.38 and 0.86 at rank
  8, and 0.31 and 0.36 with 31 directions.

Reading.

- The value 0.838 from G to P is above every `rotation_k` value of section 4.3.1 (0.30 to 0.60), of
  section 4.7.2 (0.26 to 0.60), and of section 4.8.2 (0.29 and 0.72). It needs the cut to k = 4: the
  rotation of all directions keeps 0.40.
- The rise at small k is one of the three signs of failure mode G of `PLAN.md` (the body in `z_w`). The
  other two signs are absent in the align step: it finds 0 reverse directions.
- The two directions differ. The pusher uses a goal of the gripper well, and the gripper uses a goal of
  the pusher badly, also with ridge (0.55). The position read through the rotation is 0.34 m from G to P
  and 0.74 m from P to G.
- The G to P value is not from the anchor alone. With no anchor, rank 4 already keeps 0.78 from G to P
  (section 4.8.2) and the gate keeps 0.58. The control at rank 8 with weight 0 separates the anchor from
  the size.
- The position rule of the registered test does not hold here: the read through `rotation_k` is 2.5
  times (G to P) and 9.5 times (P to G) the native read, and the limit is 2 times.
- This is one seed, one direction, and no claim.

#### 4.8.4 Result: rank 8, weight 0, seed 0 (ended 2026-12-10, 14:53), and the four parts together

Arm on. Files: `explore/runs_small/r8_w0/` (`summary_machine1.txt` and the JSON files). No rule failed.
The job ended with the line `job done`.

Training. No anchor acts at weight 0. The anchor term is measured only and ends at 13.2 (pusher) and
38.6 (gripper). Participation is 5.05 and 2.32 of 8. With the anchor it was 7.16 and 7.78.

| Measure | Pusher | Gripper |
|---|---|---|
| Own task, search | 0.980 [0.973, 0.986] | 1.000 [1.000, 1.000] |
| Own task, policy mean | 0.808 | 1.000 |
| Position read of its own latent, median (m) | 0.108 | 0.065 |

Shared directions: 2 paired, 0 reverse.

Position read through the map, median (m). P to G: `rotation_k4` 0.751, full rotation 0.858, ridge
0.139, map without information 1.266. G to P: `rotation_k4` 0.922, full rotation 0.913, ridge 0.207,
map without information 1.290.

Swap, search success on the report seeds (1536 episodes for each value):

| Direction | `rotation_k` | ridge | `whitened` | oracle | native | kept by rotation | kept by ridge |
|---|---|---|---|---|---|---|---|
| P to G | 0.185 (k = 2) | 0.982 | 0.984 | 1.000 | 1.000 | 0.19 | 0.98 |
| G to P | 0.329 (k = 31) | 0.910 | 0.926 | 0.971 | 0.980 | 0.34 | 0.93 |

Controls (P to G, G to P): identity 0.021 and 0.072, random 0.072 and 0.092, shuffled 0.091 and 0.127,
mean 0.073 and 0.118.

The rotation against k, search success:

| Direction | k = 2 | k = 3 | k = 4 | k = 6 | k = 8 | k = 16 | k = 31 |
|---|---|---|---|---|---|---|---|
| P to G | 0.185 | 0.185 | 0.182 | 0.150 | 0.141 | 0.140 | 0.141 |
| G to P | 0.309 | 0.323 | 0.330 | 0.322 | 0.323 | 0.326 | 0.329 |

Retention as `PLAN.md` defines it: `rotation_k` 0.12 (P to G) and 0.25 (G to P), ridge 0.98 and 0.92.

The four parts together, with the two runs of 31 directions (section 4.3.1). Seed 0, arm on. Each
value is the search success through the map as a part of the native search success.

| Free directions | Anchor weight | Rotation, P to G | Rotation, G to P | Ridge, P to G | Ridge, G to P | Shared directions | Participation, P and G |
|---|---|---|---|---|---|---|---|
| 4 | 0 | 0.32 | 0.78 | 0.90 | 1.03 | 2 | 1.95 and 2.19 |
| 4 | 0.005 | 0.28 | 0.51 | 0.26 | 0.49 | 0 | 3.98 and 3.95 |
| 8 | 0 | 0.19 | 0.34 | 0.98 | 0.93 | 2 | 5.05 and 2.32 |
| 8 | 0.005 | 0.38 | 0.86 | 0.55 | 0.95 | 2 | 7.16 and 7.78 |
| 31 | 0 (gate) | 0.35 | 0.58 | 0.99 | 0.97 | 3 | about 6 and 2.5 (section 1) |
| 31 | 0.005 | 0.31 | 0.36 | 0.78 | 0.75 | 2 | about 28 |

Answers to the questions of section 4.8:

- S1: yes at rank 8, with and with no anchor. At rank 4 rule G1 passes, and rule P2 fails for the
  pusher with no anchor.
- S2: no at rank 4. At rank 8 the rotation keeps 0.86 from G to P and 0.38 from P to G.
- S3: at rank 4 the anchor lowers the rotation and ridge. At rank 8 the anchor raises the rotation in
  both directions (0.19 to 0.38, and 0.34 to 0.86).
- S4: no steady trend over the number of free directions, at either weight.

Reading.

- Rank 8 is the first setting in which the anchor raises the registered rotation. From G to P the
  rise is from 0.34 to 0.86.
- The effect is not steady. At rank 4 and with 31 directions the anchor lowers the rotation or leaves
  it equal.
- The runs with no anchor differ much from each other from G to P: 0.78, 0.34, and 0.58. Each cell is
  one training run. So two runs that differ only in the size can differ as much as the two runs of
  rank 8 differ. One seed cannot separate an effect of the anchor from the difference between runs.
- The anchor lowers ridge in five of the six comparisons. The exception is G to P at rank 8 (0.93 to
  0.95).
- The prediction of section 4.8 fails at rank 4, the rank that it named. It holds in one direction at
  rank 8.
- A guess, not a test: at rank 4 the sphere is far from a Gaussian shape (floor 5.0), and at rank 8 it
  is nearer (floor 1.56, against 0.64 with 31 directions). The anchor then asks for less distortion.
- The run that decides: seeds 1 and 2 of rank 8 with both weights (four runs of about 1 h 47 min).
  Without them the value 0.86 supports nothing.
- This is one seed and no claim.

#### 4.8.5 Seeds 1 and 2 at rank 8 (started 2026-12-10, 15:04)

Reason. On seed 0 the anchor raises the registered rotation at rank 8 (section 4.8.4). One seed cannot
separate this from the difference between two training runs.

Design.

- The job of section 4.8 with `CONFIGS="8:0.005 8:0"` and `ARMS=on`. It runs first with `SEEDS=1` and
  then with `SEEDS=2`. So the two weights of seed 1 end first, after about 3 h 35 min. The whole job
  takes about 7 h 10 min.
- Nothing else changes: frozen backbones, the train arguments of the gate, selection seeds 2000 to
  2005, report seeds 3000 to 3005. No file of the repository changes.
- Files: `explore/runs_small/r8_w0.005/` and `explore/runs_small/r8_w0/`, with `_s1` and `_s2` in the
  names. Each status file gets one more `all done` line for each seed. `explore/runs_small/job_status`
  gets one `job done` line for each seed.
- To stop the job: `kill -- -$(cat explore/runs_small/job.pid)`. The next seed then does not start.

Reading, written before the start. It uses the retention of `PLAN.md` and its limits 0.7 and 0.5, for
`rotation_k` from G to P. On seed 0 the retention is 0.84 with the anchor and 0.25 with no anchor.

- The result of seed 0 repeats if, on seed 1 and on seed 2, the retention is at least 0.7 with the
  anchor and below 0.5 with no anchor.
- It does not repeat if the retention with the anchor is below 0.5 on seed 1 or on seed 2.
- Each other outcome is mixed.

The direction P to G gets the same table and no rule (seed 0: 0.34 and 0.12). A result that repeats
is three seeds of a test outside the plan. It is no claim. The authors decide what follows.

#### 4.8.6 Result: seed 1 at rank 8, both weights (ended 2026-12-10, 18:36)

Arm on. Files: `explore/runs_small/r8_w0.005/` and `explore/runs_small/r8_w0/`, names with `_s1`. No
rule failed. Seed 2 started at 18:36.

Training. With the anchor, the anchor term ends at 1.89 (pusher) and 1.76 (gripper); the floor on the
sphere is 1.56. Participation at the best step is 7.47 and 6.86 of 8. With no anchor it is 5.35 and
2.31, and the anchor term (measured only) ends at 8.7 and 36.3.

| Anchor weight | Pusher, search | Pusher, policy mean | Gripper, search | Gripper, policy mean |
|---|---|---|---|---|
| 0.005 | 0.958 [0.947, 0.967] | 0.681 | 0.988 [0.982, 0.993] | 0.989 |
| 0 | 0.945 [0.934, 0.956] | 0.611 | 0.999 [0.998, 1.000] | 0.999 |

Shared directions: 2 paired, 0 reverse, with each weight.

Position read, median (m), `rotation_k4` and ridge. With the anchor: P to G 0.544 and 0.175, G to P
0.608 and 0.327 (own read 0.092 gripper, 0.106 pusher). With no anchor: P to G 0.664 and 0.154, G to P
0.855 and 0.156 (own read 0.069 and 0.124).

Swap of seed 1, search success on the report seeds (1536 episodes for each value). "Kept" is the
success as a part of native. "Retention" is the measure of `PLAN.md`.

| Anchor weight | Direction | `rotation_k` | ridge | `whitened` | oracle | native | kept, rotation | kept, ridge | retention, rotation | retention, ridge |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.005 | P to G | 0.435 (k = 2) | 0.833 | 0.832 | 0.985 | 0.988 | 0.44 | 0.84 | 0.39 | 0.83 |
| 0.005 | G to P | 0.543 (k = 4) | 0.745 | 0.742 | 0.920 | 0.958 | 0.57 | 0.78 | 0.51 | 0.75 |
| 0 | P to G | 0.204 (k = 2) | 0.952 | 0.952 | 1.000 | 0.999 | 0.20 | 0.95 | 0.14 | 0.95 |
| 0 | G to P | 0.430 (k = 2) | 0.947 | 0.939 | 0.961 | 0.945 | 0.46 | 1.00 | 0.38 | 1.00 |

Controls (P to G, G to P). With the anchor: identity 0.003 and 0.133, random 0.086 and 0.088, shuffled
0.093 and 0.117, mean 0.081 and 0.111. With no anchor: identity 0.071 and 0.014, random 0.074 and
0.114, shuffled 0.100 and 0.164, mean 0.074 and 0.117.

The rotation against k with the anchor, search success:

| Direction | k = 2 | k = 3 | k = 4 | k = 6 | k = 8 | k = 16 | k = 31 |
|---|---|---|---|---|---|---|---|
| P to G | 0.435 | 0.444 | 0.428 | 0.309 | 0.246 | 0.242 | 0.242 |
| G to P | 0.423 | 0.490 | 0.543 | 0.387 | 0.289 | 0.290 | 0.287 |

Seeds 0 and 1 together, retention of `rotation_k` as `PLAN.md` defines it:

| Seed | Anchor weight | P to G | G to P |
|---|---|---|---|
| 0 | 0.005 | 0.34 | 0.84 |
| 0 | 0 | 0.12 | 0.25 |
| 1 | 0.005 | 0.39 | 0.51 |
| 1 | 0 | 0.14 | 0.38 |

Reading by the rule of section 4.8.5 (G to P).

- The outcome "the result of seed 0 repeats" is not possible any more. Seed 1 has 0.51 with the anchor,
  and the rule needs at least 0.7.
- Seed 1 is not below 0.5, so the outcome is "mixed" if seed 2 has at least 0.5 with the anchor, and
  "does not repeat" if seed 2 is below 0.5.

Other facts of the two seeds.

- The rotation is higher with the anchor in all four comparisons. From P to G the difference is 0.22
  and 0.25. From G to P it is 0.60 and 0.13.
- With the anchor the best cut is k = 2 to 4, and the rotation of all directions is low (0.24 to 0.39).
  With no anchor the success is about flat over k.
- Ridge is lower with the anchor in three of the four comparisons, by 0.12 to 0.46 of retention. It is
  about equal in the fourth (seed 0, G to P).
- The rotation with the anchor (retention 0.34 to 0.84) stays below ridge with no anchor (0.92 to
  1.00) in every case.
- No claim. Seed 2 is the last part of this test.

Note on the source record. The record of 10 of the 14 files of seed 1 has `dirty: true`. The
cause is the job itself: it appends to the files `logs/status`, and git tracks these two files since
the result commits of seed 0. The commit and the hash of each code file are equal in all 14 files of
seed 1, with and without the mark. The same holds for seed 2.

#### 4.8.7 Result: seed 2 at rank 8, both weights (ended 2026-12-10, 22:10), and the three seeds together

Arm on. Files: `explore/runs_small/r8_w0.005/` and `explore/runs_small/r8_w0/`, names with `_s2`. No
rule failed. The job of section 4.8.5 is complete.

Training. With the anchor, the anchor term ends at 2.39 (pusher) and 1.86 (gripper); the floor on the
sphere is 1.56. Participation at the best step is 7.38 and 7.85 of 8. With no anchor it is 5.41 and
2.23, and the anchor term (measured only) ends at 7.5 and 42.6.

| Anchor weight | Pusher, search | Pusher, policy mean | Gripper, search | Gripper, policy mean |
|---|---|---|---|---|
| 0.005 | 0.961 [0.951, 0.970] | 0.673 | 0.917 [0.902, 0.930] | 0.997 |
| 0 | 0.979 [0.972, 0.986] | 0.669 | 0.999 [0.998, 1.000] | 1.000 |

With the anchor, the search of the gripper (0.917) is below its policy mean (0.997) on this seed.

Shared directions: 2 paired, 0 reverse, with each weight.

Position read, median (m), `rotation_k4` and ridge. With the anchor: P to G 0.770 and 0.419, G to P
0.393 and 0.323 (own read 0.081 gripper, 0.112 pusher). With no anchor: P to G 0.749 and 0.134, G to P
0.814 and 0.133 (own read 0.064 and 0.113).

Swap of seed 2, search success on the report seeds (1536 episodes for each value). "Kept" is the
success as a part of native. "Retention" is the measure of `PLAN.md`.

| Anchor weight | Direction | `rotation_k` | ridge | `whitened` | oracle | native | kept, rotation | kept, ridge | retention, rotation | retention, ridge |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.005 | P to G | 0.385 (k = 16) | 0.574 | 0.574 | 0.829 | 0.917 | 0.42 | 0.63 | 0.36 | 0.59 |
| 0.005 | G to P | 0.639 (k = 4) | 0.719 | 0.724 | 0.921 | 0.961 | 0.66 | 0.75 | 0.63 | 0.72 |
| 0 | P to G | 0.201 (k = 3) | 0.977 | 0.977 | 1.000 | 0.999 | 0.20 | 0.98 | 0.14 | 0.98 |
| 0 | G to P | 0.404 (k = 3) | 0.954 | 0.952 | 0.979 | 0.979 | 0.41 | 0.97 | 0.34 | 0.97 |

Controls (P to G, G to P). With the anchor: identity 0.071 and 0.070, random 0.069 and 0.111, shuffled
0.111 and 0.063, mean 0.083 and 0.094. With no anchor: identity 0.074 and 0.040, random 0.074 and
0.135, shuffled 0.074 and 0.136, mean 0.073 and 0.105.

The rotation against k with the anchor, search success:

| Direction | k = 2 | k = 3 | k = 4 | k = 6 | k = 8 | k = 16 | k = 31 |
|---|---|---|---|---|---|---|---|
| P to G | 0.301 | 0.323 | 0.331 | 0.314 | 0.382 | 0.385 | 0.378 |
| G to P | 0.470 | 0.546 | 0.639 | 0.577 | 0.454 | 0.453 | 0.458 |

**The three seeds together.** Retention as `PLAN.md` defines it, on the report seeds.

| Seed | Anchor weight | `rotation_k`, P to G | `rotation_k`, G to P | ridge, P to G | ridge, G to P | all directions (k = 31), P to G | all directions, G to P |
|---|---|---|---|---|---|---|---|
| 0 | 0.005 | 0.34 | 0.84 | 0.52 | 0.94 | 0.29 | 0.33 |
| 1 | 0.005 | 0.39 | 0.51 | 0.83 | 0.75 | 0.18 | 0.21 |
| 2 | 0.005 | 0.36 | 0.63 | 0.59 | 0.72 | 0.35 | 0.42 |
| median | 0.005 | 0.36 | 0.63 | 0.59 | 0.75 | 0.29 | 0.33 |
| 0 | 0 | 0.12 | 0.25 | 0.98 | 0.92 | 0.07 | 0.25 |
| 1 | 0 | 0.14 | 0.38 | 0.95 | 1.00 | 0.10 | 0.36 |
| 2 | 0 | 0.14 | 0.34 | 0.98 | 0.97 | 0.06 | 0.33 |
| median | 0 | 0.14 | 0.34 | 0.98 | 0.97 | 0.07 | 0.33 |

Outcome by the rule of section 4.8.5 (`rotation_k`, G to P): **mixed**. The retention with the anchor
is 0.51 on seed 1 and 0.63 on seed 2. Neither value is below 0.5, and neither reaches 0.7. With no
anchor it is below 0.5 on each seed. The value 0.84 of seed 0 is the highest of the three seeds.

Facts of the three seeds.

- The retention of `rotation_k` is higher with the anchor in all six comparisons. From P to G the
  difference is 0.22, 0.25, and 0.22. From G to P it is 0.60, 0.13, and 0.29.
- In each direction, each of the three values with the anchor is above each of the three values with no
  anchor. With three seeds for each weight, this order has a chance of 1 in 20 if the anchor has no
  effect. The two directions use the same trained models, so they are not two independent tests.
- From G to P the difference needs the cut. The selection seeds choose k = 4 on each seed with the
  anchor. With all directions the difference is 0.08, -0.15, and 0.08. From P to G the difference holds
  with all directions on each seed (0.22, 0.08, 0.29).
- The rise at small k from G to P is one sign of failure mode G of `PLAN.md` (the body in `z_w`). It
  occurs with the anchor on each of the three seeds (k = 4 against k = 31: 0.838 and 0.393, 0.543 and
  0.287, 0.639 and 0.458). From P to G it is clear on seed 1 only (0.435 at k = 2, 0.242 at k = 31). The
  align step finds 0 reverse directions on each seed, so the other two signs are absent there.
- Ridge is lower with the anchor in five of the six comparisons, by 0.12 to 0.46. It is about equal in
  the sixth (seed 0, G to P).
- `rotation_k` with the anchor (0.34 to 0.84) is below ridge with the anchor in each of the six cases,
  and below ridge with no anchor (0.92 to 1.00) in each case.
- The position read of `rotation_k` at the chosen k with the anchor is 2.5 to 9.5 times the own read
  (six cases, from the align files). The pass rule of `PLAN.md` permits at most 2 times. So the pass rule of the plan is not met in any case,
  also where the retention is above 0.5.
- The anchor does not make the own task better. The search of the pusher is 0.975, 0.958, 0.961 with the
  anchor and 0.980, 0.945, 0.979 with no anchor. The search of the gripper is 0.965, 0.988, 0.917 with
  the anchor and 1.000, 0.999, 0.999 with no anchor.

Reading. At rank 8 the anchor raises the registered rotation on each seed, by a small steady amount
from P to G and by an amount that changes much between seeds from G to P. The rotation stays far below
a plain linear map, and the anchor lowers that linear map. This is a test outside the plan on three
seeds, with the selection of k on the selection seeds only. It is no claim. The authors decide what
follows (section 6).

Notes on the record.

- The source record of all 14 files of seed 2 has `dirty: true`, for the cause that section 4.8.6
  states. The record names the commit 5f84162 in 4 files and 3304712 in 10 files, because a result
  commit came between the steps. The hash of each of the 26 code files is equal in all 14 files, and
  equal to that of seed 1.
- The commit 3304712 holds two files of seed 2 in an incomplete state
  (`r8_w0.005/pusher_dinov2_on_s2/metrics.json` and `r8_w0.005/gripper_siglip_on_s2/metrics.json`, with
  `finished: false`). The training of seed 2 ran when that commit collected the JSON files. The commit
  of this section replaces the two files with the complete files.

### 4.9 Novelty check of the anchor finding (2026-12-10)

The finding: an isotropic Gaussian anchor on the world latent lowers the linear agreement
between two robots that train apart, in step with its weight (shared directions 3, 2, 0), and
at a high weight, or with an encoder that trains, the robot loses its own task.

Two agents searched the literature with different lenses and did not see each other's result.
One had the order to refute the novelty. One placed the finding against the published theory.
Their statements come from opened papers unless marked. Check each quotation before a citation.

- Not found as a whole. No paper measures how SIGReg, VICReg, whitening, or a uniformity loss
  changes the linear agreement between agents that train apart. No prior work was found for the
  fall of the shared directions with the weight, for the worse ridge handover, for two robots of
  different form, or for the cause across agents (content of one robot crowds out the shared content).
- Published in parts, inside one model. The encoder can satisfy SIGReg with content that the
  task does not need (arXiv 2611.06901, 2609.04264, 2606.20104). A full isotropic prior is too
  strong when the latents lie on a manifold of few dimensions (arXiv 2605.09241, abstract only;
  it is close to section 4.8, so read it before any claim). A high weight collapses the
  representation (arXiv 2605.26379 and 2603.19312, both at weight 0.5).
- The theory leaves the finding open. arXiv 2605.26379 gives a latent up to an orthogonal map
  only for Gaussian true variables, noisy linear transitions, a latent size equal to the number
  of true variables, and one model. Our setting meets none of these.
- A caution for our own result. arXiv 2603.19312 states that a final LayerNorm keeps SIGReg from
  working well, and it uses a BatchNorm projector. Our z_w ends in a LayerNorm. Our term is
  centered and scaled, which answers the mean and the size, not this point. A reviewer will ask.
- Contrary evidence: arXiv 2602.19373 reports only benefits of SIGReg in deep RL (abstract only).
- The closest work without a regularizer: arXiv 2603.02263 (world models with different
  viewpoints, trained apart, agree up to a near isometry; arXiv marks it as withdrawn).
- No source predicts that a rotation works when the latent size equals the shared content. So
  section 4.8 is a test without a theory for either outcome.
- Not covered: Kornblith et al. 2021, arXiv 2605.30596, 2611.36054, 2311.04056, 2610.20286, the
  appendices of arXiv 2605.26379, and a full review of work on shared and private subspaces.

### 4.10 Novelty check: decision models of the Jev kind (2026-12-10)

Munish proposed two ideas for the time after the test of section 4.8 and after the jobs of the second
machine. No experiment of this section runs, and nothing here changes `PLAN.md`.

- Idea 1: use a fast decision model of the Jev kind to make training and action selection more efficient.
- Idea 2: train a segmentation model of this kind that runs in real time and gives each object and the
  relative velocity of each object, so that a robot reacts to a scene that changes.

What a decision model is. Jev (TypeSafe AI, 2026) is the first "System One" model. It reads a state as text
or JSON and returns a typed answer with a probability: a choice, a score, a probability, or one box. It
does not write text. The vendor claims 70 to 500 ms for one decision. Jev is closed. Open models of the
same kind exist (list: https://github.com/andyrewlee/awesome-system-one): NanoJev (MIT, 0.6B, training
code public), GS1 (Apache-2.0, 0.8B to 9B, text only, 12.5 ms on an RTX 4090 as its publisher reports),
Clef, d3-ultra, and Jev-Omni (Apache-2.0, 12B to 27B, text, images, and video). The disclosed part of the
training method RLCD is a proper scoring rule as the training signal, which is established work
(RLCR, arXiv 2507.16806, is earlier).

Method of the check. Two agents worked apart, and both had the instruction to refute. One searched prior
work (34 tool calls). One established what the models are and tested the fit to robots (27 tool calls).
The agents read most sources through short excerpts, and most numbers are claims of the vendor or of a
publisher. Check each source before a citation.

Findings for idea 1.

- The function is published. Learned action selection on a latent world model replaces the search, with
  reported gains of 67 to 130 times (arXiv 2605.08732, arXiv 2608.18669; POPLIN, arXiv 1906.08649, is early).
- Jev on robots is published. In arXiv 2610.01834 Jev scores the options and a coded physics simulation
  gives the lookahead. The repository `embodied-jev` does this for a Franka arm with Jev or MiniCPM-2B.
- Not found: a decision model that scores the options with a learned world model as the lookahead.
- Speed. Jev gives 2 to 14 decisions in one second. This is the rate of a slow planner (Helix: 7 to 9 Hz),
  not of a fast policy (Helix 200 Hz, GR00T N1 120 Hz, pi0 up to 50 Hz). Our networks are MLPs of width 256.
  The smallest open decision model has 0.6B parameters. A gain in speed for our system is not probable.
  We did not measure this.

Findings for idea 2.

- No model of this kind makes masks or gives a velocity. Objev (arXiv 2612.04416) scores masks, boxes, and
  tracks that a different model makes. The Box output of Jev gives one box. The `track` output of d3 gives
  the probability that the target is visible.
- The function is published in robot perception: pose and velocity of an object in real time (ROFT,
  arXiv 2111.03821), segmentation with scene flow (arXiv 1804.05195), grasp of a moving object at 59 ms
  (SPGrasp, arXiv 2508.20547), object-centric dynamics for control (Slot-MPC, arXiv 2605.14937).
- Not found: a decision model with a velocity output.

Reading. Neither idea gives the paper its claim. Idea 1 has one narrow gap (a learned world model in the
place of the coded simulation of arXiv 2610.01834), and the part that can carry over is a calibrated
confidence on a plan or on a goal that passes between the robots. The prior work for that part is
calibration research. Idea 2 is a perception model, and the Jev kind adds no part to it. The decision
about these ideas is open and belongs to Munish and Logan.

#### 4.10.1 Second round: the two ideas as pivots, in the QWM team setting (2026-12-10)

Correction of section 4.10. The first round had two faults. It gave the agents the two robot goal transfer
of `lgt/`, but the ideas refer to QWM: a team of robots of different form, each with a belief from stale
teammate messages and a tree search over a learned latent world model (`docs/design.md` section 7). The
reading of section 4.10 also judged the fit to the present paper. The ideas are pivots for the time after
the test of section 4.8 and after the jobs of the second machine, and the question was novelty. Two more
agents checked the ideas in the QWM setting, each told to refute (29 and 26 tool calls). They read
abstracts and short excerpts. Check each source before a citation.

How much is the model class applied to robots: very little. The class is about three months old. Found:
arXiv 2610.01834, two hobby repositories (`embodied-jev`, `jev-drone`), and text agents. Not found: a use
with a learned world model, a use in a robot team, a use for training.

Idea 1 in QWM terms. The search of QWM gives about 18 points over the policy, and its cost grows with the
candidates, the depth, and the robots. `qwm/search.py` holds a hand-made gate that decides at each step
whether a robot searches. The idea puts a learned decision with a calibrated probability in this place,
and uses the results of the search as training targets.

- Published, when to plan: Adaptive Online Planning (arXiv 1912.01188; a value ensemble decides when to
  plan; our hand-made gate is close to it, so do not claim the gate), "When to Plan" (arXiv 2607.16421),
  "Think Fast!" (AAMAS 2026). All are for one agent.
- Published, a search as the teacher of a policy: MAZero (arXiv 2405.11778, central planning), Neural Tree
  Expansion (arXiv 2104.09705, a robot team, decentralized), decentralized MCTS with teammate models
  (arXiv 2003.08727).
- Published, a decision model that prices the slow path: "The Value of Thinking" (arXiv 2611.16961),
  without robots and without a search.
- Close for a team: DWM-RO (arXiv 2511.05972) has a world model for each agent and a gate from an
  uncertainty, but the gate starts coordination at the edge, not a search.
- Not found: a calibrated decision model that, for each robot of a decentralized team of different form,
  selects between an action at once and a search (and the depth), where the search runs on a learned
  latent world model that imagines the teammates, and where the outcomes of the search train the gate.
- Open: arXiv 2610.20442 ("Towards Agentic Robots") is a survey. Its abstract names no decision model.
  The full text is not read.

Idea 2 in QWM terms. A robot of the team gets each object and its velocity relative to the robot, in real
time, with a calibrated confidence. One use: a robot moves a stale teammate message forward in time with
the velocity.

- Published, objects with velocity in real time: StreamPETR (arXiv 2303.11926, 31.7 frames in one second,
  driving), CenterTrack (arXiv 2004.01177, 22 frames in one second), ROFT (arXiv 2111.03821, RGB-D).
- Published, motion that corrects stale messages: CoBEVFlow (arXiv 2309.16940) aligns delayed messages
  between vehicles. This is the nearest prior work for the use in a team. In multi-agent learning:
  arXiv 2605.26286, without images.
- Published, velocity as the input of a world model: AHEAD (arXiv 2606.02486), for each patch and not for
  each object.
- Not found: a System One model with a mask, a motion, or a velocity output. Three checks agree. Objev,
  d3-ultra, Clef, Jev-Omni, MJev-Spatial, and PlayJev have none on their own pages.
- Not found: a calibrated confidence on the velocity of each object from a camera. Two searches only.
- Not found: a robot team that moves a stale message forward with such a model in a planner with a latent
  world model.
- Speed: open image models report 26 to 39 ms for one image on a large GPU. These are their own numbers.

Reading (novelty only).

- Idea 1: low to medium. Each part is published. The combination in a decentralized team is not found.
  The risk: a reviewer reads it as a learned gate.
- Idea 2: medium, and the stronger of the two. The claim cannot be the velocity of an object. The claim
  is one model in real time with typed and calibrated object and velocity outputs, which a team uses to
  keep stale messages of value. CoBEVFlow is the work to cite and to exceed.

Not covered: KataGo playout cap, MuZero Reanalyse, EfficientZero, Thinker, PonderNet, Dec-MCTS; the rates
of event camera models; velocity heads on LiDAR; the models VideoJev and VLX-Decide; one AAAI 2025 paper
that refused the fetch. No experiment runs for this section. The decision belongs to Munish and Logan.

#### 4.10.2 Third round: the points that the first two rounds did not cover (2026-12-10)

Munish asked for a review of the points "not covered" of section 4.10.1 before any claim about idea 2.
Four agents searched (planning papers, perception prior work, the System One models with video, the other
image models of the list), and four full reads followed (GMOS, Jeveration, SEER, ReSOAR with CLWPO). Most
reads stop before the end of the page, and the statements "not found" rest on abstracts and excerpts.

Idea 2: what changed.

- A segmentation model of the class exists. Jeveration (arXiv 2611.24738, 2026-11-18) gives a semantic class
  for each pixel (13 classes, NYUv2), depth, and normals in about 78 ms on one H200. It has no instance, no
  video, no motion, and no measure of calibration. Size 5.2B parameters; training about four days on four
  GPUs. GUI-Decisions-31B gives a mask for one referred object (a polygon from 24 rays). So "the first
  segmentation model of this kind" is not a claim.
- No model of the class gives an optical flow, a motion estimate, or a velocity. About 45 models are read
  on their own pages. Two models (OmniJev 4B, GEV-26B-Decide) give a discrete motion command for a robot,
  which is an action and not an estimate.
- Objev states the limit itself, by the excerpt of the agent: it "does not generate, refine or propagate
  masks and tracks", and its token "carries no motion". Check the words in the paper.
- GMOS (arXiv 2605.30352) is the nearest work in function: a mask and a motion state for each object from
  RGB video. The motion state is binary (moving or static), not a velocity. It needs 0.26 to 0.38 s for one
  frame on an RTX A6000. It measures no calibration and has no robot.
- Event cameras: EV-IMO (arXiv 1903.07520) gives a velocity for each object; Un-EVIMO (arXiv 2312.00114)
  runs in 6.57 ms and gives a mask only. No confidence on the velocity.
- Velocity heads: CenterPoint (arXiv 2006.11275, 11 to 16 frames in one second), BEVDet4D (arXiv
  2203.17054, its velocity is not relative to the sensor).
- Calibration: Query2Uncertainty (arXiv 2605.05328) calibrates the 3D boxes of a camera detector; its
  abstract does not name the velocity. MOT-CUP (arXiv 2303.14346) uses conformal prediction in a tracker.
  A calibrated confidence on the velocity of each object from a camera stays "not found".
- Stale messages in a team: robot soccer (Roth, Vail, Veloso, IROS 2003; no velocity, not learned),
  arXiv 2402.09382 (state of near robots from data and its age; no world model), arXiv 2604.03785 (a
  learned predictor of future observations; a policy without a planner; not robots). SEER (arXiv
  2611.30310, NeurIPS 2026) has one model and one memory for all robots, no forward move of a stale
  message, no velocity, and no planner. It does not align models that train apart, so it does not overlap
  with H1 of `PLAN.md`.

Idea 2: state of the claim.

- Not a claim: the velocity of an object; segmentation by a model of this class.
- Not found after three rounds: (a) a model of this class in real time with a velocity for each object;
  (b) a calibrated confidence on that velocity from a camera; (c) a robot team that moves a stale message
  forward with such a model in a planner with a latent world model.
- Risk: four papers of the class are from the last four weeks, and Jeveration expects the method "to
  extend to further visual tasks and modalities".

Idea 1: the gap of section 4.10.1 holds. MuZero Reanalyse and EfficientZero keep the amount of search
fixed. KataGo sets it by a fixed random rule. Thinker plans a fixed number of steps. PonderNet has no
search. Dec-MCTS has no follow-up that learns when a robot searches. "Learning Robot Metareasoning"
(arXiv 2610.23662) learns the time of the planner for one robot. ReSOAR (arXiv 2612.02952) uses Jev for
the reflexes of one humanoid robot with a split made by hand. CLWPO (AAAI 2025) has a latent world model
and a rollout length for each agent of a team; only its abstract is read.

Still not read: JevVLA (a decision model that scores and corrects robot actions, named in Jeveration),
the full text of CLWPO, seven entries of the list (Bonsai-JEV, THX-02, Karpo, FRIDA V2, d1 omni,
basal-omni, Surogate Rune), the end of the survey arXiv 2610.20442, RigidMask, and the event camera work
of 2025 and 2026. Read these and the primary text of each cited work before a claim goes into a paper.

#### 4.10.3 Design for idea 2: branch `jev` (2026-12-10)

Munish asked for a design of idea 2 with hypotheses, controls, and experiments, and for a wider
literature review with baselines. The work holds no code. It is on the branch `jev`, in the folder
`jev/`:

- `jev/DESIGN.md`: the problem, the position against prior work, the hypotheses J0 to J4, the
  environment, the experiments E0a to E6, the controls, the baselines, the measures, and the open
  decisions for Munish and Logan (its section 15).
- `jev/LITERATURE.md` and `jev/literature/`: the review. A mark shows how each source was read.

The branch starts from commit `bcf669e` of `Munish` and changes no file of `lgt/`. Idea 2 is a pivot
for the time after the present work. No part of it is a claim.

## 5. Second machine

For Logan: a machine with one RTX 5090, set up from git alone. The first machine can become
unreachable at any time. Git holds no checkpoint, PCA file, or offline buffer (the root
`.gitignore` ignores `runs/`, `*.pt`, `*.log`). So this machine makes step 0 and the offline data
again. It needs the internet, and it needs neither step 1 nor the gate runs.

### 5.0 Order of work

1. Do steps 1 and 2 of section 5.1: the clone and the environment.
2. Start experiment C (section 5.5). It needs no step 0. It holds the test with the own camera.
3. While experiment C trains, do steps 3 and 4 of section 5.1: step 0 and the offline data.
   Then start experiment A for seed 1 (section 5.2). The two jobs share the card. Experiment C
   needs about 2 GB of GPU memory for each of its two trainings, experiment A about 5 GB.
4. At each `arm ... done` line and each `all done` line of a status file: print the result lines
   (section 5.6), push them (section 5.4), and send them to Munish.

Do not change a seed, a threshold, a step count, or a script argument of these jobs. If a step
fails, read the last log, report the error text, and stop. Do not repair a script on this machine
without a word to Munish: the first machine runs the same code.

### 5.1 Setup

1. Install `uv` and an NVIDIA driver for CUDA 12.8. Get the branch. Run every later command
   in `lgt/`. Set a git identity (`git config user.name`, `git config user.email`) and check
   the push access with `git push --dry-run origin Munish` before the first job.
   ```
   git clone https://github.com/Loflick/QWM-Multi-Robot-Collaboration.git
   cd QWM-Multi-Robot-Collaboration && git checkout Munish && cd lgt
   ```
2. Install the locked environment and check it. Use Python 3.13.13, as the first machine does:
   `same_lock` compares the full Python version.
   ```
   uv sync --locked --python 3.13.13
   uv run --locked python -c "from lgt.lock import check_environment as c; print(c())"
   ```
   It must equal the `env` block of `results/gate/*/metrics.json` (torch 2.9.0, timm 1.0.31,
   `cuda_build` 12.8, and so on), with `cuda_available` True. The GPU name can differ.
3. **Warning.** Step 0 here fits new PCA files. Their `pca_sha256` can differ from the first
   machine. The runs of each machine are then valid, but a pair must hold two runs of one machine.
   `load_backbone_of` (`src/lgt/runs.py`) stops a script when the PCA file in `runs/step0/` is
   not the one the run trained on. `check_pair` and `same_lock` do not compare the machine or the
   PCA hashes of the two runs. The two forms use different PCA files, so a mixed pair can pass
   every check. Do not copy a run, a PCA file, or an offline file between the machines.

   Run step 0. The first use downloads the two backbones (88 MB, 372 MB). A weight file with a
   wrong SHA-256 (`src/lgt/backbones.lock.json`) stops the script: delete it from
   `~/.cache/huggingface/hub/` and start again.
   ```
   uv run --locked python scripts/step0_probe.py --backbone dinov2 --form pusher --scenes 20000 --grids 4 8
   uv run --locked python scripts/step0_probe.py --backbone siglip --form gripper --scenes 20000 --grids 4 8
   uv run --locked python scripts/step0_probe.py --choose
   ```
   On the first machine each probe took about 40 seconds. Compare `runs/step0/choice.json` with
   `results/gate/step0/choice.json`: pusher `dinov2`, gripper `siglip`, `g` 4 for both. If one
   differs, stop and tell Munish.
4. Collect the offline data of seeds 1 and 2 for both forms. Each file has about 470 MB. On the
   first machine one collection took 1 to 6 minutes.
   ```
   for form in pusher gripper; do for seed in 1 2; do
     uv run --locked python scripts/collect.py --form $form --seed $seed --envs 256 --steps 800 --noise 0.2
   done; done
   ```
   The files go to `runs/offline/`. `scripts/train.py` stops when an offline file has another PCA
   hash than the PCA file in `runs/step0/`.

### 5.2 Experiment A, seeds 1 and 2

The first machine runs seed 0 (section 4.5). The second machine runs seeds 1 and 2.

**Warning.** Do not start `explore/run_pivot.sh` here. It runs seed 0 again.

```
mkdir -p explore/runs_anchor
(SEEDS="1" WEIGHTS="0.005 0.05" ARMS="on off" setsid nohup bash explore/run_anchor.sh >> explore/runs_anchor/job.out 2>&1 &)
```
Type the parentheses and `setsid` too. The job then writes its process group to
`explore/runs_anchor/job.pid`. To stop the job with all its trainings:
`kill -- -$(cat explore/runs_anchor/job.pid)`. A second start while the job runs ends at once
with one line in `job.out`; it changes nothing.

Run seed 1 first, as above. It is the first test of the two weights on any machine, so read its
result before more runs: does each robot pass rule G1, and does the `anchor` value in the training
log fall toward 0.63? Then start the same command with `SEEDS="2"`.

The job writes below `explore/runs_anchor/w<weight>/`. Each seed has 8 trainings. A gate training took
41 to 50 minutes and an own task about 34 minutes, two jobs on one card. Plan for about half a day for each seed.
One step by hand (the `explore/` jobs set `PYTHONPATH=src`; `scripts/run_gate.sh` does not need it):
```
PYTHONPATH=src uv run --locked python explore/run_anchor.py <train|own_task|pairs|align|swap> --anchor-weight W [arguments of the script of scripts/]
```
The launcher links `runs/step0` and `runs/offline` of this machine into its own folder and only reads them.

State and restart, as in section 2: `explore/runs_anchor/w<weight>/logs/status` has one line for
each step that ran. Exit code 2 is a rule failure that the job records. To continue after a stop
or a reboot, start the same command again. A stopped training starts again at step 0, because the
trainers do not resume.

### 5.3 Experiment B

It runs on the CPU, minutes for each pairs file. The gate pairs files are not on this machine:
```
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src uv run --locked python explore/noise_key.py --pairs <pairs file> --out-dir explore/out/noise_key/w<weight>
```

### 5.4 Results into git

**Warning.** Do not run `scripts/snapshot_results.sh` here. Its `rsync --delete` from `runs/` to
`results/gate/` deletes every gate file that this `runs/` does not hold.

Push only to `Munish`. Never push to `main`. Never force-push. Never commit a checkpoint, a data
file, or a log. `explore/.gitignore` ignores every file below `explore/`, so a new file there
needs `git add -f`. That also overrides the rules for `*.pt` and `*.log`. So add by type:
```
find explore/runs_anchor explore/runs_scratch_anchor explore/out/noise_key -not -path '*/smoke/*' \
  \( -name '*.json' -o -name '*.md' -o -name 'summary_machine2.txt' -o -path 'explore/out/noise_key/*.txt' \) -print0 | xargs -0 git add -f
git diff --cached --stat
git commit && git pull --rebase origin Munish && git push origin Munish
```
The first machine writes `logs/status` at the same path. Do not commit the status file of the
second machine. Put its last lines in the commit message.

This machine does not need `scripts/gpu_watch.sh`, the cron script that starts the gate on an idle GPU.

### 5.5 Experiment C, seed 0

Section 4.7 says what the job is. It needs steps 1 and 2 of section 5.1 only.

```
mkdir -p explore/runs_scratch_anchor
(SEEDS="0" WEIGHTS="0.005 0" ARMS="on off" setsid nohup bash explore/run_scratch_anchor.sh >> explore/runs_scratch_anchor/job.out 2>&1 &)
```
Type the parentheses and `setsid` too. The job then writes its process group to
`explore/runs_scratch_anchor/job.pid`. To stop the job with all its trainings:
`kill -- -$(cat explore/runs_scratch_anchor/job.pid)`. A second start while the job runs ends at
once with one line in `job.out`; it changes nothing.

First check, about 30 minutes after the start:
```
cat explore/runs_scratch_anchor/job.out
cat explore/runs_scratch_anchor/w0.005/logs/status
grep -h "^step=" explore/runs_scratch_anchor/w0.005/logs/train_*.log | cut -c1-200
```
`job.out` is empty. The status file has a `start:` line and no `failed:` line. Each of the two
training logs has a row `step=500 ...` with a value `anchor=`. If a log has no row after 60
minutes, or shows a Python error, stop the job and report the last 30 lines of that log.

The job runs the arm on first: three trainings, then the maps and the swaps of both pairs, then
the line `arm on done`. That is the first result. Then it does the same for the arm off, then
the control, then `all done`. A line `failed:` can come at any time: a lane writes it at once.
After that the job does the same with weight 0 in `explore/runs_scratch_anchor/w0/`. That is
the pilot without the anchor, as the baseline on this machine.

Time: on the first machine, with other jobs on the card, a gripper training took 2.4 hours and a
pusher training 4.7 to 9.2 hours. The first swap step took 19 minutes, and an arm has four.
So plan for 6 to 11 hours for each arm. A free card can be faster.

State and restart are as in section 5.2: start the same command again, and the job continues
after the last finished step. A stopped training starts again at step 0.

After the last `all done`, do not start another weight or seed. Send the result lines to
Munish: the authors choose the next run (section 4.7).

### 5.6 Result lines

One command prints the lines that hold a result, for one job folder:
```
bash explore/summary.sh explore/runs_scratch_anchor/w0.005 | tee explore/runs_scratch_anchor/w0.005/summary_machine2.txt
bash explore/summary.sh explore/runs_scratch_anchor/w0 | tee explore/runs_scratch_anchor/w0/summary_machine2.txt
bash explore/summary.sh explore/runs_anchor/w0.005 | tee explore/runs_anchor/w0.005/summary_machine2.txt
```
Read them in this order:

1. `train_*`: the line `done:` ends with `pass=True`. The value `anchor=` of the last row is near
   0.63 when the latent has the shape of the anchor. Without the anchor it is 20 to 61. For
   experiment C, note the encoder drift: the pilot without the anchor has 1.14 to 1.41.
2. `own_*`: the line `rule G1` ends with `pass=True`.
3. `align_*`: the two lines `position read median (m)`. Compare `rotation_k...` and `rotation`
   with `ridge` and `native`. Without the anchor: rotation 0.42 m, ridge 0.07 to 0.10 m.
4. `swap_*`: the line `search:`. Compare `rotation_k...` with `ridge`, `whitened`, and `native`.
   Without the anchor: rotation 0.34, ridge 0.99, `whitened` 0.99, native 1.00.

In experiment C, a step name with `side_gripper` is the pair with the own camera. A step name
with `gripper` alone is the pair with the shared camera. A name that ends with `_first` is the
control with the first weights.

## 6. Open points for the authors

- Logan has not yet seen the gate result or agreed to a new direction.
- The side camera variant of the second pilot was added on the judgment of the assistant. On
  2026-12-09 Munish asked for the code of both camera settings (experiment C). The authors have
  not yet said which setting the paper uses.
- Two small flaws from the independent check of the gate are not fixed (line 22 of
  `results/gate/deviations.md`). No rule depends on them.
- Both robots of a pair start `E_w` and the other networks from the same weights, because both
  use the same seed. The gate does the same. The maps of the first weights measure what that
  hands over to the maps, but not to the swap. A pair of two different seeds removes it.
- Deadlines: ICML 2027 abstract 2027-01-14, full paper 2027-01-22 (anywhere on Earth).
