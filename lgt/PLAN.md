# Latent goal transfer: the gate experiment

Branch `Munish`. This folder, `lgt/`, is a new project. It does not import the `qwm` package and
it does not have to fit the team transport code.

Read sections 1 to 4 first. Sections 5 to 9 are the build and run instructions. Section 10 holds
the pass and fail rules. Section 11 is the report that the run must produce. Section 12 lists
what nobody has tested yet. Section 13 holds prompts for Claude Code.

---

## 1. Preface: why the experiment changes

The team transport experiment has three limits that a rewrite of the paper cannot remove.

1. The task needs a count of robots, because their forces add. It does not need a robot to
   predict a teammate. The teammate part of the world model has little to decide.
2. The search gain is real, but it depends on a base policy that stalls. A reviewer can read
   the gain as a repair of the policy.
3. The pre-registered rerun (`results/run0`) does not confirm the message-age results that the
   draft reports from `results/run1`.

The new direction keeps what worked: Q-learning on real transitions, a latent world model, and
a search over imagined futures at decision time. It changes the question.

## 2. Abstract

Robots that train apart cannot share what they know, because each one has its own latent
space. We test if a world model removes that barrier. Two robots of different form each learn,
alone and from images, an encoder, a latent world model, and a goal-conditioned critic. One
rotation, fit in closed form on a few thousand paired scenes, maps a goal latent of the first
robot into the latent space of the second robot. The second robot then reaches the goal with
its own world model search, and none of its weights change. We also test the cause: we train
each robot with and without the world model loss on its encoder. The claim under test is that
prediction, not reward, makes the latent spaces of two robots compatible.

## 3. Introduction

### 3.1 The source idea

The post "Plato's Key" (Hazy Research, 2026-11-25) takes two language models that other people
trained. It maps a hidden state of one model into the other model with a rotation and one
scale, fit in closed form. The second model then answers as if the state were its own. Three
facts from the post shape this plan.

- The second model already holds the knowledge. The swapped state only selects it.
- A rotation works about as well as a more flexible map.
- Two spaces can look alike by a similarity measure and still not transfer. Only a test of
  function decides.

### 3.2 The robot version

| Post | This experiment |
|---|---|
| Two language models that train apart | Two robots of different form that train apart |
| The stored facts of the second model | The world model and the critic of robot B |
| The key: a hidden state that selects a fact | The goal latent that selects a task |
| Swap the key, read the answer | Swap the goal latent, run the search, measure success |

A rotation moves the task. It does not move the skill. Robot B needs its own trained policy,
world model, and critic before the swap.

### 3.3 Hypotheses

The names H1 and H2 here are new. They are not the H1 to H4 of the repository `README.md`.

**H1, shared world.** Two robots of different form that train apart describe the world in the
same way, up to one rotation. Test: robot B reaches the rotated goals of robot A, and a random
rotation does not give this.

Why H1 matters:

- A new robot joins a group with a few thousand paired scenes and one closed-form fit. No robot
  trains again. Today this needs pooled training, a shared encoder, or a learned translator.
- A goal can be a scene, not a sentence.

**H2, prediction is the cause.** The shared description comes from the world model loss, not
from the reward. Test: train every robot two times. In arm `on` the world model loss shapes the
image encoder. In arm `off` it does not. Transfer is high in arm `on` only, at equal success on
the robot's own task.

A third arm, `on_nc`, removes a shared teacher. Both `on` and `off` clone a scripted controller
that reads the true state, and that gradient reaches the encoder. In `on_nc` the world model
loss shapes the image encoder and the cloning gradient stops before the encoders. If transfer
holds in `on_nc`, prediction alone is enough.

Why H2 matters:

- It is a design rule. It states what to train so that robots made apart can work together.
- It shows that task success does not reveal compatibility.
- It gives the world model a second job next to search.

### 3.4 The end goal

One sentence for the paper: robots that train apart can pass goals through their world models
with one rotation and no gradient step.

### 3.5 What the gate is

The gate is the smallest experiment that can stop the direction. It is the easy case by design:
one fixed top-down camera, one box, a goal that is a position.

- If the gate fails, the harder cases will fail. We stop or pivot with the details of
  section 11.
- If the gate passes, the direction is worth the full work. A pass does not prove the paper
  claim. In the gate the goal is a position, so a pass shows that a rotation carries the box
  position between two robots. Tasks with several steps must show the rest.

Not in the gate: tasks with more than one step, step orders that robot B never trained on, a
third form, different cameras, a 3D simulator.

---

## 4. What is already checked, and how

All checks of this section ran on CPU on 2026-12-05, before any code of sections 5 to 9
existed. Since 2026-12-07 the gate runs on a GPU; `runs/gate/status` and `runs/report.md` hold
its state, and section 15 holds the decisions made since then.

| Check | Result | File |
|---|---|---|
| Scripted pusher in the reference simulator, 256 episodes | 96.5 percent without noise; 98.4 to 99.6 percent with action noise 0.2 on four seeds | `lgt/reference/sim.py` |
| Scripted gripper, 256 episodes | 100 percent, with and without noise, four seeds | `lgt/reference/sim.py` |
| The simulator and the controller leave the global torch random stream unchanged | true | `lgt/reference/sim.py` |
| Renderer: shape `[N, 3, 224, 224]`, values in [0, 1], a box shift of 0.01 m changes the image, the two forms differ | true | `lgt/reference/render.py` |
| The four backbone names of section 5.3 exist on the Hugging Face hub under Apache-2.0 | true | hub API |
| The locked environment installs on Linux and every pinned version matches | true; `torch` 2.9.0+cu128, `torchvision` 0.24.0, `timm` 1.0.31 | `lgt/uv.lock`, `lgt/src/lgt/lock.py` |
| All four backbones load at their pinned revision with the pinned SHA-256, and give the token shapes of section 5.3 | true | `lgt/src/lgt/backbones.lock.json` |
| The simulator gives the same success rates in the locked environment | true | `lgt/reference/sim.py` |
| Frozen features locate the box and the robot | see section 4.1 | `lgt/reference/step0_probe.py` |

### 4.1 Step 0 on CPU, small scale

6,000 scenes for each backbone: 3,000 to fit the PCA and the probes, 3,000 to report. Median
position error in metres, MLP probe. The task tolerance is 0.3 m.

| Backbone | Form in the image | G | Box position | Box position, 90th percentile | Robot position |
|---|---|---|---|---|---|
| DINOv2 ViT-S/14 | pusher | 4 | 0.051 | 0.103 | 0.127 |
| DINOv2 ViT-S/14 | pusher | 8 | 0.057 | 0.113 | 0.114 |
| SigLIP ViT-B/16 | gripper | 4 | 0.072 | 0.142 | 0.172 |
| SigLIP ViT-B/16 | gripper | 7 | 0.067 | 0.133 | 0.143 |

Both backbones meet the 0.10 m rule of step 0 at G = 4 in this small run. The robot position is
less exact, which is why the robot gets its own position from proprioception. A first run in a
10 m arena gave a box error of 0.18 m, so the arena of the gate is 6 m.

Read these numbers as a first look, not as the step 0 verdict. Step 0 in section 9 uses more
scenes on the GPU.

---

## 5. Design

### 5.1 Task and simulator

Use `lgt/reference/sim.py` as the start of the simulator. One robot moves one box to a goal
position.

| Constant | Value |
|---|---|
| Arena | 6 m by 6 m (`arena_half` 3.0) |
| Box | 1.6 m by 0.8 m; its angle is drawn at reset and stays fixed |
| Robot | radius 0.2 m, 1.5 m/s at full command |
| Box speed | 0.5 m/s at full effort |
| Step and horizon | 0.1 s, 200 steps |
| Goal | 1.0 to 2.5 m from the box start; success within 0.3 m |
| Box and goal region | within 1.6 m of the arena center on each axis, so a pusher fits behind every face |
| Action | 3 numbers in [-1, 1]: velocity x, velocity y, effort |
| Reward | 1 at success, else 0 |

- **Form A, pusher.** It touches a face and pushes the box along the inward normal of that
  face. It cannot pull.
- **Form B, gripper.** It latches to the box and drags it in any direction.

`step()` does not reset an env. The caller resets the envs that ended. This keeps the last
observation of every episode.

### 5.2 Observation

1. **Scene image.** `lgt/reference/render.py`. RGB, 224 by 224, top-down, the full arena, 37
   pixels per metre. It shows the box and the robot. It never shows the goal.
2. **Proprioception**, 7 numbers: position divided by 3.0 (2), touch flag, latched flag, last
   action (3).

**Goal image.** The same renderer draws the box at the goal position with the angle of the
episode. In half of the goal images the robot is at a random free pose. In the other half the
robot touches the box at a random point of its surface. The robot pose in a goal image comes
from its own random generator, not from the generator of the env.

### 5.3 Frozen backbones

The backbone turns an image into features. It never trains.

| Robot | `timm` name | How the backbone trained | Tokens at 224 pixels |
|---|---|---|---|
| Pusher | `vit_small_patch14_dinov2.lvd142m` | images only | 16 by 16, width 384, 1 prefix token |
| Gripper | `vit_base_patch16_siglip_224.webli` | image and text pairs | 14 by 14, width 768 |
| Fallback 1 | `vit_small_patch16_224.augreg_in21k_ft_in1k` | labels | 14 by 14, width 384 |
| Fallback 2 | `resnet18.a1_in1k` | labels, convolution | 7 by 7, width 512 |

Rules:

- The two robots never use the same backbone. With one shared backbone H1 holds for a trivial
  reason.
- Load a backbone only through `lgt.lock.load_backbone(name)`. It downloads the pinned
  revision, checks the SHA-256 of the weight file, and sets `img_size=224` for DINOv2, whose
  default is 518.

Feature path, the same for every backbone (`step0_probe.py` shows it):

1. Scale the image with the mean and standard deviation that `timm` reports for the model.
2. Take the patch tokens of the last block and drop the prefix tokens.
3. Pool the token grid to G by G cells with adaptive average pooling. G is 4 or 8. Step 0
   chooses it.
4. Project each cell to 64 channels with a PCA that step 0 fits and saves, one PCA for each
   backbone and G.
5. Store the result as `float16`, shape `[G, G, 64]`. The replay buffer stores these features,
   never images.

### 5.4 Networks

The sizes are the same for both robots and all three arms.

| Part | Input | Output | Body |
|---|---|---|---|
| World encoder `E_w` | features `[G, G, 64]` plus a fixed 2D position code | `z_w`, 32 | flatten, MLP 256-256, LayerNorm without affine |
| Body encoder `E_b` | proprioception, 7 | `z_b`, 16 | MLP 128-128, LayerNorm without affine |
| Body model `f_b` | `z_b`, action | next `z_b` | residual MLP 256-256, then the same LayerNorm |
| World model `f_w` | `z_w`, `z_b`, predicted next `z_b` | next `z_w` | residual MLP 256-256, then the same LayerNorm |
| Actor | `z_w`, `z_b`, goal latent `g` | mean and log std of 3 numbers | MLP 256-256 |
| Critic | `z_w`, `z_b`, `g`, action | 10 heads | 10 MLPs 256-256 |

- `g` is `E_w` applied to the features of the goal image.
- **Normalization rule.** Every `z_w` that enters a network has passed the LayerNorm. A mapped
  goal latent passes the same LayerNorm of the recipient before use. This holds for every map
  and every control of section 5.7.

**The two blocks.** `z_b` comes from proprioception only, so it holds the body by construction.
`z_w` comes from the image. `f_w` has no action argument: the action changes `z_b` through
`f_b`, and `z_b` changes `z_w` through `f_w`.

This design does not force the body out of `z_w`. The image shows the body, and no loss removes
it. Section 9, step 4 measures how much body `z_w` holds. The rank-k map of section 5.7 drops
the part that the two robots do not share.

### 5.5 Losses

One learner for each robot. All updates use real transitions only.

- **Critic.** 10 heads. The target is a 5-step return on the recorded actions (SARSA on the
  data). It bootstraps on the mean of two random target heads at the next recorded action. Clamp
  the target to [0, 1]. Discount 0.99.
- **Target copies.** Polyak copies of `E_w` and `E_b` with rate 0.005 make the bootstrap latents
  and the bootstrap goal latent. They serve the critic bootstrap only. The online `E_w` makes `g` for the current step, and the
  critic gradient reaches `E_w` through `g` in every arm. The cloning gradient does the same in
  arms `on` and `off`.
- **Actor.** Soft actor-critic term on detached latents, with a learned temperature that starts
  at 0.1, and no entropy term in the critic target.
- **Cloning.** Mean squared error between the actor mean and the scripted action on the
  offline half of every batch, weight 1.0. In arms `on` and `off` this gradient reaches the
  encoders. In arm `on_nc` the latents `z_w`, `z_b`, and `g` are detached in this term, so the
  cloning loss trains the actor only.
- **No decoder loss reaches an encoder.** A decoder to the true state would pull both robots to
  the same coordinates and would make H1 trivial. Probes train on detached latents after the
  run.
- **World model.** `L_b = MSE(f_b(z_b, a), sg(E_b(p')))` and
  `L_w = MSE(f_w(z_w, z_b, f_b(z_b, a)), sg(E_w(F')))`. `z_b` is always detached in both
  terms, so no world model term shapes `E_b` in any arm.
  - The target is the live encoder on the next observation, with a stop-gradient. The first
    version of this plan used the Polyak copies here. Section 15, decision 4 gives the reason
    for the change.
  - **Arm `off`:** `z_w` is detached in `L_w`. `E_w` learns from the critic loss and the cloning
    loss only.
  - **Arm `on`:** `z_w` is not detached in `L_w`. The loss also shapes `E_w`. The target side is
    always detached.
  - **Arm `on_nc`:** as arm `on`, and the cloning gradient stops before the encoders.
- The world model trains in every arm, because the search needs it in every arm.

| Arm | World model loss shapes `E_w` | Cloning gradient reaches the encoders | Critic gradient reaches the encoders |
|---|---|---|---|
| `on` | yes | yes | yes |
| `off` | no | yes | yes |
| `on_nc` | yes | no | yes |
- Batch 256, half offline and half online. Four updates for each env step. Adam, rate 3e-4.

These values come from the team code, where they stopped two failures: a belief that collapsed
without target copies, and a value chain that collapsed with a bootstrap on the policy action.

### 5.6 Search

At each step: 8 action samples from the actor plus the mean action. Score each one at the root
with the critic mean minus 2.0 standard deviations over the heads. Roll `z_b` and `z_w` one
step with `f_b` and `f_w`, add 0.5 times the same score at the actor mean, and keep the best 4.
Expand each of the 4 again with 9 candidates, roll, and add 0.25 times the score. Act with the
root action of the best leaf. This is depth 2, beam 4.

### 5.7 The map and its controls

Fit on the `z_w` of paired scenes. `Z_A` and `Z_B` hold one scene in each column, with the
means `mu_A` and `mu_B` removed.

```
U, S, Vt = svd(Z_B @ Z_A.T)
R = U @ Vt
s = norm(Z_B) / norm(Z_A)                      # Frobenius norms; report s
g_hat = LayerNorm(mu_B + s * R @ (g_A - mu_A))
```

Rank-k form: use the first k columns of `U` and the first k rows of `Vt`.

**Paired scenes.** One scene is a box pose drawn as the env draws it. Render it once for each
robot, each with its own body at its own random free pose. The two robot poses are independent.
Use 6,000 scenes: 4,000 to fit, 1,000 to select, 1,000 to report.

| Map | Definition | Role |
|---|---|---|
| `rotation_k` | rank-k form | **the primary method** |
| `rotation` | full rank (k = 31; the LayerNorm removes one dimension) | reported |
| `ridge` | ridge regression from `z_w` of A to `z_w` of B | a more flexible map |
| `whitened` | a rotation between whitened latents: each robot's `z_w` is whitened with its own covariance, the rotation comes from the same SVD, and each kept direction gets its canonical correlation as the gain | reported only; in no rule of section 10 (section 15, decision 5) |
| `identity` | no map | must fail; a pass means the spaces were already equal |
| `random` | a random rotation inside the zero-mean subspace, same means | control |
| `shuffled` | `rotation_k` fit on pairs in random order | control |
| `mean` | always `mu_B` | no goal information |
| `oracle` | an MLP from the true goal position and box angle to the `z_w` of B | reference with labels |
| `native` | robot B encodes its own goal image | upper reference |

Choices, fixed here:

- k comes from {2, 3, 4, 6, 8, 16, 31}. Choose it once for each directed pair and arm, by swap
  success with the search on the selection seeds.
- The ridge weight comes from {0.01, 0.1, 1, 10, 100}. Choose it by the error on the 1,000
  selection scenes.
- `oracle` uses labels that the method does not have. It shows what a goal of a few numbers
  can reach. It is not a control that the method must beat.

---

## 6. Hardware and memory

Logan runs the gate on his RTX 5090 with 32 GB. The second RTX 5090 is busy with another job.
Plan every run for one card.

- Render and encode in chunks of at most 256 images. Do not hold 20,000 images at once.
- One feature tensor takes `G * G * 64 * 2` bytes: 2,048 bytes at G = 4 and 8,192 bytes at
  G = 8.
- Store the features of a step one time. The next features of a step are the features of the
  next row. Add one row for the last observation of each episode.
- Store the goal features one time for each episode, not for each step.
- Keep all buffers of one run below 12 GB. At G = 8 this means a ring of at most 1,200,000
  rows.
- Run one training job at a time on a card until the memory use is measured.

---

## 7. Environment and code layout

### 7.1 Locked environment

Three files fix every version. All three are in git. Do not edit one by hand.

| File | What it fixes |
|---|---|
| `lgt/pyproject.toml` | An exact pin for each direct dependency, and Python 3.13 |
| `lgt/uv.lock` | Every transitive package with its hash, for Linux and Windows |
| `lgt/src/lgt/backbones.lock.json` | The hub revision and the SHA-256 of each backbone weight file |

| Package | Pin |
|---|---|
| Python | 3.13 |
| `torch` | 2.9.0, CUDA 12.8 build |
| `torchvision` | 0.24.0 |
| `timm` | 1.0.31 |
| `numpy` | 2.5.3 |
| `pytest` | 9.1.1 |

Rules:

1. Install with `uv sync --locked` inside `lgt/`. This command fails when `pyproject.toml` and
   `uv.lock` do not agree. It never changes the lock.
2. Run every command with `uv run --locked python ...` from inside `lgt/`.
3. Do not use `pip install`, `uv add`, or `uv lock --upgrade` during the experiment.
4. Every script calls `lgt.lock.check_environment()` first. It stops when an installed version
   differs from its pin. Its return value goes into the run record and into the report.
5. Every backbone loads through `lgt.lock.load_backbone(name)`. A weight file with a wrong
   SHA-256 stops the script.
6. Both machines must print the same line from this command before any run:

   ```
   uv run --locked python -c "from lgt.lock import check_environment as c; print(c())"
   ```

   The Python, `torch`, `torchvision`, `timm`, and `numpy` versions and the CUDA build must be
   equal on both machines. The GPU name and the platform can differ.
7. A new package needs a commit that changes `pyproject.toml` and `uv.lock` together, with an
   exact pin. State it under "Deviations" in the report. Runs made before and after a lock
   change do not go into one table.

On Linux, `torch` and `torchvision` come from PyPI, where the 2.9.0 wheels are the CUDA 12.8
build. On Windows, PyPI has CPU wheels only, so the lock takes both from the PyTorch CUDA 12.8
index. This is the same scheme as the repository root.

### 7.2 Code layout

```
lgt/
  PLAN.md                 this document
  pyproject.toml          exact pins (section 7.1)
  uv.lock                 full locked tree
  reference/              CPU-tested starting code (section 4)
  src/lgt/
    lock.py               check_environment, load_backbone (exists, tested)
    backbones.lock.json   weight revisions and hashes (exists)
    sim.py                from reference/sim.py
    render.py             from reference/render.py
    backbone.py           frozen timm model, pooling, PCA; fit_pca, Backbone.features
    task.py               GoalTask: sim + renderer + backbone -> features, proprioception, goal features, true state
    nets.py               section 5.4
    buffer.py             section 6
    learner.py            section 5.5, flag arm = "on" | "off" | "on_nc"
    search.py             section 5.6
    evaluate.py           first episode of each env; an optional goal_fn replaces the goal latent
    align.py              section 5.7: every map and control
    probe.py              ridge and MLP probes, canonical correlations, participation ratio
    stats.py              paired bootstrap
  scripts/
    step0_probe.py  step1_controls.py  collect.py  train.py  own_task.py
    pairs.py  align.py  swap.py  report.py  run_gate.sh
  tests/
    test_sim.py  test_render.py  test_backbone.py  test_nets.py  test_learner.py
    test_align.py  test_evaluate.py
  runs/                   outputs; do not commit checkpoints or data
```

Rules for all code:

- **Random numbers.** No function calls `torch.manual_seed` after the start of a script.
  Evaluation, scene sampling, goal images, and the search each take a `torch.Generator`.
- **Independent runs.** Each run has its own seed. The three arms of one form and seed share one
  offline file. No other file passes between runs before the alignment step.
- **Run record.** Each checkpoint stores the form, the backbone name, G, the hash of the PCA
  file, the `SimConfig`, the arm, the seed, the git commit, and the return value of
  `check_environment()`.
- **One lock for one table.** A script that reads two run records stops when their package
  versions or their backbone hashes differ.
- **Input checks.** A script that reads two records stops when they do not fit. The message
  names both values. Example: `pairs.py` gets two runs with different `SimConfig`.
- **Smoke mode.** Every script takes `--smoke`. It runs the full path on CPU in under two
  minutes with 16 envs and tiny counts.
- **Failures stay visible.** A failed run keeps its log. `report.py` lists it. No script
  replaces a failed step with a fallback without a line in the report.

A run directory is `runs/<form>_<bb>_<arm>_s<seed>/`, where `<bb>` is `dinov2`, `siglip`,
`augreg`, or `resnet18`.

---

## 8. Tests

Each test runs on CPU in seconds, except the one marked slow.

| Test | Checks |
|---|---|
| `test_scripted_success` | Each form succeeds in at least 90 percent of 256 episodes. |
| `test_sim_rng_isolated` | The global random state is the same before and after 50 steps and a reset. |
| `test_step_does_not_reset` | After the last step the state still holds the last pose. |
| `test_render_range_subpixel_forms` | The three renderer facts of section 4. |
| `test_scene_image_has_no_goal` | The scene image does not change when the goal changes. |
| `test_backbone_shapes` (slow) | Each backbone gives `[N, G, G, 64]` for G = 4 and 8. It downloads weights. |
| `test_world_model_has_no_action_argument` | `f_w` output does not change when the action changes and the predicted next `z_b` is held fixed. |
| `test_arm_off_blocks_gradient` | In arm `off`, `L_w` gives no gradient to `E_w`. In arms `on` and `on_nc` it does. In no arm does a world model term give a gradient to `E_b`. |
| `test_arm_on_nc_blocks_cloning_gradient` | In arm `on_nc` the cloning loss gives no gradient to `E_w` or `E_b`, and it gives one to the actor. In arms `on` and `off` it reaches the encoders. |
| `test_no_decoder_gradient` | No probe or decoder gives a gradient to an encoder. |
| `test_buffer_next_row` | The next features of a sampled row belong to the same episode, also at the last step. |
| `test_nstep_target_stops_at_episode_end` | A 5-step window never crosses an episode end. |
| `test_eval_keeps_global_rng` | The global random state is the same before and after `evaluate`. |
| `test_goal_fn_replaces_goal` | With a `goal_fn`, the actor and critic never see the native goal latent. |
| `test_rotation_recovers_known_map` | `fit_rotation` recovers a known rotation from 500 noisy pairs. |
| `test_rank_k_keeps_only_shared` | With 3 shared and 5 independent dimensions, the rank-3 map carries the shared part only. |
| `test_mapped_latent_is_normalized` | Every map and control returns a latent that passed the LayerNorm. |
| `test_record_mismatch_raises` | Two runs with different `SimConfig` stop `pairs.py` with a clear message. |
| `test_version_mismatch_raises` | `check_environment` stops when an installed version differs from its pin. |
| `test_weight_hash_mismatch_raises` | `load_backbone` stops when the weight file has a wrong SHA-256. |
| `test_run_records_must_share_lock` | Two runs with different package versions stop `pairs.py`. |

---

## 9. Steps to run

Each step has a pass rule. `run_gate.sh` stops at the first step that fails its rule and writes
the report of section 11 with what it has.

### Step 0. Do the frozen features hold the scene?

```
python scripts/step0_probe.py --backbone vit_small_patch14_dinov2.lvd142m  --form pusher  --scenes 20000 --grids 4 8
python scripts/step0_probe.py --backbone vit_base_patch16_siglip_224.webli --form gripper --scenes 20000 --grids 4 8
```

For each G: fit the PCA on 10,000 scenes. Fit a ridge probe and an MLP probe (two layers of
256, Adam, rate 1e-3, 3,000 steps, batch 256) from the features to the box position and the
robot position on the same 10,000. Report the error on the other 10,000.

**Pass:** the MLP probe finds the box position with a median error of at most 0.10 m. Take the
smallest G that passes, for each backbone. Write the choice to `runs/step0/choice.json`. Every
later script reads G from that file.

**Fail:** no G passes for a backbone. Then, in this order: try a fallback backbone; try the
full token grid without pooling; try 448 pixels. If none passes, stop. Section 11.4 states what
to do next.

### Step 1. Do the scripted controllers work?

```
python scripts/step1_controls.py --envs 256 --seeds 0 1 2 3 --noise 0.0 0.2
```

**Pass:** each form succeeds in at least 90 percent for every seed and both noise values.

### Step 2. Train 18 runs

Two forms, three arms, three seeds.

```
for seed in 0 1 2; do
  python scripts/collect.py --form pusher  --seed $seed --envs 256 --steps 800 --noise 0.2
  python scripts/collect.py --form gripper --seed $seed --envs 256 --steps 800 --noise 0.2
  for arm in on off on_nc; do
    python scripts/train.py --form pusher  --arm $arm --seed $seed --envs 256 --steps 12000
    python scripts/train.py --form gripper --arm $arm --seed $seed --envs 256 --steps 12000
  done
done
```

- The pusher uses the DINOv2 backbone and the gripper uses the SigLIP backbone, unless step 0
  chose a fallback. `--backbone` overrides.
- The offline file is `runs/offline/<form>_<bb>_s<seed>.pt`.
- Every 500 steps the run evaluates the mean action on 2 by 128 episodes with env seeds 1000
  and 1001. It logs success, every loss, the standard deviation of each `z_w` dimension, and
  the participation ratio of `z_w`.
- The saved checkpoint is the best one on those seeds. No reported number uses those seeds.

**Pass for a run:** it finishes, and its participation ratio at the saved checkpoint is at
least 2. The first version of this plan said 4; section 15, decision 3 gives the reason.

### Step 3. Own task

```
python scripts/own_task.py --run <run> --seeds 3000 3001 3002 3003 3004 3005 --envs 256
```

It reports the mean action, the sampled policy, and the search, each on 1,536 episodes.

**Rule G1:** the search success is at least 70 percent in every run.

**Match rule for H2:** for each form, the mean search success of arm `on` and arm `off` differ
by at most 5 points, and their mean participation ratios differ by at most a factor of 2.
Otherwise the report marks H2 as confounded.

Arm `on_nc` has no match rule. It needs rule G1 only. Without the cloning gradient the encoder
can learn more slowly, so a failure of G1 in this arm is a result to report, not a reason to
tune it.

### Step 4. Maps, offline reads, and the body measures

```
python scripts/pairs.py --a <run A> --b <run B> --scenes 6000 --seed 7
python scripts/align.py --pairs runs/pairs/<A>__<B>.pt
```

Pairs, for each arm:

- **Cross-form:** pusher seed i with gripper seed i, for i = 0, 1, 2, in both directions. These
  are 6 directed pairs.
- **Same-form:** pusher seeds (0,1), (1,2), (0,2), and the same for the gripper. They show the
  cost of a different seed alone.

Offline reads on the 1,000 report scenes:

1. **Position read.** Fit an MLP probe from the native `z_w` of robot B to the box position.
   Apply it to the mapped latents of robot A. Report the median error in metres for every map.
2. **Value read.** For 1,000 states of robot B, compare its critic under the mapped goal with
   its critic under the native goal: the rank correlation over 9 candidate actions, and the
   share of states with the same best candidate.

Body measures, for each run and each pair:

1. **Probes.** MLP probe R squared from `z_w` to the box position and to the robot position.
   The same from `z_b`.
2. **Shared directions.** Fit canonical correlations between the `z_w` of A and the `z_w` of B
   on the fit scenes. Count the correlations above 0.9 on the report scenes. The world is the
   same and the bodies are independent, so shared directions are world directions.
3. **Reverse check.** Make 6,000 scenes where the robot pose is the same for both robots and
   the box poses are independent. Count the shared directions again.
4. **Spectrum.** The singular values of `Z_B @ Z_A.T`, and the participation ratio of each
   `z_w`.

Two more controls show what the frozen backbones do alone:

- Fit `rotation` between the pooled features of the two backbones, each reduced to 32
  dimensions by PCA. Report the position read.
- Fit `rotation` between the `z_w` of two untrained copies of the networks. Report the position
  read.

### Step 5. The swap test

```
python scripts/swap.py --donor <run A> --recipient <run B> --align runs/align/<A>__<B>.pt \
    --select-seeds 2000 2001 2002 2003 2004 2005 --report-seeds 3000 3001 3002 3003 3004 3005 --envs 256
```

For each episode:

1. The env of the recipient draws the start and the goal.
2. Render the goal scene with the body of the donor. Encode it with the backbone and the `E_w`
   of the donor.
3. Map the latent with one map of section 5.7.
4. The recipient runs the episode with its own images, networks, and search. The mapped latent
   replaces its goal latent for the whole episode.
5. Success is the success flag of the env.

Every map of section 5.7 runs on the same episodes. Report 1,536 episodes for each map on the
report seeds, with the search and with the mean action.

```
retention = (success(map) - success(mean)) / (success(native) - success(mean))
```

**Second variant, report only.** The goal latent comes from the last frame of a successful
episode of the donor on the same start and goal. Leave out the episodes where the donor fails
and report how many.

### Step 6. Report

```
python scripts/report.py --root runs --out runs/report.md
```

Intervals are paired bootstrap 95 percent intervals over episodes, 10,000 resamples. Where a
rule uses the best control, compute the best control again in every resample.

---

## 10. Success and failure criteria

Fixed before the first run. All numbers come from the report seeds. "Directed pairs" are the 6
cross-form pairs of step 4.

### 10.1 Preconditions

| Id | Criterion | If it fails |
|---|---|---|
| P0 | Step 0 passes for two different backbones. | No verdict. Section 11.4, case A. |
| P1 | Step 1 passes. | No verdict. Repair the controller. |
| P2 | All 18 runs finish and pass the participation ratio rule. | No verdict for the arm that fails. Section 11.4, case B. |
| P3 | Rule G1 holds in all 18 runs. | No verdict for the arm that fails. Section 11.4, case C. |

One repair round is allowed for the preconditions. A second failure is a reported result. A
failure of P2 or P3 in arm `on_nc` alone does not block the verdict on arms `on` and `off`.

### 10.2 H1, for each of the three arms alone

Let `d` be the success of `rotation_k` minus the best of `random`, `shuffled`, and `mean`, with
the search.

| Verdict | Criterion |
|---|---|
| **Pass** | `d` has an interval above zero in all 6 directed pairs, **and** the median retention over the 6 pairs is at least 0.5, **and** the position read of `rotation_k` has a median error of at most 2 times that of `native`. |
| **Strong pass** | Pass, with a median retention of at least 0.7. |
| **Fail** | `d` has an interval above zero in fewer than 4 of the 6 pairs, **or** the median retention is below 0.25. |
| **Weak** | Everything between pass and fail. |

Checks that qualify a pass. The report states each one as true or false.

- **Q1.** `identity` passes too. Then the spaces were equal before the map. Find the cause
  before any claim.
- **Q2.** The rotation between raw backbone features reads the position within 20 percent of
  the rotation between `z_w`. Then the backbones do the work, not the training.
- **Q3.** The same-form pairs and the cross-form pairs have retention within 0.05. Then the
  form adds no difficulty here.
- **Q4.** `oracle` and `rotation_k` have success within 3 points. Then a goal of a few numbers
  explains the transfer, as expected in the gate.

### 10.3 H2

H2 compares arm `on` with arm `off`. It has a verdict only when P2, P3, and the match rule hold
for both of them.

Let `r` be the retention of `rotation_k` in arm `on` minus arm `off` for one directed pair.

| Verdict | Criterion |
|---|---|
| **Supported** | `r` is above zero in all 6 directed pairs with the search, **and** in all 6 with the mean action, **and** in all 6 at the fixed rank k = 4, **and** the interval of the mean of `r` over the pairs is above zero. |
| **Reversed** | The same conditions with `r` below zero. |
| **Not supported** | Everything else. |
| **Confounded** | The match rule fails. |

### 10.4 Decision

| H1, arm `on` | H1, arm `off` | H2 | Decision |
|---|---|---|---|
| pass | fail or weak | supported | **Go.** This is the result that the paper wants. |
| pass | pass | not supported | **Go with H1 only.** The cloning loss or the backbones can be the shared cause. Section 10.5 reads arm `on_nc` to tell them apart. |
| pass | any | confounded | **Go with H1 only.** Repair the weaker arm before any H2 claim. |
| fail or weak | pass | reversed or not supported | **Stop and inspect.** Prediction hurts the shared structure here. |
| fail | fail | any | **Stop.** Use section 11.4 to choose a pivot. |
| any other combination | | | **No claim.** Report it and discuss before more runs. |

### 10.5 The third arm

Arm `on_nc` does not change the decision of section 10.4. It states what the decision means.

| H1, arm `on` | H1, arm `on_nc` | Reading |
|---|---|---|
| pass | pass | Prediction alone is enough. The shared teacher is not needed. This is the strongest form of H2. |
| pass | fail or weak | Transfer in arm `on` needs the shared teacher. Do not claim that prediction alone is the cause. |
| pass | no verdict (G1 fails) | The encoder does not learn the task without the cloning gradient. Nothing follows for H2. |
| fail | pass | The cloning gradient hurts the shared structure. Use `on_nc` as the main arm and repeat the H2 comparison against an `off_nc` arm. |
| fail | fail | As section 10.4. |

An `off_nc` arm (no world model loss and no cloning gradient on the encoder) is not in the
first batch. It runs only in the outcome named above.

---

## 11. The report that the run must produce

`runs/report.md` has these parts, in this order. A missing value is written as "not measured",
with the reason.

### 11.1 Verdict block

```
Gate verdict:        GO | GO WITH H1 ONLY | STOP AND INSPECT | STOP | NO CLAIM
H1, arm on:          pass | strong pass | weak | fail | no verdict
H1, arm off:         pass | strong pass | weak | fail | no verdict
H1, arm on_nc:       pass | strong pass | weak | fail | no verdict
Third arm reading:   the row of section 10.5 that applies
H2:                  supported | reversed | not supported | confounded | no verdict
Preconditions:       P0 .. P3, each pass or fail
Qualifiers:          Q1 .. Q4, each true or false
Commit, date, and the check_environment() record of each machine
Deviations from PLAN.md: a list, or "none"
```

### 11.2 Criterion table

One row for each criterion of section 10: the measured value, the threshold, pass or fail, and
the path of the file that holds the number.

### 11.3 Detail tables

1. **Step 0:** for each backbone and G, the box and robot position error (ridge and MLP,
   median and 90th percentile), and the chosen G.
2. **Step 1:** scripted success for each form, seed, and noise value.
3. **Training:** for each of the 18 runs: final and best evaluation success, the step of the
   best checkpoint, the participation ratio, the smallest per-dimension standard deviation of
   `z_w`, the final value of each loss, and the world model error at 1, 2, and 4 steps.
4. **Own task:** mean action, sampled policy, and search success for each run, with intervals.
5. **Maps, offline:** for each directed pair, arm, and map: position read error, value read
   rank correlation, and best-candidate agreement.
6. **Swap:** for each directed pair, arm, and map: success with the search and with the mean
   action, with intervals; retention; the chosen k; the scale `s`.
7. **Retention against k:** for each directed pair and arm, retention at every k of
   section 5.7.
8. **Failure split of the swap:** for `rotation_k`, the final distance from the box to the
   goal in the failed episodes (median, and the share within 0.6 m), and success against the
   goal distance in three bins.
9. **Body measures:** every number of step 4, for each run and pair.
10. **Same-form pairs:** the swap table again for those pairs.
11. **Second variant:** the swap success with goals from completed donor episodes.
12. **Failed runs and repairs:** each one with its log path and cause.

### 11.4 What a failure tells us

The report states which case applies and gives the numbers that support it.

| Case | Signs | Likely cause | Next experiment |
|---|---|---|---|
| A. Features | Step 0 fails; position error above 0.10 m for every option | Frozen features are too coarse for this scene | Train a small convolutional encoder from scratch for each robot. H1 then has no shared prior from pretraining. |
| B. Collapse | Participation ratio below 2, mostly in arm `on` | The prediction loss shrinks the latent | Add a variance term to the latent, or use a cosine loss. Run the arm again. |
| C. Own task | Search success below 70 percent | Learning from frozen features is too weak, or the scripted data is too narrow | More training steps; goals relabelled in hindsight; finer features. |
| D. Map fails offline | Position read of `rotation_k` far above `native`; `ridge` also fails | The two latents do not share a linear structure | Test a learned nonlinear map as a ceiling. If it works, the claim becomes "a small translator", not "a rotation". |
| E. Rotation fails, ridge works | `ridge` passes, `rotation_k` does not | The spaces are linearly related but not by a rotation | Report ridge. Test whitening before the rotation. |
| F. Offline works, closed loop fails | Position read is good, swap success is low, failed episodes end near the goal | The critic of robot B is sensitive off its own goal distribution | Train with noise on the goal latent; check the normalization rule. |
| G. Body leak | The robot position is readable from `z_w`; the reverse check finds shared directions; retention rises sharply at small k | The body sits in `z_w` and breaks the full map | Add a loss that makes `z_w` equal for one scene drawn with two robot poses. |
| H. Only same-form works | Same-form retention is high, cross-form is low | The form or the backbone changes the latent structure | Swap the backbones between the forms to see which one causes it. |
| I. Both arms pass | H1 passes in arm `off` too | Cloning or the backbones align the robots | Read arm `on_nc` (section 10.5) and the backbone controls of step 4. If `on_nc` passes too, run `off_nc`. |

---

## 12. What nobody has tested

This plan was written without a GPU. Everything outside section 4 is a design, not a result.

**Not tested at all**

- Any training run. No network of section 5.4 has trained.
- The learner, the buffer, the search, the evaluation, the maps on real latents, the report.
- Every command of section 9 except the scripted controllers and the small step 0.
- Memory use and speed on the RTX 5090.
- Any GPU code path. The locked environment ran on CPU only, with the GPU hidden.
- The lock on Windows. `uv.lock` holds the Windows entries, but no Windows machine installed
  it. If `uv sync --locked` fails there, stop and report the message. Do not relax a pin to get
  past it.

**Where a problem is most likely, in order**

1. **Learning from frozen features.** The team code learned from 16 exact numbers. Here the box
   position comes through a frozen backbone with an error near the task tolerance. Rule G1 can
   fail. Step 0 is the early warning.
2. **Arm `off` from images.** Without the prediction loss, the image encoder learns from a
   sparse reward and the cloning loss only. It can train worse than arm `on`. The match rule
   catches this, and H2 then has no verdict.
3. **Collapse in arm `on`.** No decoder anchors the latent any more. The LayerNorm fixes the
   size of each latent but does not stop all latents from becoming alike. Watch the
   participation ratio from the first evaluation.
4. **The goal image.** The critic of robot B sees goal latents from its own images in training.
   A mapped latent can fall outside that range even after the LayerNorm. Case F of section 11.4
   covers this.
5. **The scripted pusher.** It needs about 90 steps of 200. A slow start leaves little time.
   Its success is 96.5 percent, not 100.
6. **Pooling.** The SigLIP grid has 14 cells on a side. Pooling to G = 8 uses windows that
   overlap. Step 0 measures the effect.
7. **Half precision.** Features are stored as `float16`. Check that the PCA output stays inside
   the range of `float16`.
8. **The first download.** The backbone weights come from the Hugging Face hub on first use. A
   machine without network access needs the cache copied by hand. The SHA-256 check still runs
   on a copied file.
9. **Thresholds.** The numbers 0.10 m, 70 percent, 0.5, and 0.7 are judgments made before any
   data. If a precondition threshold proves wrong, change it in a commit before the swap runs,
   and state it under "Deviations".

---

## 13. Prompts for Claude Code

Give Claude Code one prompt at a time, in this order. Start each one in a fresh session. Do not
start a prompt before the stop rule of the one before it holds.

### Prompt 0. Standing rules (paste at the start of every session)

```
You work in the folder lgt/ on the branch Munish. Read lgt/PLAN.md in full before you write code.
PLAN.md is the specification. Rules:
1. Do not change a threshold, a seed list, a map definition, or a decision rule of PLAN.md.
   If you think one is wrong, stop and tell me why. I decide.
2. Selection uses env seeds 2000 to 2005. Reported numbers use env seeds 3000 to 3005.
   Never choose anything on the report seeds.
3. No function calls torch.manual_seed after the start of a script. Pass torch.Generator objects.
4. Report every failure with its log. Do not replace a failed step with a fallback unless
   PLAN.md names that fallback, and then write it under "Deviations".
5. Do not import the qwm package. lgt/ stands alone.
6. Keep the code simple: plain functions, plain dataclasses, no plugin layers.
7. Every script has --smoke and must pass it on CPU before any GPU run.
8. When a step of section 9 fails its pass rule, stop. Write the report of section 11 with
   what exists. Do not continue to the next step.
9. Install with `uv sync --locked` in lgt/ and run with `uv run --locked`. Never run pip
   install, uv add, or uv lock --upgrade. If a package is missing, stop and tell me. Every
   script calls lgt.lock.check_environment() first and loads a backbone only through
   lgt.lock.load_backbone().
```

### Prompt 1. Simulator, renderer, backbone, step 0 and step 1

```
Goal: first run `uv sync --locked` and print lgt.lock.check_environment(); show me the output.
Then build src/lgt/sim.py, render.py, backbone.py, probe.py, the tests for
them from PLAN.md section 8, and scripts/step0_probe.py and scripts/step1_controls.py.
Start from lgt/reference/. Keep its behaviour: the scripted success rates of PLAN.md section 4
must still hold.
Then run step 0 and step 1 of section 9 on the GPU.
Done when: all tests pass; runs/step0/choice.json exists; you give me the step 0 table and the
step 1 table of section 11.3 and say if P0 and P1 pass.
Stop rule: if step 0 fails for a backbone, follow the fail order in step 0 and report each try.
```

### Prompt 2. Buffer, networks, learner, search, evaluation

```
Goal: build src/lgt/task.py, buffer.py, nets.py, learner.py, search.py, evaluate.py and their
tests from PLAN.md sections 5.4 to 5.6, 6, and 8, and scripts/collect.py, train.py, own_task.py.
Before any long run: train one pusher run in arm on for 2,000 steps. Show me the evaluation
success curve, every loss, the participation ratio of z_w, and the peak GPU memory.
Done when: all tests pass, the smoke mode of every script passes on CPU, and the short run shows
a rising evaluation success and a participation ratio of at least 4.
Stop rule: if the short run does not learn, do not start the 18 runs. Tell me which loss or
measure looks wrong. Check these first: the n-step target at episode ends, the target copies,
the goal latent in the bootstrap, the cloning loss on the offline half only.
```

### Prompt 3. The 18 runs and the own-task measure

```
Goal: run step 2 and step 3 of PLAN.md section 9 for all 18 runs (two forms, arms on, off, on_nc,
three seeds).
Done when: you give me detail tables 3 and 4 of section 11.3 and the verdict on P2, P3, and the
match rule for H2.
Stop rule: if P2 or P3 fails for arm on or arm off, stop. A failure in arm on_nc alone does not
stop the gate; report it. Name the case of section 11.4 that fits and give
the numbers that support it. Do not tune a hyperparameter on the report seeds.
```

### Prompt 4. Maps, swap test, report

```
Goal: build src/lgt/align.py, stats.py, scripts/pairs.py, align.py, swap.py, report.py and their
tests. Run step 4, step 5, and step 6 of PLAN.md section 9.
Done when: runs/report.md exists with every part of section 11, in that order.
Rules: every mapped latent passes the LayerNorm of the recipient. Every map runs on the same
episodes. Choose k and the ridge weight exactly as section 5.7 states.
```

### Prompt 5. Independent check of the report (fresh session, no earlier context)

```
Read lgt/PLAN.md and runs/report.md. Your job is to find errors in the report, not to confirm it.
Check: (1) every number in the criterion table against the file it names; (2) that no selection
used env seeds 3000 to 3005; (3) that the best control was computed again inside each bootstrap
resample; (4) that the identity, random, shuffled, and mean maps pass through the same code path
as rotation_k; (5) that arms on and off differ only in the detach of z_w in the world model loss,
and that arms on and on_nc differ only in the detach of the latents in the cloning loss; (6) that the verdict block follows the tables of PLAN.md section 10 exactly.
Report each error with the file and line. Do not edit the report.
```

---

## 14. After a pass

In this order: tasks with two to five steps, where the waypoints of robot A come from a
completed episode; step orders that robot B never trained on; a goal that holds more than a
position; a third form and a chain of two maps; different cameras; a 3D simulator.

## 15. Decisions made

Decisions 1 and 2 were made on 2026-12-05. Decisions 3 to 6 were made on 2026-12-07, after the
first runs and before any swap ran. `runs/deviations.md` lists every deviation for the report.

1. **Measure the body leak first.** No loss removes the body from `z_w` in the gate. Step 4
   measures the leak. The loss of case G in section 11.4 is added only if the leak blocks the
   transfer.
2. **The third arm runs in the first batch.** Arm `on_nc` trains with arms `on` and `off`, on
   Logan's GPU.
3. **The P2 threshold is 2, not 4.** The first full gripper run reached 100 percent
   evaluation success with a participation ratio of 2.26. The gripper task needs only the box
   position, which is two numbers, so this is not a collapse. Munish decided the change.
4. **The world model target is the live encoder with a stop-gradient, not the Polyak copy.**
   With the Polyak copy, the one-step error of the gripper world model at the saved checkpoint
   was 0.0064, against 0.00045 for "nothing moves" (the pusher: 0.0040 against 0.0064). The
   copy lags the live encoder by more than one step of scene motion. A side test with the
   live target (gripper, arm `on`, 3,000 steps) gave errors below "nothing moves" at 1, 2,
   and 4 steps (0.0010 against 0.0013, 0.0014 against 0.0023, 0.0024 against 0.0052), 100
   percent evaluation success, and a participation ratio of 2.8. Munish decided the change.
   All 18 runs started again. The two finished runs of the first version are in
   `runs/ema_*`.
5. **A whitened rotation is reported next to the registered maps.** On the selection scenes
   of an early pair file, the two robots shared two directions with correlation 0.99, a ridge
   map read the box position at 0.15 m, and the registered rotation read it at 0.50 to
   0.58 m. This is case E of section 11.4. The registered rule did not change: `rotation_k`
   stays the primary map of section 10. The `whitened` map gives the data for the next
   experiment of case E in the same run.
6. **The gate runs on the GPU of Munish.** Logan did not run it. A cron entry starts
   `scripts/gpu_watch.sh` once a minute; it starts `scripts/run_gate.sh` when the GPU is idle.


## 16. Sources

- Plato's Key: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- Q-Learning With World Models: arXiv 2608.17163
- Demo-JEPA: arXiv 2605.20811
- Social-JEPA: arXiv 2603.02263
- Platonic Representation Hypothesis on World Models: arXiv 2608.23720
- Policy Stitching: arXiv 2309.13753
