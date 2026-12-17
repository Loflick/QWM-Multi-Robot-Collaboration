# Design files of the three pieces of decision 30

Status on 2026-12-13: design. Nothing of these files is built. No learner has trained on a new task.

`LABELS.md` decision 30 starts three pieces beside the notes on the clips: the other four tasks,
the motion model inside the planner, and the camera. Seven agents designed them on 2026-12-13, one
file each, and no agent saw the report of another. The main session fixed the frame decisions
below from the seven reports, and each file was then adapted to them.

| File | Content |
|---|---|
| `KIT.md` | The task seam and the kit: how the world takes a task as a case, with Deliver unchanged bit for bit. Phase 0 of the build |
| `ROUTE.md` | Task Route: three rooms, two gates, two pads, a mover |
| `FETCH.md` | Task Fetch: a wedge crate on a pad holds a gate open, an item in one of two store rooms |
| `COOK.md` | Task Cook: two ingredients into a pot in order, a cook time, a dish to the counter |
| `BUILD.md` | Task Build: three parts into a channel with a dead end, deepest slot first |
| `CAMERA.md` | The fixed camera: a renderer for many scenes at once, and the options for the open camera question |
| `PLANNER_HOOK.md` | How a penalty reads the motion model in each action rule, and the identity property |
| `RETRY_LOOP.md` | The fast loop for one body (2026-12-16): label a failed scene, retry it with the penalties of its labels, label a failed retry again |
| `STUCK_PILOT.md` | The pilot of 2026-12-16: a draft penalty for the label `stuck`, the first loop with a real penalty on the development scenes, and its controls |
| `SECOND_TRY.md` | Plain second tries with no label and no penalty (2026-12-16): how many failed scenes of each task and body stay failed |
| `FASTER_TRAINING.md` | Labels during the training (2026-12-16): the same success with less training, three arms, the measure, a pilot that shows no shorter training, a second pilot of two other modes that misses its gate, and the follow-up for the second machine |

Each file ends with its open questions for the user. A number in a file is marked as measured or
as an estimate. The measurements of the design agents ran on the CPU with temporary scripts that
are not kept, so the build measures each value again.

## The frame decisions FD1 to FD10

The main session made these decisions on 2026-12-13. They are technical decisions of the build.
Munish can change each of them.

- **FD1.** Failed end. A task rule can end a scene as failed: terminated true, reward 0,
  info["failed"] true, info["success"] false. A failure wins over a success in the same step. The
  rule for each task: a state from which no action can lead to success ends the scene as failed.
  The five scripts that counted `terminated` as a success now read info["success"]
  (qwm/evaluate.py:43, scripts/train.py:109, scripts/collect_offline.py:50,
  scripts/record_episodes.py:68, scripts/run_controls.py:56; done by the main session).
- **FD2.** The seam. A task is a stateless object in qwm/workshop_tasks/<task>.py. Its tensors
  live on the env, so snapshot and restore hold them. Interface: name; fields; layouts; sizes(cfg);
  tensors(env); regions(env); fallback(env); reset(env, mask, points); rules(env) -> failed [E];
  success(env) -> [E]; progress(env) -> (error in m [E], share of the chain done [E]); target(env)
  -> (vec_a [E,2], vec_b [E,2], goal [E,2]) in metres; observe(env) -> [E,T]; extra_state(env) ->
  dict; subgoal(env) -> Subgoal; draw(state, spec) -> DrawList.
- **FD3.** Observation. The core builds local = [columns 0:9 as now | T task columns | time |
  pillar minus robot, 2 for each pillar | gate_closed, 1 for each gate | mover minus robot and
  mover velocity, 4 for each mover]. A task gives only its T columns. The core builds
  decoder_target = [vec_a, vec_b, held flag, share of the chain done]; vec_a and vec_b are the two
  vectors of target(), divided by the arena half size. The goal of target() fills columns 5:9.
- **FD4.** Gate. Core part. The layout gives the boxes gates [G,4]. gate_closed [E,G] is saved. A
  task calls env.set_gates(want_closed [E,G]). The core closes a gate only when its box is free of
  the robot disc, of each present crate, and of a tow link; else the close waits. A closed gate is
  a wall for a body and a crate. The arm of a grip passes above it. The routing graph of the script
  holds the static walls only and treats a gate as a door.
- **FD5.** Mover. Core part with no contact: the core moves it on its track in each physics step
  and it pushes nothing. The core gives mover_touch [E,V]: true when the robot disc or a present
  crate overlapped the mover in a physics step of this control step. A task rule decides what a
  touch does.
- **FD6.** crate_on [E,N] is a core tensor (an absent crate has no contact and no latch). A stage
  and a timer are task tensors.
- **FD7.** The constants of a task are a frozen dataclass in the task file. They are not run
  options. A change of a constant is a commit. The wall maps of a task are in the task file.
- **FD8.** Script. The shared script reads Subgoal(kind [E]: CARRY, GO, WAIT, or TAKE; crate [E];
  point [E,2]; settled [E,N]; speed [E], a cap from 0 to 1). CARRY: go to the crate, latch it,
  bring it to the point, release it. GO: go to the point with the latch off. WAIT: no motion, the
  latch stays as it is. TAKE: go to the crate, latch it, then stand still with the latch on. A task
  expresses each small rule through its subgoal. The jam rule is off in WAIT and TAKE. A memory
  that a rule needs is a task tensor, so it is saved.
- **FD9.** Picture. Each task gives the draw list for the camera of qwm/camera.py (discs, rings,
  boxes, segments, each with a colour). A state with no geometry (a gate state, a pad state, a
  stage, a timer) gets a visible sign. A record holds each state that the picture shows. The states
  are stored and a picture is rendered on request.
- **FD10.** Files of a task: qwm/workshop_tasks/<task>.py, tests/test_task_<task>.py,
  jev/design/<TASK>.md.

`KIT.md` section 16 holds the additions that the task designs made necessary.

## Build order

1. Phase 0: the seam and the kit (`KIT.md`), with the golden test that Deliver does not change.
   The camera and the planner hook are built at the same time, in their own files.
2. Phase 1: the four tasks, each in its own files, at most three build agents at one time.
3. For each task: the scripted success of each body, then the prior data and the baseline of
   `LABELS.md` decision 18 on the GPU.
