# Failure labels and a rule file: record of the talk of 2026-12-12

Status on 2026-12-12: this file records a talk between Munish and Claude. It holds decisions of Munish
in his own words, and proposals of Claude that are marked as proposals. The loop of labels, penalties,
and practice is not built, and no experiment on it has run. The world exists, and two runs of plain
training ended (section 8.5). The view of Logan is not recorded. Section 7 holds the check of prior work and section 8 the
decision on the simulator, both of 2026-12-12.

Update of 2026-12-14: section 11 holds the notes of Logan on the Deliver clips, a draft of the label
list with written tests, and the result of the labelling model on that draft. The list is not frozen.

Update of 2026-12-15: the notes of Munish are in. Section 12 holds the two sets of notes together
and three questions on the draft list. The Build baseline of the second machine is in (section 10.6).

Update of 2026-12-16: section 13 holds the label round with a second hosted model,
`gemini-decision-2` of Google (decision 40). Munish then took this model as the labelling model
(decision 41).
The code of the fast loop is built (`design/RETRY_LOOP.md`). It needs no label list. It runs no
retry on a real body before a label has a penalty.
The agreement scenes of Deliver (seeds 5000 to 5007) are recorded for step 5 (section 11.6,
point 4). No person and no model sees them before the list is accepted.
The pilot of decision 42 ran (section 14, `design/STUCK_PILOT.md`). One retry with a draft penalty
fixes 115 of the 142 failed development scenes with the label `stuck`. A plain second try with
other random draws and no penalty fixes 107, 92, and 97 of them. So a fixed count needs a plain
second try beside it, and the room for the loop on Deliver is small.
Plain second tries ran on Route and Cook also (decision 43, `design/SECOND_TRY.md`). Of 73 failed scenes
of Route none fails three plain tries, and of 150 of Cook 13 do. No task measured so far has room for a
retry of the same scene. Fetch and Build are open.
Munish then changed the claim to the speed of the training (decision 44). The design is
`design/FASTER_TRAINING.md`. The numbers of the pilot and of the plain second tries are of robots whose
training ended, so they do not speak about this claim.
The pilot of decision 45 ran (`design/FASTER_TRAINING.md` section 9): `reach` on Deliver, three seeds. The
labels repair more failed scenes at the first retry (55% to 60%, against 41% to 44% with no penalty). They do
not shorten the training: 14,000 steps to 0.90 on average, against 13,667 with retries only and 13,833 plain.
Decision 46 orders two other ways to use the label (`design/FASTER_TRAINING.md` section 10).
Both ran on 2026-12-16, and neither meets its gate. The label that the learner reads directly gives 12,167 steps
to 0.90 on average, against 13,833 plain, with no gain in one of three seeds. The penalty in each scene never
reaches 0.90. Section 11 of that file is the follow-up for the second machine: four new seeds and a control with
no label.

## 1. Where this comes from

E0b of `DESIGN.md` shows that a team that trains at a delay learns the delay itself, given enough
training (`e0/README.md`, last section). Munish then said:

- "I think the jev work in robotics is novel and makes sense. We may be looking at it from the wrong
  perspective though."
- "I think we should drop the idea of QWM integration and focus on just jev integration."
- "We need to drop the team task also in this context. Let's not stick to one robot or a team. I'm not
  decided on that yet."

No decision of `DESIGN.md` section 15 is rewritten yet. That needs Munish and Logan.

## 2. The idea

Munish: "What if we used jev as a label assistant to update models actions after a failure? The same
way we can rewrite rules for LLMS doing long horizon tasks, try to do the same thing for robotics. The
labels given can just be more specific details that are predefined."

In one paragraph. A robot fails a long task. A Jev model reads the recording of the attempt and selects
a label from a fixed list. The label changes what the robot does on the next attempt, as a new rule
changes what a language agent does. If the rule does not help, the failure becomes practice.

## 3. Decisions of Munish

| Number | Point | Decision | Words of Munish |
|---|---|---|---|
| 1 | The labels | A fixed list that a person writes. | "The labels given can just be more specific details that are predefined." |
| 2 | How a label changes the robot | A penalty in the planner, and training data. Not an input of the policy. | "I think 2 and 3." |
| 3 | When a failure becomes training data | After three failed retries with the label. **Replaced by decision 45 on 2026-12-16.** | "Let's say it gets labeled, then fails 3 times still. Then it becomes training data." |
| 4 | Where the correct action comes from | Practice in simulation. No person shows it. | "I'm leaning toward the simulation" |
| 5 | The form of a label | Several failures at one point, or a sequence of failures. | "3-4 labels could either name multiple failures at a single point or a signal to sequential failures." |
| 6 | The owner of a list | The task. Not the robot. | "I think a list per task. NOT a list per robot." |
| 7 | Whose failures a robot learns from | Its own, at first. Transfer between robots is a possible later experiment. | "Only from its own failures initially, that could be a later experiment but we'll see." |
| 8 | Robots and tasks | Each robot can physically do each task. | "ideally each robot should be able to physically complete the task. Nothing should hold it back." |
| 9 | A person in the loop | A person selects the label when the labeller is unsure, from the list only. | "Yes to that, but only from the label list." |
| 10 | The penalty of a label | Written once for the task, in terms of the task objects. | "Once for the task." |
| 11 | The life of a rule | Off after the retry. A rule file with evidence decides what stays. | "Off after retry"; "I like this rule file." |
| 12 | The claim | The robot ends at a higher success than training alone gives. **Replaced by decision 44 on 2026-12-16.** | "3" (of three sentences that Claude offered) |
| 13 | The scope | A full grid of 5 long tasks and 5 robots. | "5 long horizon tasks with 5 different robots. Moving things, navigating spaces, cooking/building things?"; "full grid with five robots that can each do every task" |
| 14 | The camera of the labeller | Fixed, on the scene. | "Fixed camera on scene" |
| 15 | What the robot plans with | Its own learned model, not a copy of the simulator. | "So we should do the robot's owned learned guess answers then right?" |
| 16 | Physical robot | None. The work is in simulation. | "I have no physical robot to finally test on." |
| 17 | The first run | Seed 0, all 5 robots, one task. | "We can try a seed 0 for all 5 robots on on task." |
| 18 | The plain baseline | The best action rule for each body, and a training that is long enough to flatten. | "Go with your recommendation." (2026-12-12; the recommendation of Claude was: "the best rule for each body and a training long enough to flatten, or the comparison is not fair") |
| 19 | What the penalty of a label reads | The robot's own prediction of its place, through a small trained read-out (option B of section 10.1). The true state of the simulator is a control only (option C). | "Let's do B with C." (2026-12-13) |
| 20 | The fifth body | The dozer is out. Another body takes its place. | "Swap the dozer for something else." (2026-12-13) |
| 21 | How the label list is made | The six steps of section 10.3. | "Let's go with that idea of making the labels list." (2026-12-13) |
| 22 | The stop rule of a training | A training needs success before it can stop. | "We do need a success before training can stop." (2026-12-13) |
| 23 | The page of clips for the notes | The page keeps one short line on how each body works. | "Go with 1." (2026-12-13; option 1 of Claude was to keep the lines, because they say how a robot works and not what went wrong, and both persons read the same lines) |
| 24 | The small room above the baseline | The task stays as it is. A larger scale follows only after a positive result. | "Let's keep the small room, we can always scale up if we get positive results" (2026-12-13; the answer to point 1 of section 10.5) |
| 25 | Which model predicts the move for the read-out of decision 19 | The small motion model (`move_action` of `readout.py`). The present pose is the pose that the robot observes. | "It has to be B." (2026-12-13; B in the table of Claude of that day was the small motion model, and A was the world model of the planner. A run with A as a comparison is not decided. Munish wants an answer to the objection that the motion model is a second model beside the planner.) |
| 26 | An ablation for the motion model | The work goes on with the motion model of decision 25. An ablation experiment must show that the gain comes from the labels and not from the motion model. Its design comes later. | "We'll push forward with the solution. We need to run an ablation experiment to show that the gains come from the labels not the outside model but that can be designed later." (2026-12-13) |
| 27 | Runs on two machines | A machine gets whole bodies or whole tasks. All runs of one body of one task stay on one machine. Section 10.6 holds the rule. | "Make that a rule established in documentation." (2026-12-13; "that" is the rule that Claude suggested the same day, after Munish said that Logan has a second machine with an RTX 5090: "give each machine whole bodies or whole tasks, and keep the baseline and the labels run of one body on the same machine.") |
| 28 | The split between the two machines | The tasks are split evenly between the two machines. The run script does not write a machine name. | "You don't need to do that. It's okay as long as the tasks are evenly split up." (2026-12-13; "that" is a machine name in `run.env`, which Claude had named as a gap) |
| 29 | Who writes the notes on the clips | Munish and Logan both write notes, as step 2 of section 10.3 says. | "We're both doing the labels." (2026-12-13) |
| 30 | The work beside the notes | Three pieces start now, with agent teams: the other four tasks, the motion model inside the planner, and the camera. The loop of labels follows the frozen list. | "Start on those three tasks with agent teams." (2026-12-13; "those three tasks" are the three pieces that Claude listed the same day as work that needs no label list. Munish also asked: "The real work starts once labels are done and arrives right?" Claude answered yes: the three pieces are preparation, and the loop is the experiment.) |
| 31 | The machine of the Fetch baseline | The second machine (Logan) runs the baseline of Fetch. Claude wrote the run message, and Munish sent it. | "Okay i sent it to him." (2026-12-13; before that: "Rework this message. His claude can fix issues and match our env if needed." The message lets the environment change and forbids a change of the settings, the commit, and the experiment code.) |
| 32 | Where a retry starts | At the beginning of the scene. | "From the beginning." (2026-12-13; the answer to question 8 of section 9, first part) |
| 33 | What differs between the retries | The retries use the same random draws as the failed attempt. After each failed retry the labeller labels the new attempt, and the next retry carries the penalties of each label so far. | "Same draws, but the scene gets labelled again after each failed retry. The labeller watches the new failed attempt. It may give a different label, because the robot now fails later or in another way. The next retry carries both penalties. Everything stays traceable: each change in what the robot does comes from a label." (2026-12-13; Munish took the second of two options of Claude in these words. Claude had said why something must differ: with the same draws and the same penalty, each retry is a copy of the first. This answers questions 7 and 8 of section 9. The other option, new draws with no label, stays as a baseline of the comparison, which is a proposal of Claude.) |
| 34 | The labelling model can be a paid service | Munish accepts the cost of a model behind an API as the labeller. Which model is not decided. | "I don't mind paying API costs for one." (2026-12-13; then: "Do research and find the specific models then." and "Give me some options about the models to use.") |
| 35 | The class of the labelling model | The labeller is a model of the Jev class. A general vision model is not an option for the labeller. | "The whole point of this was using a jev model like model..." (2026-12-13; the answer of Munish to four options of Claude, of which two were general vision models. Options C and D of section 10.7 are out as labellers. Which model of the class is not decided.) |
| 36 | The labelling model | The hosted Jev model through the API of its maker (option A of section 10.7, `jev-1.14.0` on 2026-12-13). | "So I think API jev is the best way to go." (2026-12-13. The open models of the class, options 2 and 3 of the talk, are not ordered. The camera settings and the first test are not decided.) |
| 37 | The Build baseline runs on the second machine | Munish sent the run message for the plain baseline of Build to Logan. Commit 6541582, the settings of the Deliver baseline, results to `jev-logan` under `jev/workshop/results/build_plain_s0/`. The run starts after the Fetch run on that machine. | "Sent to him. Still waiting on that first batch plus labels." (2026-12-13. The first batch is the Fetch results of Logan. The labels are the clip notes of Munish and Logan.) |
| 38 | The next test of the labelling model waits for the label list | The trail picture (the path of the robot drawn into one frame, `jev/design/JEV_PROBE.md`) and the label question are scored in one round, when the label list exists. The trail view is built; no request with it is sent before. | "You can score the trail test but I think we should just wait for the labels and do it in one swoop." (2026-12-13, the answer of Munish to the offer of Claude to run the trail test at once.) |
| 39 | The steps after the baseline of Fetch and Build run on the second machine | Munish sent the message for these steps to Logan: the action rule of each body (`action_rules.py`) and the development scenes (`rule_scenes.py`) for Fetch (commit cb8ba6a) and for Build (commit 6541582), each in its own checkout, with no code change. The rules file and each `eval_development.json` go to `jev-logan` under `jev/workshop/results/fetch_plain_s0/` and `build_plain_s0/`. The checkpoints and the records of the scenes stay on that machine. | "I sent him that message." (2026-12-15. The message is in the report of Claude of the same day.) |
| 40 | A second labelling model is tested | The model `gemini-decision-2` of Google (the Decisions API, released on 2026-12-15) gets the label round of decision 38 in place of the hosted Jev model: the same clips, the same questions, and the same scores. It is a model of the same class (yes or no and choice questions with a probability, and no written answer), so decision 35 holds. Decision 36 is not withdrawn: which model is the labeller after the test is open. | "this is an api key for gemini decision 2. I want to test this in place of Jev." (2026-12-15. The key is not in the repository. The result is in section 13.) |
| 41 | The labelling model is `gemini-decision-2` | The model `gemini-decision-2` of Google is the labelling model, in place of the hosted Jev model of decision 36. It is a model of the Jev class, so decision 35 holds. | "Let's go with decision 2." (2026-12-16. The answer to the line of Claude of the same day: "Which hosted model goes on as the labeller. My lean is `gemini-decision-2`, with one yes or no question per label." Claude reads "decision 2" as the name of the model. The form of the question, one yes or no question for each label, is the lean of Claude; Munish did not name it in his own words.) |
| 42 | A pilot of the loop starts before the list is final; Logan audits the open questions | The fast loop runs as a pilot on development scenes with the label `stuck` and a draft penalty of Claude (the proposal of Claude of 2026-12-16). The experiments wait. Logan audits the three questions of section 12.4 and decides them. The reading "start the loop" as the go for that pilot is of Claude. | "Give me the link to the questions. I'll let logan audit and decide. Start the loop now, we can wait a little on experiments." (2026-12-16) |
| 43 | The share of failures that stay failed on a plain second try is measured for the other tasks | Route and Cook run on the first machine, and Fetch and Build on the second machine, with no label and no penalty (`jev/design/SECOND_TRY.md`). Munish holds back the other proposal of the same list: a plain second try is not yet the comparison of each loop number, so section 5 stays as it is. | "Do 2. Don't do one 1 yet." (2026-12-16, the answer to the decisions 1 and 2 in the report of Claude on the pilot) |
| 44 | The claim is the speed of the training | The robot reaches the same success with less training when labels are in use. This replaces decision 12. Labels act during the training, and the runs on robots whose training ended do not test the claim. | "The whole point of the labels is to expedite the training process though." and, to the question if this claim replaces decision 12: "So yes I agree they can train to "completion" but how quickly is the goal." (2026-12-16) |
| 45 | Each attempt is training data, and the pilot runs | During the training each attempt goes into the training data at once, the corrected retries included. This replaces decision 3. Claude builds the method of `design/FASTER_TRAINING.md` and runs its pilot of about 5 hours on the GPU of the first machine. | "Yea let's do it." (2026-12-16, the answer to the question: "Are you OK with replacing decision 3 that way, and should I build this and run the 5-hour test on this machine's GPU?") |
| 46 | Both next tests run (Munish, 2026-12-16: "Let's ramp up to try both.") | One: the `stuck` penalty is on in each scene of the training. Two: the learner reads the label directly, with no penalty. `design/FASTER_TRAINING.md` section 10 has the design of Claude and the gate |

Two notes of Claude on decision 18 (not decided). The rule of a body is selected on scenes that are
not report scenes; the values of `WORKSHOP.md` section 13.6 come from the report scenes, so they do not
select it. "Flatten" needs a stop rule with a number, and no number is set.

Not decided by Munish:

- An answer to the objection "the penalty does not read the own prediction of the robot, because
  the motion model is a second model beside the planner". Munish on 2026-12-13: "Version 1 but
  version 2 made me even more worried." Version 1 is "the gain comes from the model and not from
  the labels" (decision 26 answers it with an ablation). Version 2 is this objection.

- One robot or a team. "I'm not decided on that yet."
- A failure that fits no label. "I'm not sure what to do if it fits no label. We could either opt to
  introduce new vocabulary or leave as is, or fall back to traditional training."

A remark, not a design rule. Munish compared the labels with unit tests for a robot task, and then
said: "I was just making the unit test connection, it doesn't need to become a guiding force of
design."

## 4. The loop (decisions of section 3, with proposals of Claude marked)

Two files.

- The task card. A person writes it once for a task. It holds the label list and one penalty for each
  label. Every robot shares it.
- The rule file. The loop writes it for one robot on one task. An entry holds a label, its measured fix
  rate, the date, and a state: on trial, standing, or retired.

The fast loop. The robot fails. The labeller reads the recording of the fixed camera and gives a label
with a probability. The planner of the robot adds the penalty of that label and the robot retries the
same scene. No weight changes. After the retry the penalty is off.

The slow loop. A labelled failure survives three retries. The simulator restores the scene and the
robot practises there. Its own successes are the correct actions.

Proposals of Claude (not decided):

- A label is a pair of what and when. The planner acts on the earliest sure label first. The practice
  of the slow loop restarts just before the first fault, not at the start of the task.
- Every list ends with "none of these". A failure with that label falls back to plain training. The
  list does not change during an experiment. A person adds a label later, when the pile of unlabelled
  failures is large, and the scenes used to write a label do not count in a reported result.
- Three failures after a label have three causes: a wrong label, a wrong or weak penalty, or a robot
  that has not learned the skill. Three sure and equal labels point to the second or third cause. Three
  unsure or different labels point to the first.
- A rule stays on by evidence. Stage 1: the same scene is retried with and without the penalty, which
  gives a fix rate. Stage 2: on scenes that the rule has not seen, its own failure falls, no other
  failure rises, and the time to finish stays inside a margin. Stage 3: after a training, the rule is
  switched off; if its failure does not come back, the rule is retired.
- The simulator computes the true label by a written test for each label. This gives the truth for the
  labeller and a form of the whole loop with exact labels, before a labeller model exists.
- A read-out turns the prediction of the learned model into the position, the speed, and the contact
  of the task objects, so that a penalty in task terms can act.
- One labeller model can read a different list for each task, because a model of the class takes the
  options as input. This needs a test.
- The labeller of a task trains on four robots and is tested on the fifth. This tests decision 6.

## 5. What the claim needs (proposal of Claude)

This section was written for decision 12. Decision 44 replaced that claim, and
`design/FASTER_TRAINING.md` sections 4 and 5 hold the comparison and the measure for the new one.

The claim is decision 12. E0b is the warning: a gap that a longer training removes is not a result.

- A ceiling. Plain training stops improving, on scenes that each robot can physically do.
- An equal budget. Plain training gets the same total compute as the loop, retries and practice
  included.
- A strong plain baseline. It practises the failed scenes more often, with no label.
- A control of the cause. A shuffled label removes the gain.

The same runs give two weaker sentences: the robot reaches the same success with less training, and
the robot fixes a failure with no training.

## 6. Known risks

- A study of the class (CORE, `LITERATURE.md` section 3.2) finds that a merged option gets 5 to 12
  points less probability than its parts. "None of these" is a merged option.
- The labeller works after the attempt, so the speed of the class is not what the idea uses. It uses
  the choice from a fixed list and the probability.
- A labelled failure can have a wrong prediction of the learned model as its cause. No penalty fixes
  that. Only the slow loop does.

## 7. Prior work

Three agents searched on 2026-12-12 (26, 30, and 24 tool calls). Each had the instruction to refute and
its own lens: robot failure diagnosis and correction; rule memories of language agents and the System
One class; the training claim from the side of reinforcement learning. No agent saw the report of
another. Most works of 2026 are read from the abstract only, and some older works from the memory of
the agent. Check each source before a citation.

The parts: P1 a label from a closed list. P2 the time of the first fault. P3 a probability that the
system uses. P4 a correction through a planner penalty with no weight change. P5 a rule memory with
measured evidence, promotion, and retirement. P6 escalation to training after repeated failures, with
practice that restarts before the fault. P7 one failure list across robot bodies. P8 a higher final
success than training alone.

| Part | State | Nearest works (read mark) |
|---|---|---|
| P1, P2 | Published as typed failures and a located fault, with text output | RoboFAC, arXiv 2505.12224 (excerpt): 6 failure types, "failure locating", corrections to a VLA. AHA, arXiv 2410.00371 (excerpt): 7 modes. ViFailback, arXiv 2512.02787 (abstract): "Diagnose, Correct, and Learn". CorrectVLA, arXiv 2608.29967 (abstract): 4 modes |
| P3 | Published for detection, not for a label list | VLA-Tug, arXiv 2611.08425 (abstract): calibrated detection, top-3 failure mode. JiL, arXiv 2611.30188 (abstract): a calibrated success probability schedules a takeover |
| P4 | Published | Sharma and others, arXiv 2204.05186 (excerpt): a correction becomes a residual cost of a planner. Objectives as Policies, arXiv 2611.18298 (abstract): a VLM writes costs from a cost library. CorrectVLA: an action bias on a frozen policy. DoReMi, Code-as-Monitor, ReKep (memory) |
| P5 | Published for the memory of language agents. Not found for a robot planner | BetaMem, arXiv 2610.26554 (full text, pages 10 to 12): one rule is promoted only if it beats a set gain on its failure class on held-out cases, other errors do not rise, and a canary test passes; rollback and versions. ExpeL, ACE (counters). arXiv 2610.17544 (abstract): a certificate of utility for each memory |
| P6 | Published in parts | FAR, arXiv 2607.01111 (full text in part): a retry keeps the scene, and successful retries feed continual training; restart from a fixed start pose. Fail2Progress, arXiv 2509.01746; F4R, arXiv 2609.35575. For language agents: ELPO, arXiv 2602.09598 (abstract): rollouts find the first step with no recovery, and the updates focus there |
| P7 | Not found with a correction | AHA and FailSafe generalize a failure model across arms. SnowBall, arXiv 2612.05284 (abstract): an experience library of one arm reused on two others. Failure taxonomies across bodies exist with no correction loop |
| P8 | No support and no refutation found | DemoStart, arXiv 2409.06613 and OmniReset, arXiv 2603.15789 (large part of the text): restarts with no label lift the plateau of plain training from 0. "No Regrets", arXiv 2408.15099 (excerpt): a focus on failed levels does not beat random levels. Backplay and CAP report speed only |

Not found after the three searches:

- The join: a fixed list, the first fault, and a probability, read from a scene camera, that switch a
  penalty written by a person in a planner over the robot's own learned model.
- A rule that is retired because a later training made it unnecessary. The nearest work removes a
  safety shield slowly after training (Carr and others, arXiv 2204.00755, excerpt).
- One failure list of a task that serves several robot bodies, with a correction.
- Escalation after a count of retries, with practice that restarts just before the first fault, and a
  comparison against plain training at equal compute.

What a reviewer will say.

1. "The loop of diagnose, correct, and learn exists: ViFailback, RoboFAC, FAR, with a cost library."
   The idea is a new join. No single part is new.
2. "Labels are not necessary. Restarts from generic states lift the plateau."
3. "Equal compute does not hold. Retries on one scene measure the best of several tries, and a search at
   test time trades against training."
4. "The rule file is BetaMem." Cite it and use its gate.

Baselines that the claim needs, from the third agent:

1. Plain training to its plateau at equal total compute: simulator steps, planner calls, and labeller
   calls in one budget.
2. The same number of retries with no label (new planner noise or a larger search).
3. A restart from a random earlier step of the failed attempt, and restarts from generic states.
4. A priority by learnability and a replay of failed scenes on the same scene pool.
5. The planner with no penalty (PILOT, arXiv 2610.14335, is this planner without the label loop).
6. A shuffled label.

One limit from the same report: a penalty acts on predicted object states, so it cannot fix a failure
that the learned model predicts wrongly.

## 8. Simulator, tasks, robots

Munish: "You need to research and decide the simulator and 5 tasks with 5 robots." Two agents collected
facts on 2026-12-12 against one requirement list (28 tool calls each). Claude made the decision of this
section. Munish can change it.

### 8.1 The facts

| Group | Candidates | What rules them out |
|---|---|---|
| 3D robot benchmarks | ManiSkill3, ManiSkill-HAB, Isaac Lab, RoboCasa, BEHAVIOR-1K, Habitat 3, LIBERO, CALVIN, mjlab, MuJoCo Playground, Genesis | None ships five different robots that can each do five long tasks. None has a published result of learning its long tasks from scratch. The nearest, ManiSkill-HAB, trains separate skills with a dense reward, a perfect task planner, and a teleport for navigation, and no task passes 20 percent. Several have one robot or imitation only |
| Suites with several bodies | Safety-Gymnasium (Point, Car, Racecar, Doggo, Ant on Goal, Button, Push, Circle) | The bodies fit a full grid, but none can hold an object, the tasks are short, the simulation runs on the CPU, and the documentation names no state restore |
| 2D physics with free bodies | Kinetix | No bodies and no chains ship: we would build both. One objective (one shape touches another). Learning from scratch failed one of its levels in 1 billion steps. JAX has no GPU support on native Windows, and the second machine runs Windows |
| Worlds for cooking or building | Craftax, Overcooked (JaxMARL), XLand-MiniGrid, MiniGrid, Mini-BEHAVIOR | One agent body. A body difference would be a change of the action set with no physics |

The 2D task of this repository does not fit as it is. The payload needs a force above 3.5 and one pusher
gives 1.0, so one robot cannot do the task alone, and decision 8 fails.

### 8.2 The decision

A new 2D world in the stack of this repository (PyTorch, many scenes in parallel on the GPU, a view from
above). Working name: the workshop world. Reasons:

1. Each public candidate breaks one decision of section 3 or more: five bodies that can each do every
   task (8, 13), long tasks (13), or learning with the robot's own model inside our compute (15).
2. The claim (decision 12) needs a plain training that reaches a real ceiling below 100 percent. With a
   plain training at zero, any restart method lifts it, and the labels show nothing (section 7).
3. The stack has what the loop needs: a learner with a learned model and a search (about 30 to 45
   minutes for one training), exact save and restore (the state is a set of tensors), scripted
   controllers for the check of decision 8, a renderer for a view from above (`perception/render.py`),
   and it runs on both machines.

   Corrections of 2026-12-12 after the build and a review. One training takes 16 to 25 minutes
   (`WORKSHOP.md` sections 11 and 13). The save and restore is exact for the state of the world; it
   does not hold the memory of a scripted controller, the history of the runner, or the random state
   of the search. `perception/render.py` draws the old team scene; the workshop world has no batched
   renderer yet.

The cost of this decision: the world is not a public benchmark. Three measures answer that. The task
designs follow public tasks (a cooking chain as in Overcooked, key and door routes as in BabyAI). The
world is released with the paper. One outside check on a public suite can follow later; the candidate
is Safety-Gymnasium, because its five bodies fit a full grid.

### 8.3 The five robots

One robot acts in a scene. Nothing in the world blocks a team later (the point is not decided). Each
body can move in the space and can handle an object. The bodies differ in how they move and how they
hold.

| Body | How it moves | How it handles an object | What goes wrong for it |
|---|---|---|---|
| Omni | In each direction | A grip at the front | The plain case |
| Diff | Two wheels: it turns on the spot and cannot move sideways | A grip at the front | It must face the object |
| Car | Steering with a turn radius; it can reverse | A hitch at the back: it tows | Wide turns, an object that swings out |
| Fork | Steering with a turn radius; it can reverse | A grip at the front | It cannot turn on the spot to line up, and a load at the front swings wide |
| Reach | Slow, in each direction | A grip at the end of an arm that turns | A slow base, an arm that hits a wall |

The body `fork` replaces the dozer since 2026-12-13 (decision 20, section 10.2). The dozer pushed with a
blade and had no grip; its results stay in `WORKSHOP.md` sections 11 and 13 as a record.

The table is the plan of the talk. The build differs for `reach` (`WORKSHOP.md` section 4 and 12.3):
its base has two wheels, its arm is fixed 1.2 m ahead, and the arm passes above a wall.

### 8.4 The five tasks

Each task is a chain of steps with the reward at the end. Each layout must have a solution for the
Car (tow only). The rule for the Dozer (push only) ended with decision 20. A scripted controller for each body shows that each scene
has a solution, and its episodes are the prior data of the learner.

| Task | Kind | Chain |
|---|---|---|
| Deliver | Moving things | Three crates, each to its own bay |
| Route | Navigating a space | Pad A opens door 1, pad B opens door 2, reach the exit; a door closes after a time; a mover crosses a corridor |
| Fetch | Navigation with moving things | Open a door, find the item in a room, bring it back through the door |
| Cook | Cooking | Ingredient A to the pot, then ingredient B, wait until it is done and not longer, bring the dish to the counter |
| Build | Building | Three parts into a frame in the order that keeps the next slot free |

### 8.5 The first run

Munish: "We can try a seed 0 for all 5 robots on on task." The task is Deliver. The run is a plain
training of each body, seed 0, with no labels and no loop. It answers three questions: does each body
learn the task, where is its ceiling, and how long does one training take. The world, the five bodies,
the task Deliver, its scripted controllers, and a form of the learner for one robot must exist first.

Result (2026-12-12, `WORKSHOP.md` section 11): four bodies learn Deliver in 12,000 steps (`omni` 1.000,
`diff` 1.000, `reach` 0.990, `car` 0.979 with the search, 2,048 scenes), and the dozer does not
(0.170, its training did not end). One training of one body takes 16 minutes. So Deliver in this form
leaves too few failures on four bodies for the claim of section 5. The next step is a decision of
Munish: a harder layout, the next task, or a longer training of the dozer first.

Munish on that result: "Let's make the tasks harder with walls and obstacles. Then try again. We can
wait on 2 and 3." Here 2 is the dozer question and 3 is the question of more seeds. The layout `door`
adds one wall with a door and two pillars (`WORKSHOP.md` section 12).

Result of the second run (2026-12-12, `WORKSHOP.md` section 13): with the search, `omni` 0.943, `diff`
0.933, `reach` 0.840, `car` 0.686, and the dozer 0.000 (2,048 scenes, seed 0, 12,000 steps). So four
bodies now fail 6 to 31 percent of the scenes. The limit: the learner ends below its scripted prior
data (0.95 to 0.99), and no longer training ran, so a part of the failures can come from a training
that did not end. The next step is a decision of Munish.

Munish on the second run (2026-12-12): "This feels like we're in a good position right now, though."
On a longer plain training of the car: "I don't see the point in that. I think if we find successes
in our method using the car, then we should train the car to find success on classic training with
that." So the longer plain training is the comparison that follows a success of the method. It does
not run before. On the next build (the camera, the labels, the loop): "wait for me on number 3. I
think that's probably the next probable step." Munish first wants to see the failed scenes and to do
some validations. The failed scenes of the car are a page in the repository:
`workshop/failures/door_car_s0/README.md` (`WORKSHOP.md` section 13.3). Most of these failures have
one form: the car tows a crate for the other room and ends at the wall, not through the door.

Munish after he saw the scenes (2026-12-12): "Honestly from what I can tell with these car scenes,
more training would solve it. It's not because of a form factor or anything. It looks like it's just
trying to drive through a wall." Then: "Run the car training now." This order replaces the order
above for the car. Result (`WORKSHOP.md` section 13.6): with 36,000 steps the car reaches 0.936 with
the search, against 0.686 with 12,000 steps. So the reading of Munish holds. The same section shows
that the way the robot picks its action moves the success of one checkpoint by up to 21 points.

## 9. Open questions before the build of the loop (review of 2026-12-12)

Munish asked for a review of the base before the build: "I don't want any logical or coding errors. I
want something to go wrong, being more so, hey, our hypothesis doesn't hold up". Five agents reviewed
the world, the learner pipeline, the tests, the run scripts, and the readiness for the build
(`WORKSHOP.md` section 13.4 holds the findings and the fixes). This section holds what the review
found open for the build of sections 5 and 6. Each item is a question for Munish. None is decided.

In the order in which the build needs them:

1. The bodies. Is the dozer out of the next build? Decisions 8 and 13 name five bodies, and the dozer
   script solves 0.15 of the scenes of the layout `door`. Munish on 2026-12-12: "Why would it be
   out?" Decided on 2026-12-13: decision 20.
2. The label list of the task Deliver and the penalty of each label. Who writes them? Decision 1 says
   that a person writes the list. `WORKSHOP.md` section 13.3 holds a reading of the car failures by
   Claude; it is not a label list. Munish on 2026-12-12: "I don't know yet. What's the most
   academically appropriate way to do make the labels?" Decided on 2026-12-13: decision 21. The list
   itself does not exist yet.
3. A failure that fits no label (open since the talk).
4. The camera: the resolution, one frame or a clip, the part of the episode that the model sees, and
   the frame rate. Decision 14 says only "Fixed camera on scene".
5. The labelling model: which model, trained or not, and what gives the true label for its check.
6. "fails 3 times still": three retries after the first failure, or three failures in all?
7. "Off after retry": after each retry, or after the three? Is the scene labelled again before each
   retry?
8. The retry: from the start of the scene, or from a point before the fault? With the same random
   draws or with new ones? The outcome of a scene changes with the action rule and its noise alone
   (`WORKSHOP.md` sections 13.3 and 13.5), so a retry with new draws can succeed by chance.
9. "it becomes training data": the failed episodes, or new practice in that scene? How many episodes,
   from which point, and into which data set of the learner?
10. The scenes: on which scenes does the loop practise, and which scenes stay apart for the report?
11. The action rule of the robot in a test: the mean action, a sampled action, or the search. These
    give different success for one checkpoint (`WORKSHOP.md` section 13.5). The penalty of a label
    acts through the search. Decision 18 sets the rule of the plain baseline. The rule of the robot
    inside the loop stays open.
12. The comparison: the baselines, the unit of the budget (simulator steps, updates), the number of
    training seeds, the stop rule, and the statistic. Section 5 and section 7 hold proposals of
    Claude for it, and no decision.
13. The final success: with the standing rules on, or off?
14. The probability below which the person chooses the label (decision 9).
15. A scene that ends by the time limit: the learner now continues the value estimate through that
    end (it bootstraps), and the observation holds the time. Is that the wanted form for a task with
    a fixed end? (Found by the review; its effect is not measured.)

What the code does not have yet for these. Each is build work that follows a decision above.

Update of 2026-12-16: the list below is the state of 2026-12-12. Since then the camera draws many
scenes at once (`design/CAMERA.md`), the record holds the action, the planner has a place for a
penalty (`design/PLANNER_HOOK.md`), and the fast loop has its code (`design/RETRY_LOOP.md`:
`workshop/retry_loop.py` labels a failed scene, retries it with the penalties of its labels and
the same draws, and labels a failed retry again). Still missing: the penalty of each label, the
labelling model as the label source of the loop, the data path for practice, and a start of a
scene from a state inside it.

- A renderer of the workshop world for many scenes at once. `jev/workshop/failure_page.py` draws one
  scene at a time for a person. `perception/render.py` draws the old team scene.
- A trace of events. A broken tow link and a release both set the held crate to none, and the record
  of `jev/workshop/record_scenes.py` holds no action, so a program cannot tell them apart.
- A start of a scene from a given state inside the runner. `qwm/rollout.py` resets the world when it
  starts, and its history of the last steps is not in a snapshot of the world.
- A place for a penalty. The search (`qwm/search.py`) scores a candidate with the critic on a learned
  latent state, 2 steps (0.5 s) ahead. The latent state has no read-out of the walls or of each
  crate. So a penalty such as "do not drive at a wall" needs a new read-out (new training), or it
  acts on the true state of the simulator, which is not the robot's own model (decision 15). Munish
  on 2026-12-12: "Lets clarify this more." Decided on 2026-12-13: decision 19.
- A data path for practice. The update takes half of a batch from the prior data and half from the
  online data. No third source exists, and no rule says where a practice row goes.
- A count of simulator steps, planner calls, and labelling calls, for a comparison at equal cost.

## 10. The decisions of 2026-12-13 and what follows from them

### 10.1 What the penalty reads (decision 19)

A penalty of the task card is a sentence in task terms, for example "the robot holds a crate for the
other room and moves to the wall and not to the door". The planner must test each action that it
considers against that sentence. The learned model gives a state with no named values, and its
decoder gives six values of one crate only (`WORKSHOP.md` section 6). Claude put three options to
Munish on 2026-12-12:

| Option | The penalty reads | Cost | Problem |
|---|---|---|---|
| A | What the robot senses now, and a motion rule that a person writes for each body | No training | Five motion rules by hand are a small copy of the simulator (decision 15) |
| B | The prediction of the robot's own model, through a small trained read-out | A short training for each body on its stored data, and a check of the error | An error of the prediction makes the penalty noisy |
| C | The true state of the simulator | None | Against decision 15 |

Munish: "Let's do B with C." B is the method. C is a control: it shows the most that a penalty can
do, and it is not a method of the paper.

Proposals of Claude for the build (not decided):

- The read-out trains on the stored data of a robot with the learned model frozen, so the robot does
  not train again.
- The first measurement is the error of the read-out 1 step and 2 steps (0.5 s) ahead, before a
  penalty exists.
- A penalty can pull and not only push. "Do not drive at the wall" does not say where to go. A cost
  such as the distance to the door does.
- With decision 18 a body can act with no value search. For that body the penalty alone ranks the
  candidates.

### 10.2 The fifth body (decision 20)

Munish: "Swap the dozer for something else." Section 8 gives the choice of the bodies to Claude, and
Munish can change it. The choice is `fork`, a forklift: the drive of the car (steering with a turn
radius, it can reverse) and a grip at the front, as `diff` has it.

Reasons:

1. With it, the bodies fill a plain grid of how a body moves and how it holds: `omni` (each
   direction, grip), `diff` (turn on the spot, grip), `reach` (turn on the spot, grip at a long
   arm), `car` (steering, tow), `fork` (steering, grip). `car` and `fork` differ in the handle only,
   and `diff` and `fork` in the drive only.
2. It can do each task physically (decision 8): it grips, carries, and releases, and it reverses out
   of a corner. The dozer could not pull a crate away from a wall.
3. It is one new row of the body table. The world needs no new physics, so the other four bodies do
   not change.

`WORKSHOP.md` section 4 holds the row and section 7 its scripted controller.

### 10.3 How the label list is made (decision 21)

Munish asked for the most academically appropriate way and accepted this one. A reviewer attacks a
label list on three points: it fits the results, it is subjective, or it is not complete. Each step
answers one of them.

1. Failures come from development scenes only, from each body, with the baseline of decision 18. No
   report scene is used.
2. Two persons (Munish and Logan) watch the same sample of clips. Each writes free notes on what
   went wrong and when. Neither sees the notes of the other.
3. The notes are merged into a short list. Each label gets a definition, one example clip, and one
   clip that is not an example. The list ends with "none of these".
4. Each label gets a written test on the state of the simulator. The test gives the true label of a
   scene with no person, and it scores the labelling model later.
5. A check on a fresh sample: both persons label by the definitions. The record holds the agreement
   between the two persons and between each person and the written test (Cohen's kappa), and the
   share of "none of these".
6. The list is frozen with a date in this repository before a report scene is used.

The part of Claude: the pages with the clips, as for the car (`jev/workshop/failures/`), and a
first draft of the written tests after the list exists. The persons write the list (decision 1).

The nearest works use fixed lists of 4 to 7 failure types (section 7: RoboFAC, AHA, CorrectVLA).
They were read in excerpts only. How each made its list is not checked.

### 10.4 The scenes and the stop rule (proposals of Claude for decisions 18 and 21, not decided)

One set of scenes has one use, so that no choice is made on a scene of the report.

| Set | Seeds | Scenes | Use |
|---|---|---|---|
| Training | 0 | the scenes of the learner | The plain training |
| Checkpoint selection | 2000, 2001 | 256 | The best checkpoint, and the stop rule |
| Rule selection | 3000 to 3007 | 2,048 | The action rule of each body (decision 18) |
| Development | 4000 to 4007 | 2,048 | The failures for the notes of step 2 |
| Agreement | 5000 to 5007 | 2,048 | The fresh sample of step 5 |
| Read-out training | 6000 | 256 scenes for 600 steps | The training of the read-outs of section 10.1 |
| Read-out test | 7000 | 256 scenes for 600 steps | The error of the read-outs |
| Report | 1000 to 1007 | 2,048 | The comparison only |

The stop rule of "long enough to flatten" (decision 18). The training evaluates a sampled action on
the checkpoint selection scenes at each 500 steps. It stops when the mean of these values over the
last 12,000 steps is less than 0.01 above the mean over the 12,000 steps before. It stops at 144,000
steps in each case, and the record then says that the curve was not flat. Why these numbers: the
curve of the car still rose by 0.05 between its last two windows at 36,000 steps (the log of the
run of `WORKSHOP.md` section 13.6), and one window is the length of the first training.

Correction of 2026-12-13, 01:00. The first start of the baseline evaluated the mean action during
the training. For `fork` that value was 0.35 at step 9,500, and 0.91 of its training episodes, which
use sampled actions, were solved. The mean action also is the worst rule of three bodies in
`WORKSHOP.md` section 13.6. A stop rule and a checkpoint choice on the mean action can so end a
training early and keep a wrong checkpoint. Claude stopped that run after 21 minutes and started it
again with a sampled action in this evaluation (`EVAL_POLICY=sample`). The draws of an evaluation
are the same each time, because each evaluation sets its own seed.

Decision 22 (2026-12-13). A reviewer found that a body whose evaluation stays at 0 for 24,000 steps
stops as flat. Munish: "We do need a success before training can stop." The stop rule now does not
end a training while the mean of the last window is `STOP_MIN` or less. The reading of Claude for
the number: `STOP_MIN` is 0, so a training needs some success in its last window. A higher value is
a decision of Munish. The baseline run of `WORKSHOP.md` section 15.1 started before this decision,
with the code of commit `224ed82`. Claude checks the final file of each body: a body that stopped
as flat with no success trains again with the new rule.

Known limits. The sampled action selects the checkpoint, and the rule of a body can be a search.
With a stop window the longest training must be a multiple of the 500 steps between two
evaluations, and `train.py` refuses another value.

The scripts hold the table of the scene sets in one place (`jev/workshop/first_run_summary.py`).
`action_rules.py` selects a rule only on the scenes of the rule selection. `rule_scenes.py` takes
the name of a set, development or agreement, and no seed. `notes_page.py` refuses a record that does
not hold development scenes.

### 10.5 State after the baseline run (2026-12-13)

The baseline of decision 18 is done for the five bodies on the task Deliver with the layout `door`
(one training seed). `WORKSHOP.md` sections 15.5 to 15.8 hold the numbers.

| Body | Selected rule | Success, rule selection scenes | Failed development scenes (of 2,048) |
|---|---|---|---|
| `omni` | search, random scorer | 0.992 | 25 |
| `diff` | sampled action | 0.988 | 25 |
| `car` | search, random scorer | 0.987 | 46 |
| `reach` | search, random scorer | 0.952 | 88 |
| `fork` | sampled action | 0.973 | 66 |

Where the label method of section 10.3 stands:

- Step 1 is done: the failures come from the development scenes of this baseline.
- Step 2 is with Munish and Logan: the page `workshop/notes/deliver_door_s0/` holds 12 failed
  scenes and one solved scene for each body. Each person writes notes alone.
- Steps 3 to 6 follow the notes.
- 2026-12-14: the notes of Logan are in the repository, and the notes of Munish are not. Section
  11 holds a draft of steps 3 and 4 from the one set of notes. Steps 5 and 6 are open.

Point 1 is answered by decision 24 (2026-12-13): the task stays as it is. The count of report
scenes and the form of the claim (a gain in success, or the share of the failures that the labels
remove) are not decided. Point 2 is answered by decision 25 (2026-12-13): the small motion model.

The two points as Claude wrote them on 2026-12-13:

1. The room for the claim. The plain training leaves 1 to 5 failed scenes in 100 on this task. A
   gain from labels is small in absolute value here, and a gain of 0.01 is at the limit of what the
   eight report batches can show. The ways out are a harder task, more report scenes, or a claim
   on the share of the failures that the labels remove.
2. The read-out of decision 19. The belief does not hold the place of the robot (0.47 to 0.84 m
   error), so the read-out takes the present pose from a sensor and predicts the move. The world
   model of the planner predicts the move with 0.06 to 0.11 m error after 1 step. A small motion
   model on the same data has 0.02 to 0.03 m. The question is which of the two the penalty reads.

### 10.6 Runs on two machines (decision 27)

Logan has a second machine with an RTX 5090. The first machine is the machine of Munish, which has
the same GPU. This rule says how the runs are split between the two.

The rule:

1. A machine gets whole tasks, and the tasks are split evenly between the two machines (decision
   28). A training does not move from one machine to the other.
2. All runs of one cell stay on one machine. A cell is one body of one task with one training seed.
   The runs of a cell are the baseline training, the run with the labels, each ablation run, and
   each evaluation, scene record, and read-out that enters a comparison of that cell.
3. Both machines use the same commit and the same settings for the cells of one task.
4. The documents say which machine runs which task. One line for each task is enough.

The reason. Two machines do not give the same result bit for bit as a guarantee: the driver, the
libraries, and the hardware can change a rounding, and a rounding can change the outcome of a
scene. The size of this effect is not measured for these two machines. A comparison between the
baseline and the labels across two machines would mix this difference with the effect of the
method. With the rule, each comparison is inside one machine, and a difference between the
machines acts only as one more source of variation between cells.

How to apply the rule:

- Claude gives Munish a message for Logan for each job: the commit, the command with its settings,
  the expected time, and the result files to send back. Claude has no access to the second machine.
- The second machine pushes its result files to the branch `jev-logan` (`jev/README.md`, Rules).
  Checkpoints and data files stay on the machine and do not go into git.
- A later step of a cell runs on the machine that holds its checkpoint. If that machine is not
  free, the step waits, or the whole cell is trained again on the other machine.
- Before two sets of results go into one table, a person or Claude compares the commit and the
  settings line of the `run.env` files of the two machines.

The state on 2026-12-13:

- The baseline of the task Deliver (section 10.5) ran on the first machine for the five bodies. The
  run with the labels and the ablation of decision 26 for Deliver thus run on the first machine.
- The software of the first machine at that run: python 3.13.13, torch 2.9.0+cu128, the driver
  620.73.04, one RTX 5090. The `run.env` files of that run do not hold this line, because the run
  used a commit from before the line was added.
- `run.env` names the device and not the machine, and both machines have the same device. Munish
  decided that the script needs no machine name (decision 28). The line for each task in the
  documents is the record.
- The second machine has the Fetch run and then the Build run (decisions 31 and 37). No result of it is on `jev-logan` on 2026-12-13 at 16:05.

The state on 2026-12-13, afternoon. The four other tasks are built (`jev/design/`, `WORKSHOP.md`
section 16). One line for each task, as the rule asks:

| Task | Machine | State |
|---|---|---|
| Deliver | first | The baseline is done (section 10.5) |
| Route | first | The baseline started on 2026-12-13 at 13:56, commit f46c7cb, `runs/workshop_plain_route` |
| Cook | first | The baseline follows Route in the same start, commit f46c7cb, `runs/workshop_plain_cook` |
| Fetch | second (decision 31) | Built, reviewed, and fixed. Munish sent the run message to Logan on 2026-12-13: commit cb8ba6a, the settings of the Deliver baseline, results to `jev-logan` under `jev/workshop/results/fetch_plain_s0/` |
| Build | second (decision 37) | Built, reviewed two times, and fixed (the strict contact rule, `jev/design/BUILD.md` sections 15.4 and 15.5). Munish sent the run message to Logan on 2026-12-13: commit 6541582, the settings of the Deliver baseline, results to `jev-logan` under `jev/workshop/results/build_plain_s0/`. It starts after the Fetch run |

The state on 2026-12-14. `WORKSHOP.md` section 17 holds the numbers.

| Task | Machine | State |
|---|---|---|
| Deliver | first | The baseline is done. The notes of Logan are in, and section 11 holds a draft of the label list |
| Route | first | The baseline is done (commit `f46c7cb`): 0.984 to 1.000 with the selected rule. `omni` and `diff` have no failed development scene |
| Cook | first | The baseline is done (commit `f46c7cb`): 0.961 to 0.996 with the selected rule |
| Fetch | second | The baseline training is done (commit `cb8ba6a`, results merged from `jev-logan`): 0.972 to 0.998 with the better of the two measured rules. The action rules and the development scenes are not run; they run on the second machine |
| Build | second | It follows Fetch on the second machine. No result of it is in the repository |

The 15 hashes of the golden script on the GPU are equal on the two machines.

The state on 2026-12-15. Only the rows that changed. `WORKSHOP.md` section 17.6 holds the numbers.

| Task | Machine | State |
|---|---|---|
| Deliver | first | Both sets of notes are in (section 12). The draft list has three open questions (section 12.4) |
| Build | second | The baseline training is done (commit `6541582`, results merged from `jev-logan` on 2026-12-15): 0.986 to 1.000 with the better of the two measured rules. The 15 hashes of its checkout are equal to those of the first machine. The action rules and the development scenes are not run; they run on the second machine, as for Fetch |

The state on 2026-12-16. The action rules and the development scenes of Fetch and Build are done on the second
machine and merged from `jev-logan`. Fetch fails 80 of 10,240 development scenes and Build fails 42
(`WORKSHOP.md` section 17.7). The plain second tries of the two tasks are on hold (decision 44).

The settings of the two new baselines are those of the Deliver baseline: seed 0, at most 144,000
steps, the stop rule with a window of 12,000 steps and a gain of 0.01, a sampled action in the
evaluation during the training, the checkpoint selection scenes 2000 and the rule selection scenes
3000. The option lines of the tasks are in `jev/design/ROUTE.md` and `jev/design/COOK.md`.

### 10.7 The labelling model: options (search of 2026-12-13, question 5 of section 9)

Munish accepts a paid service for the labeller (decision 34) and asked for options. Three agents
searched, each from primary sources: the hosted Jev API of its maker, the open models of the class
that run on one RTX 5090, and general vision models. Read marks: FT a page read in full, EX an
excerpt or a page read through a summary, SN a search snippet, MEM the memory of an agent. Check
each source before a citation. Decision 35 of the same day takes options C and D out: the labeller
is a model of the Jev class. Decision 36 takes option A, the hosted Jev model. Option B is not
ordered.

The job: 1 to 8 frames of a clip from the camera, a list of 4 to 8 labels for the task, one choice
with a probability, and if possible the time of the first fault as a second question.

| Option | Model | Cost | What fits | What does not fit or is not known |
|---|---|---|---|---|
| A. The hosted Jev model, as it comes | `jev-1.14.0` of TypeSafe (FT) | $0.042 for a million input tokens, output free; the tokens of an image are not stated, so 10,000 calls with 8 frames are $0.5 to $5 (an estimate) | A list of frames with `seconds_ago` is the maker's own pattern "What changed". A Choice has up to 255 options and returns a probability for each. A second question in the same call costs almost nothing | Each image side must be 280 to 1568 px, so the camera must draw at 280 px or more. Image input is a preview that "can change between releases". The maker warns that "none of the above" "may not work well", that the order of the options pulls the answer to the first, and that the model is weak with numbers. No calibration on pictures is published. The terms forbid training a model that imitates the output. Retirement of a version is not stated |
| B. An open model of the class, trained on our clips | OneJev-0.8B with the PlayJev recipe (Apache-2.0, public training code, held-out calibration error about 0.02, EX and file reads); or OmniJev 0.8B or 4B through a public trainer with LoRA at about 14 GiB (EX) | GPU hours on one 5090; an agent estimates 3 to 5 hours for 100,000 clips (MEM, not measured) | The exact labels of the written tests are free training data. The weights stay ours, so a result can be repeated. The probability comes from the model itself. Train on four bodies and test on the fifth | Training work. Whether the calibration holds on a body or a task that the model did not see is not known. The frame limit of OneJev is not stated |
| C. A general hosted vision model, as it comes | Claude Haiku 5.5, `gpt-6-luna`, or `gemini-3.5-flash-lite` for volume; Claude Sonnet 5.5 or Opus 5.5 as a strong reference (FT and EX) | 10,000 calls with 8 frames of 224 px: about $1.3 for Haiku 5.5 or `gpt-6-luna`, $4 to $9 for the Gemini model, $25 for Sonnet 5.5, $50 for Opus 5.5; a batch is half price | No training. It reads any list. An answer from a fixed list is guaranteed by the service | No probability of the answer is documented for the Claude and OpenAI models, so a confidence needs 5 to 10 calls for each clip and is coarse. Published results: general models as they come are weak at the choice of a failure type (below) |
| D. An open general vision model, trained on our clips | Qwen3-VL-8B or a Gemma 4 model with LoRA (EX, SN) | GPU hours | This is what the failure labelling papers did. The probability comes from the model | Not a model of the Jev class. A LoRA recipe on 32 GB is not documented for the newest models |

What the published works on failure labelling show (EX; the column mapping of one table was
inferred by the reader):

- RoboFAC (arXiv 2505.12224): a model trained on the task reaches 63.8 percent on a choice among
  six failure types in simulation. GPT-4o reaches 21.1 and Gemini-2.0 reaches 27.1 as they come.
- FailBench (arXiv 2609.03611): of 13 detectors of success or failure, the best has a balanced
  accuracy of 0.77, and "Models fine-tuned for failure detection consistently underperform
  general-purpose VLMs" outside their own data.
- A benchmark of the class with robot failure data gives the 27B models of the class 60 to 64
  percent as they come (file reads of 2026-12-10).

So a model trained on its own kind of data wins there by a wide margin, and it can lose on other
data. Our test of a fifth body measures exactly that.

The lean of Claude, not a decision: use A and B together, and keep the exact labels of the written
tests as the upper bound. A general model (C) is at most a comparison that a reviewer asks for. A is "a Jev
model labels failures" with no training and can start at once. B is the open form that another
group can repeat. A first test needs no label list: questions whose answer the simulator knows
(does the robot hold a crate, in which room is it), at 280 px, with 1, 4, and 8 frames.

## 11. The notes of Logan and a draft of the label list for Deliver (2026-12-14)

Status: a draft of Claude from one set of notes. It is not the list of decision 1: a person
writes the list. Nothing here is frozen, and no report scene was used.

Update of 2026-12-15: both sets of notes are in. Section 12 holds the second set and the two sets
together. On 2026-12-14 this section held a warning that a person who still writes notes must not
read sections 11.2 to 11.6 first; section 12.1 says how far that held.

### 11.1 What arrived

- The notes of Logan: 60 rows, one for each clip of the page, in
  `workshop/notes/deliver_door_s0/notes_logan.md` (commit `4105dd4` of the branch `jev-logan`, merged
  on 2026-12-14). The words are his. His Claude filled the column "From step" afterwards, only from
  the words of each note; 39 rows give no step.
- The notes of Munish: no file is in the repository on 2026-12-14, and none is on the first
  machine. Munish wrote on 2026-12-14: "Labels are in there." Claude read this as "the notes are in
  the repository" and went on with the one set that is there. If the notes of Munish exist, they
  go into the same folder as `notes_munish.md`, and this section is made again with both sets.
  Update of 2026-12-15: the notes arrived on that day (section 12).

### 11.2 What the notes say (a reading of Claude)

Claude read each note for four themes, from the words of the note only. The rule is at the top of
`workshop/deliver_notes_check.py`, and `workshop/notes/deliver_door_s0/coded_notes.md` holds the
reading of each clip. A note can hold more than one theme.

| Theme | Words of Logan that count | Clips of 60 |
|---|---|---|
| Stuck at an obstacle | "Gets stuck on wall", "Gets 3 stuck between 2 obstacles", "can't move around obstacle", "Takes a long time to get 1 past an obstacle" | 32 |
| Confused near the crates and the goals | "gets confused between goals 1 and 2, keeps nudging each other, can't decide", "erratically circling the 3 goal with the crate but cant figure out how to get it in", "Lost track of where to go with 3" | 29 |
| A crate leaves its goal again | "Uses 1 to nudge 3 out of goal", "takes 2 out of goal at step 290", "removes 1 from goal" | 7 |
| The time only | "runs out of steps for 3", "needed a few more steps" | 3 |

Two facts of the simulator that the notes do not name:

- In 4 clips the note says that each crate reaches its goal, and it names no later loss
  (`omni-01`, `diff-08`, `car-01`, `fork-09`). Each of these scenes failed. In `diff-08` each crate
  is in its bay at the end and the robot still holds one. In `omni-01` the robot never takes crate
  2. In `car-01` and `fork-09` crate 2 ends 0.46 m and 0.45 m from its bay, and the limit is 0.35 m.
- A crate that lies in its bay leaves it for 10 steps or more in 29 of the 60 clips. The notes name
  it in 7. A push of a few centimetres across the limit of 0.35 m is hard to see in a clip.

### 11.3 The draft list

The names are working names. The definition is for a person and for the labelling model. The
written test is `workshop/deliver_labels.py`; it gives the step of the first fault.

| Label | Definition | Written test (draft) | Example clip | Not an example |
|---|---|---|---|---|
| `stuck` | The robot, or the crate that it holds, stays against a wall, a pillar, or the edge of the floor for a long time | In a span of 60 steps (15 s), the robot or its held crate is nearer than 0.05 m to an obstacle in 48 steps or more | `omni-02`: "Gets stuck at 130, does not make it to end" (test: from step 108) | `fork-02`: the robot carries crate 1 for 219 steps, and no span has enough contact |
| `knocks_out` | A crate that lay in its bay is outside its bay at the end: the robot pushed it out or took it out | A crate was in its bay with no grip, and it is outside its bay at the last step. The fault is its last exit | `reach-10`: "Uses 1 to nudge 3 out of goal" (test: from step 131) | `omni-12`: crate 1 leaves its bay at step 39 and is in its bay again at the end |
| `fumbles` | The robot takes the same crate again and again and does not bring it into its bay | 5 grips or more of one crate end with that crate outside its bay. The fault is the end of the first of them | `omni-09`: "keeps erratically circling the 3 goal with the crate but cant figure out how to get it in" (test: from step 113) | `car-08`: one grip of crate 1 from step 115 to the end |
| none of these | No label above holds | No test above holds | `fork-07`: "almost perfectly puts 2 in goal but needed a few more steps" | |

Why `knocks_out` asks for the end of the scene. A first form of the test counted each exit of
10 steps or more. That form holds in 0.24 of the solved scenes (400 solved development scenes of
each body) and in 0.42 of the failed scenes; for `omni` and `reach` it holds as often in a solved
scene as in a failed one. So an exit that the robot repairs is a habit and not a failure. The form
of the table cannot hold in a solved scene. It also agrees better with the notes (below).

The theme "confused" has no test of its own. In the state of the simulator, a clip with that
theme shows one of two things: the robot takes one crate many times (`fumbles`), or a delivered
crate ends outside its bay (`knocks_out`).

### 11.4 The draft tests against the notes, and on each failed development scene

The 60 clips of the page. The first column is the reading of the notes (section 11.2).

| Compared | Notes say yes | Tests say yes | Both | Equal answers | Cohen's kappa |
|---|---|---|---|---|---|
| Stuck against `stuck` | 32 | 30 | 29 | 0.933 | 0.87 |
| A crate leaves its goal against `knocks_out` | 7 | 17 | 7 | 0.833 | 0.50 |
| The same against the first form of `knocks_out` | 7 | 29 | 7 | 0.633 | 0.25 |
| Confused against `fumbles` | 29 | 21 | 15 | 0.667 | 0.33 |
| Confused or a crate leaves its goal, against `fumbles` or `knocks_out` | 31 | 31 | 26 | 0.833 | 0.67 |

The 250 failed development scenes of the five bodies (seeds 4000 to 4007, the baseline of section
10.5). "In" counts each label of a scene; "first" counts the label with the earliest fault.

| Body | Failed | `stuck` in / first | `knocks_out` in / first | `fumbles` in / first | none |
|---|---|---|---|---|---|
| `omni` | 25 | 22 / 22 | 1 / 0 | 7 / 2 | 1 |
| `diff` | 25 | 12 / 12 | 7 / 4 | 13 / 9 | 0 |
| `car` | 46 | 22 / 19 | 25 / 20 | 6 / 3 | 4 |
| `reach` | 88 | 57 / 56 | 11 / 4 | 32 / 16 | 12 |
| `fork` | 66 | 29 / 28 | 13 / 12 | 1 / 1 | 25 |
| All | 250 | 142 / 137 | 57 / 40 | 59 / 31 | 42 |

49 of the 250 scenes have more than one label. In the solved scenes, `stuck` holds in 0.015 and
`fumbles` in 0.007 (400 solved development scenes of each body).

What this shows, and its limits:

- `stuck` is the clear label: the notes and the test agree (kappa 0.87), it holds in 0.57 of the
  failed scenes and in 0.015 of the solved scenes, and its median first step is 52 of 300.
- The second theme of the notes ("confused") and the two other tests agree only as a pair (kappa
  0.67), and not one by one. The check of step 5, with the definitions in front of both persons,
  says if a person can keep `knocks_out` and `fumbles` apart.
- 42 of the 250 failed scenes (0.17) get no label, and 25 of them are of `fork` (0.38 of its failed
  scenes). In 29 of the 42 the robot holds a crate when the time ends. With the proposal of section
  4, these scenes fall back to plain training.
- The limits. One person wrote the notes. Claude read the notes for the themes, and a second
  reader can read a note differently. The numbers of the tests (60 steps, 48 steps, 0.05 m, 5
  grips) were set on the same 60 clips, so the agreement above is too high as an estimate. The
  agreement sample of step 5 (seeds 5000 to 5007) is the test of that.

### 11.5 The labelling model on the draft list (the one round of decision 38)

`jev/design/JEV_PROBE.md`, section "The label round", holds the method and each table. The clips are
the 250 failed development scenes of the five bodies; the model is `jev-1.14.0` as it comes; the
true answers are the draft tests of section 11.3.

- The label as a Choice over the four entries, with 8 frames spread over the attempt: right in
  0.484 of the clips (balanced accuracy 0.443; a constant guess gives 0.25). A guess of `stuck` for
  each clip is right in 0.548. The model picks "none of these" in 1 clip of 250, when 42 have no
  label.
- One yes or no question for each label, with 8 frames: AUC 0.87 for `stuck`, 0.76 for
  `knocks_out`, 0.68 for `fumbles`.
- The trail picture is the worst view for `stuck` (AUC 0.63), and it does not beat 4 frames on the
  path questions at the cut 0.5.

So the hosted model as it comes is not yet the labeller of the loop: it sees `stuck`, and it does
not tell the other entries apart. The written tests give the exact label of each scene in the
simulator, so the loop can be built and measured with exact labels first (section 4, proposals),
and the labeller is then compared with them. Which way the labeller takes is a decision of Munish
and Logan; section 10.7 holds the options, and none is ordered.

### 11.6 Open, for Munish and Logan

1. The list is theirs to write (decision 1). The table of section 11.3 is a draft to accept, to
   change, or to replace. The names are free.
2. The notes of Munish (section 11.1). Done on 2026-12-15: section 12.
3. A fourth label for the scenes with no label. One candidate, not tested against a note: "the
   robot carries one crate for a long time and touches no obstacle". One grip of 100 steps or more
   occurs in 0.004 of the solved scenes and in 8 of the 25 scenes of `fork` with no label.
4. Step 5 needs a page of clips of the agreement scenes (seeds 5000 to 5007) with the definitions
   and a form with the labels. It is not made yet.
   Update of 2026-12-16: the scenes are recorded with the pinned code of Deliver (commit `224ed82`)
   and the selected rule of each body. The files are `eval_agreement.json` and
   `scenes_agreement.npz` in the result folder of each body. The share of solved scenes is 0.9878
   (`omni`), 0.9844 (`diff`), 0.9844 (`car`), 0.9619 (`reach`), and 0.9648 (`fork`). This gives 25,
   32, 32, 78, and 72 failed scenes, 239 in total. The records stay closed until the list is
   accepted: no clip is drawn, no test runs on them, and no model gets them.
5. The penalty of each label (decision 10) follows the list. None is written.
6. The way of the labelling model after the result of section 11.5: the hosted model with other
   views or questions, facts of single frames with a written rule, or a model of the class that is
   trained on the exact labels (option B of section 10.7). None is ordered.
   Update of 2026-12-16: the hosted model is `gemini-decision-2` (decision 41, section 13). How
   its answers become one label for a retry is not written yet.

## 12. The notes of Munish, and the two sets of notes together (2026-12-15)

Status: a reading of Claude of two sets of notes. It is not the list of decision 1: a person
writes the list. Nothing here is frozen, and no report scene was used. Section 11 stays as the
record of 2026-12-14; this section adds the second set.

### 12.1 What arrived

- The notes of Munish: 60 rows, one for each clip of the page, in
  `workshop/notes/deliver_door_s0/notes_munish.md`. Munish pasted them into the session on
  2026-12-15. The rows are unchanged; Claude filled in the name and the date. 58 rows give a step.
- A limit of the method. Step 2 of section 10.3 asks for two sets of notes that do not know each
  other. The notes of Munish do not know the notes of Logan. But the report of Claude of 2026-12-14
  showed the draft list of section 11.3, with the three names and their meanings, in the session
  before Munish wrote his notes. So his notes can know the words `stuck`, `knocks_out`, and
  `fumbles`. Section 12.3 checks his notes on a crate that leaves its goal against the simulator.

### 12.2 The two readings side by side

Claude read the notes of Munish with the rule of section 11.2. In his notes, "its position" and
"the zone" are read as the goal, "knocks a crate out of the way" is read as a crate that leaves its
goal, "loops" is read as circles, and "stuck" counts with no obstacle named. The reading of each
clip for both persons is in `workshop/notes/deliver_door_s0/coded_notes.md`, and
`workshop/deliver_notes_check.py` prints each number below.

| Theme | Words of Munish that count | Logan | Munish | Both | Equal answers | Cohen's kappa |
|---|---|---|---|---|---|---|
| Stuck at an obstacle | "Actor gets stuck on pillar near blue", "Car gets stuck trying to through a wall directly" | 32 | 33 | 28 | 0.850 | 0.70 |
| A crate leaves its goal again | "Used 3 to knock 1 and 2 out of their positions", "Gets 1 in, knocks it out with 2, never gets 1 back in" | 7 | 21 | 7 | 0.767 | 0.39 |
| Confused near the crates and the goals | "It seems to just get confused or lost", "It just drags and loops around" | 29 | 10 | 8 | 0.617 | 0.22 |
| The time only | "took too long to get 1 and 2 in. Ran out of steps" | 3 | 1 | 1 | 0.967 | 0.49 |
| Confused, or a crate leaves its goal | | 31 | 29 | 23 | 0.767 | 0.53 |

- The two persons agree on the theme "stuck". They do not share a second theme: "confused" is a
  word of Logan (29 clips against 10), and Munish names a crate that leaves its goal three times as
  often as Logan (21 clips against 7). Each of the 7 clips of Logan is among the 21 of Munish.
- Three notes of Munish hold no theme: `omni-09` ("3 basically made it, it just didn't leave it in
  the end correct positions"), `diff-07` ("struggles to get 3 to goal. 1 and 2 never make it."),
  and `diff-08` ("Actually makes it goal").
- A strict reading drops 6 readings of "stuck" and 6 readings of a crate that leaves its goal that
  need an inference (for example "1 knocks 3 out of the way"). The kappa of the two persons is then
  0.70 for "stuck" and 0.35 for a crate that leaves its goal. So the result does not hang on these
  readings. Munish is the author and can correct a reading.

### 12.3 The draft tests against each set of notes

The 60 clips of the page. Each cell gives the count of the notes, the count of the tests, the
count of both, and Cohen's kappa.

| Compared | Notes of Logan | Notes of Munish |
|---|---|---|
| Stuck against `stuck` | 32, 30, 29, kappa 0.87 | 33, 30, 26, kappa 0.63 |
| A crate leaves its goal against `knocks_out` | 7, 17, 7, kappa 0.50 | 21, 17, 13, kappa 0.54 |
| The same against the first form of `knocks_out` (each exit of 10 steps or more) | 7, 29, 7, kappa 0.25 | 21, 29, 21, kappa 0.73 |
| Confused against `fumbles` | 29, 21, 15, kappa 0.33 | 10, 21, 5, kappa 0.13 |
| Confused or a crate leaves its goal, against `fumbles` or `knocks_out` | 31, 31, 26, kappa 0.67 | 29, 31, 21, kappa 0.40 |

What this shows:

- `stuck`. The numbers of the test were set on the notes of Logan, so 0.87 is too high (section
  11.4). The notes of Munish did not set them, and they give 0.63 on the same clips (0.70 with the
  strict reading). In the 51 clips where the two persons give the same answer, the test gives that
  answer in 48: in 26 of 28 clips with "stuck" and in 22 of 23 clips without. In `reach-03` and
  `reach-06` both persons say "stuck" and the test says no. In `omni-08` the test says `stuck` and
  no person does.
- `knocks_out`. In each of the 21 clips where Munish names a crate that leaves its goal, the
  simulator shows a crate that lay in its bay and left it for 10 steps or more. So his notes name
  events that occur, and the words of the draft did not put them there. The two persons count
  different things. Logan names 7 clips, and in each the crate is outside its bay at the end.
  Munish also names an exit that the robot repairs (8 clips), for example `car-07`: "2 gets into
  the zone, 1 knocks it out. then moves back in." His notes agree with the first form of the test
  (kappa 0.73) more than with the form of section 11.3 (0.54). Section 11.3 dropped the first form
  because it holds in 0.24 of the solved scenes.
- "Confused" and `fumbles`. The test `fumbles` holds in 21 of the 60 clips. The notes of Logan
  have the theme "confused" in 15 of them. The notes of Munish have "confused" in 5, a crate that
  leaves its goal in 6, and "stuck" in 9. So the free notes give no shared name for what `fumbles`
  tests.
- The step. Munish gives a step in 58 rows. In the 51 clips with a step and a label of the tests,
  his step is later than the first fault of the tests in 0.82 of the clips. The median difference
  is 19 steps (about 5 s), and 0.69 of the clips are within 30 steps.
- A scene that looks solved. In `diff-08` and `fork-07` each crate is in its bay at the end, and
  the robot still holds crate 2, which enters its bay at the last step. Munish writes "Actually
  makes it goal" and "Did good just accidentoally moved 3"; Logan writes "Gets all three to goals"
  and "Makes it, almost perfectly puts 2 in goal but needed a few more steps". 6 of the 250 failed
  development scenes end in this way: the held crate enters its bay in the last 3 steps.
- The clips with no label of the tests: 7 of the 60, and 6 of them are of `fork`. Two of them have
  the same account from both persons. `fork-01`: "Seems to get lost trying to get to 1 after placing
  2 and 3." and "Takes too long to find 1 , doesnt make it in time". `fork-02`: "Loops around too
  long with 1." and "Takes too long to circle around the goal for 1". The second is the candidate
  of point 3 of section 11.6.

The limits are those of section 11.4, and one more: the two persons watched the same 60 clips, so
this is not a test on fresh clips. The agreement sample of step 5 is that test.

### 12.4 Open, for Munish and Logan

The list is theirs to write (decision 1). The two sets of notes leave three questions on the draft
of section 11.3:

1. `knocks_out`: does the label mean a delivered crate that is outside its bay at the end (the
   form of the draft, and what Logan names), or each time the robot moves a delivered crate out
   (what Munish names)? The first cannot occur in a solved scene. The second is easier to see in a
   clip, and it occurs in a quarter of the solved scenes.
2. `fumbles`: the two persons do not name it in the same clips. Keep it with its definition and
   let step 5 test it, give it another definition (Munish: "loops around"; Logan: "confused"), or
   drop it.
3. A fourth label (section 11.6, point 3), or no fourth label and the fall back to plain training.

After the answers: step 5 (both persons label fresh clips of the agreement scenes with the
definitions), step 6 (freeze), and then the penalty of each label.

For the audit of Logan (decision 42). The draft list with its definitions is the table of section
11.3. The clips are in `workshop/notes/deliver_door_s0/` ([the page](workshop/notes/deliver_door_s0/README.md)),
and the reading of each note of both persons is in
[`coded_notes.md`](workshop/notes/deliver_door_s0/coded_notes.md). Clips to watch for each question:

| Question | Clip | What it shows |
|---|---|---|
| 1 | [`reach-10`](workshop/notes/deliver_door_s0/reach_10.gif) | A crate is pushed out of its bay and is outside at the end: both forms of `knocks_out` hold |
| 1 | [`car-07`](workshop/notes/deliver_door_s0/car_07.gif) | A crate leaves its bay and the robot repairs it: only the form "each exit" holds |
| 1 | [`omni-12`](workshop/notes/deliver_door_s0/omni_12.gif) | Crate 1 leaves its bay at step 39 and is in its bay again at the end |
| 2 | [`omni-09`](workshop/notes/deliver_door_s0/omni_09.gif) | The test `fumbles` holds from step 113. The note of Logan has the theme "confused" in the reading of Claude; the note of Munish has no theme |
| 2 | [`car-08`](workshop/notes/deliver_door_s0/car_08.gif) | One long grip: the test `fumbles` does not hold |
| 3 | [`fork-01`](workshop/notes/deliver_door_s0/fork_01.gif), [`fork-02`](workshop/notes/deliver_door_s0/fork_02.gif) | No label of the draft holds, and both persons give the same account |

An answer can go below each question in this section, with the name and the date, or to Munish.
The label `stuck` is not in question: section 14 holds a pilot with it.

## 13. A second labelling model: `gemini-decision-2` (2026-12-16)

Decision 40. `jev/design/JEV_PROBE.md`, section "The label round with `gemini-decision-2`", holds
the method and each table. The clips, the questions, and the true answers are those of section
11.5: the 250 failed development scenes of the five bodies, and the draft tests of section 11.3.
The model is `gemini-decision-2` of Google as it comes, released on 2026-12-15.

- The label as a Choice, with 8 frames: right in 0.640 of the clips (the Jev model 0.484; a guess
  of `stuck` for each clip 0.548). On the same clips the difference to the Jev model is 0.156, with
  a 95 percent interval of 0.084 to 0.232. The balanced accuracy is 0.482.
- One yes or no question for each label, with 8 frames: AUC 0.93 for `stuck`, 0.86 for
  `knocks_out`, 0.71 for `fumbles` (the Jev model: 0.87, 0.76, 0.68). The gain is clear for `stuck`
  and `knocks_out`, and not for `fumbles`.
- The model picks "none of these" in 27 clips, and 14 of them have no label. The Jev model picked
  it in 1 clip.
- 16 frames give no clear gain over 8 frames. The trail picture is the worst view again.
- Cost: $0.90 for 1,000 requests at the price of the paid tier. A request takes about 1 s.

So `gemini-decision-2` is the better of the two hosted models on this round. As it comes it is
still not the labeller by a Choice: it is wrong in more than a third of the clips, and most errors
are in `knocks_out`, `fumbles`, and the clips with no label. The exact labels of the written tests
stay the upper bound.

Open, for Munish and Logan:

1. Which hosted model goes on as the labeller (decision 36 names the Jev model; decision 40 is a
   test). Decided on 2026-12-16: `gemini-decision-2` (decision 41).
2. The terms of the key. On the tier at no cost, the maker uses the inputs to improve its
   products. The requests hold pictures of the simulator and question text only.
3. The model takes video. A clip as video in place of frames is not tested.

## 14. The pilot of the loop with a draft penalty for `stuck` (2026-12-16)

`design/STUCK_PILOT.md` holds the design, each table, and the limits. This section is the short
record. Nothing here is a result of the paper: the scenes are development scenes, the penalty is
a draft of Claude, and the list is not frozen (decision 30).

- Where the robot is stuck. In 104 of the 142 failed development scenes with `stuck`, the robot
  is at the wall and its target is behind the wall. So the draft penalty has a pull to the door
  and a cost for a free gap below 0.2 m.
- The loop. One retry with the penalty, the motion model as source, and the exact labels of the
  written test fixes 115 of the 142 scenes: 18 of 22 (`omni`), 12 of 12 (`diff`), 21 of 22
  (`car`), 44 of 57 (`reach`), and 20 of 29 (`fork`). The checks of the loop pass on a retry with
  a real penalty.
- A plain second try. The same scenes with other random draws and no penalty: 107, 92, and 97
  of the 142 scenes are fixed. The penalty fixes 16 scenes more than the mean of these (p 0.003;
  against the three tries alone p 0.27, 0.0008, and 0.010). In the 108 failed scenes without
  `stuck`, the penalty fixes 84 and a plain try 88, 86, and 93. So the gain of the penalty is
  small beside the gain of a second try. The data agree with a gain that follows the label
  (p 0.004 for the difference), and they do not show it for each body: for `omni` and `car` the
  gain is about equal with and without the label.
- Why "the same draws" (decision 33) does not prevent this. The retry has the draws of the failed
  attempt. The first action that the penalty changes moves the robot, and from that step the same
  draws give other actions. The rest of the retry is a new try.
- The penalty in each scene breaks 154 of the 1,982 solved scenes of `fork`. A plain try breaks
  47 to 71 of them. For the four other bodies the penalty breaks 120 solved scenes and a plain try
  124 to 142. So the penalty is not a rule for each scene.

Open, for Munish and Logan (proposals of Claude, no decision):

1. A plain second try as the comparison of each number of the loop. Section 5 does not have it.
2. The room. The baseline of Deliver fails 250 of 10,240 development scenes, and 13 of the 250
   fail each of three plain tries. The gain of the penalty above a plain try is 16 scenes. The
   share of failures that stay failed on a second try was not measured for the other tasks.
   Decision 43 ordered it: `design/SECOND_TRY.md` has Route, Cook, and Deliver again. Fetch and
   Build are open.
3. The draft penalty: accept it, change it, or replace it (decision 10). It knows the wall map
   (question 8 of `design/PLANNER_HOOK.md` section 16 stays open).
