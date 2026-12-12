# Failure labels and a rule file: record of the talk of 2026-12-12

Status on 2026-12-12: this file records a talk between Munish and Claude. It holds decisions of Munish
in his own words, and proposals of Claude that are marked as proposals. No experiment has run. No code
exists. The view of Logan is not recorded. The checks of prior work and of the simulator are running;
sections 7 and 8 get their results.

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
| 3 | When a failure becomes training data | After three failed retries with the label. | "Let's say it gets labeled, then fails 3 times still. Then it becomes training data." |
| 4 | Where the correct action comes from | Practice in simulation. No person shows it. | "I'm leaning toward the simulation" |
| 5 | The form of a label | Several failures at one point, or a sequence of failures. | "3-4 labels could either name multiple failures at a single point or a signal to sequential failures." |
| 6 | The owner of a list | The task. Not the robot. | "I think a list per task. NOT a list per robot." |
| 7 | Whose failures a robot learns from | Its own, at first. Transfer between robots is a possible later experiment. | "Only from its own failures initially, that could be a later experiment but we'll see." |
| 8 | Robots and tasks | Each robot can physically do each task. | "ideally each robot should be able to physically complete the task. Nothing should hold it back." |
| 9 | A person in the loop | A person selects the label when the labeller is unsure, from the list only. | "Yes to that, but only from the label list." |
| 10 | The penalty of a label | Written once for the task, in terms of the task objects. | "Once for the task." |
| 11 | The life of a rule | Off after the retry. A rule file with evidence decides what stays. | "Off after retry"; "I like this rule file." |
| 12 | The claim | The robot ends at a higher success than training alone gives. | "3" (of three sentences that Claude offered) |
| 13 | The scope | A full grid of 5 long tasks and 5 robots. | "5 long horizon tasks with 5 different robots. Moving things, navigating spaces, cooking/building things?"; "full grid with five robots that can each do every task" |
| 14 | The camera of the labeller | Fixed, on the scene. | "Fixed camera on scene" |
| 15 | What the robot plans with | Its own learned model, not a copy of the simulator. | "So we should do the robot's owned learned guess answers then right?" |
| 16 | Physical robot | None. The work is in simulation. | "I have no physical robot to finally test on." |
| 17 | The first run | Seed 0, all 5 robots, one task. | "We can try a seed 0 for all 5 robots on on task." |

Not decided by Munish:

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

Not written yet. Three agents search on 2026-12-12, each told to refute: robot failure diagnosis and
correction; rule memories of language agents and the System One class; the training claim from the
side of reinforcement learning.

## 8. Simulator, tasks, robots

Not written yet. Munish: "You need to research and decide the simulator and 5 tasks with 5 robots."
Two agents collect facts on 2026-12-12 against one requirement list. Claude decides.

One fact is known. The 2D task of this repository does not fit as it is. Its task needs a team (the
force of several robots moves the payload), so one robot cannot do it alone, and decision 8 fails.
