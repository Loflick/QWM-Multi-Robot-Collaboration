# The two-day test: talking against showing in the 2D world

Status: written before the first run, 2026-12-16. `PLAN.md` section 4 orders this test. Code: `talk_test.py`.

## 1. The question

At equal human time, does live speech teach a changed task faster than showing, and faster than the same speech after
the attempt? And for which kind of change?

Prior work that came up after the plan was accepted, read in part:

- Zero2Skill (arXiv 2607.14047, July 2026, a real arm): language feedback needs 4.8 minutes of human time for 50 episodes
  and full teleoperation needs 30.0, with the same final success. So "language saves human time" is known for an
  autonomous system that collects data. It is not live speech that trains the policy during the motion.
- RT-H (arXiv 2403.01823): training on language corrections beats training on teleoperated corrections, at an equal count
  of episodes and not at equal human time.

So a plain "talking wins" is a weak claim. The open part is when it wins. This test has three kinds of change for that.

## 2. The world and the changed tasks

The task Deliver of `qwm/workshop.py`, body `omni`, 3 crates, no pillar, 0.25 s for a step, at most 300 steps. The robot
sees its place, the crate that it holds, the gap to each crate and each marked spot, and the gap of each crate to each spot.
Small gaps come in a second, finer scale. It does not see a wall, and it does not see which spot belongs to which crate.

Before the test the robot learns two things:

- The base task with no word: crate k goes to spot k, and there is no wall.
- 12 words: crate 1 to 3, spot 1 to 3, door, left, right, up, down, drop. A word holds until the next word. The practice of the
  words uses every pair of a crate and a spot, with and without the wall. The robot never acts there without a word.

Three tasks change one thing:

| Task | What changes | Kind |
|---|---|---|
| `swap` | Each crate belongs to another spot | What to do |
| `door` | A wall with a door is in the way. The robot does not see the wall | Which way to go |
| `shift` | The true place is 0.7 m to the left of each marked spot | How exactly to do it |

Three tasks are long routines. The user ordered long tasks with many steps on 2026-12-16. All three changes hold at the same time,
and only the length differs. The crates that are not a part of the routine start in their true place.

| Task | Crates to bring | Words that a person says for one full attempt |
|---|---|---|
| `routine1` | 1 | about 11 |
| `routine2` | 2 | about 24 |
| `routine3` | 3 | about 37 |

The counts come from 512 scenes for each task, where the robot follows each word exactly.

## 3. The arms

| Arm | The person | Weights change |
|---|---|---|
| `live` | Speaks when the robot is wrong, until the crate is taken or delivered | At each step |
| `live_late` | The same | After the attempt |
| `after` | Watches. After the attempt, says one sentence for each wrong part, at most 5, with the exact moment | After the attempt |
| `show` | Takes the control when the robot is wrong, until the crate is taken or delivered | At each step |

- In `live`, `live_late`, and `after` the label is the action of the robot itself with the word in its input. In `show` it is the
  action of the person.
- The person speaks 0.5 or 1 s after the robot is visibly wrong. In some runs each tenth word is a wrong word.
- The person who shows reacts in 0.25 s and acts on the present state, with no noise or with noise of 0.3. This favours
  `show`.
- `after` stops an attempt that is wrong for 10 s, so that it does not waste the time of the person.
- One training step for each label in all arms, with the same batch. 10 seeds for each arm.

## 4. Human time

Human time is the time of watching, plus 1.5 s for each sentence after an attempt. A second of showing counts c times.
c stands for a slower motion under remote control, the equipment, and the resets. Each result is given for all c.

Sources for c on a humanoid. They compare remote control with a person who does the task alone, so they are a guide only:
EgoHumanoid-V2 (arXiv 2609.37181) has 2.92 and 5.45 on two tasks and 4.2 on average. DexViTac (arXiv 2603.17851) has 112.3 s
against 13.1 s for hands. TWIST2 (arXiv 2511.02832) collects 100 demonstrations in 15 minutes, so c can also be near 1.

## 5. Measure and gate

The main measure is the human time to 80% success with the person silent (100 scenes for each run). A run that does not
reach it in the budget of 15 minutes counts as "not reached". The second measure is the mean success over the budget.

Checks before the runs count: the silent robot solves less than 50% of each changed task, and the robot with perfect words
solves more than 90%. If a check fails, the task is changed and the change is written here.

Go on with the hypothesis if both hold:

1. `live` needs at least 25% less human time than `after`, at both delays, in at least 2 of the 3 tasks with one change.
2. `live` needs less human time than `show` with noise at a c of 2.9 or less, in at least 2 of the 3
   tasks with one change.

The long routines have their own rule, written before the first run:

3. `live` needs at least 25% less human time than `after` on `routine3`, at both delays.
4. The ratio of the human time of `after` to the human time of `live` is larger on `routine3` than on `routine1`, at both delays.

If 3 holds and 4 does not, live speech helps, but not more for a longer task. Then the prediction about the length is dropped.
If `after` does not reach 80% on a routine in the budget, the ratio uses the budget as its time. It is then a lower bound.

Also written down: the help for each attempt (seconds with a word or with the person in control). It shows if the help fades.

Also written down: `live` against `live_late`. If they are equal, the weight change during the motion is not a part of the claim.

## 6. What this test cannot show

`after` has a limit of 5 sentences and stops a stuck attempt. A long routine then shows only its first steps at the start. This is
the reason for rule 4, and it is also a choice of this design. A person who resets the robot to a later step is not tested.

The person is a script, the words are perfect text, and the world is flat. The test can end the idea. It cannot prove it for a
humanoid. The result for `show` depends on c, and c is not measured here.

## 7. Checks on one seed before the run

One network on the CPU, 24,000 practice steps, 100 scenes for each number. The base task with no word is at 95%.

| Task | Silent | With words |
|---|---|---|
| `swap` | 0% | 99% |
| `door` | 43% | 99% |
| `shift` | 0% | 98% |
| `routine1` | 0% | 96% |
| `routine2` | 0% | 96% |
| `routine3` | 0% | 89% (90.5% on 400 scenes) |

`routine3` is at the limit of the check of 90%, and `door` is near its limit of 50%. The run with 10 seeds decides both.

Three faults of the first version, now fixed:

- The robot practised too few pairs of a crate and a spot. With words it solved 0% of `swap`.
- The person said "drop" only within 0.2 m of the true place. The task accepts 0.35 m, so the robot and the person waited for
  each other.
- 12,000 practice steps are not enough. `swap` with words went from 74% to 99% with 24,000.

## 8. Results

Not run yet.
