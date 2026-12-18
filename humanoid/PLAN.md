# Plan of the pivot: teach a humanoid by talking to it

Status: accepted by Munish on 2026-12-16 ("The hypothesis makes sense."), with one change: no bridge to the product Skydive
("Drop the skydive bridge unless its necessary."). It is not necessary. Nothing here has run. The research is in `SKYDIVE.md`, `NOVELTY.md`, and `STACK.md`. Two reviewers were told to refute the first draft;
section 8 lists what they found.

Munish gave the narrative on 2026-12-16: "using human input through voice and the 'robots' visual perception it can
be trained faster in real time and deployed consistently using this architecture model." Munish then added: "We need that
skydive like model or functionality though."

## 1. What is taken and what is open

| Idea | State | Source |
|---|---|---|
| Skydive, or an agent like it, drives a simulated humanoid | Taken as a demo: 174 robot demos in two days, 8 with a humanoid | Awesome-skydive-robotics |
| A robot learns from spoken corrections | Taken: real arm, weights change between rounds | Yell At Your Robot, 2403.12910 |
| Obey the advice, then learn to do it without the advice | Taken, also for navigation and locomotion | Advice Distillation, 2203.11197 |
| Weights change while a person corrects the robot | Taken for correction by hand | Live Imitation, 2612.16126 |
| Language coaching against human demonstrations | Partly taken: a model is the coach, at equal data, on arms | CoachSI, 2611.25529 |
| Talking against showing, live against late, at equal human time | Not found | The search of `NOVELTY.md` |

## 2. The hypothesis

**At equal human time, a humanoid learns a new task faster from live speech than from a person who shows it the motions,
and faster than from the same speech after the attempt.**

- Why it can be true: to show a humanoid the motion, a person drives its whole body, often with VR equipment. To talk
  needs no equipment, and one sentence can hold for many decisions of the robot.
- Why it can be false: one second of showing gives many exact actions. One second of speech gives a few rough ones, and
  it comes late by the reaction time of the person.
- It is false if showing, or late speech, needs the same or less human time to reach the same success with the person
  silent.
- The answer depends on how good and how costly the showing is. So the result is a curve: the cost of showing at which
  speech becomes the better choice. One number at one cost is not a result.

The method is a combination of known parts and the paper says so. The contribution is the measurement and its answer.

## 3. The system

One small fast model is the brain. It reads the camera and a live stream of words, and it sends commands straight to a
ready whole-body controller that keeps the balance. This is the Skydive-like part: it sees all the time, obeys at once, and
can be interrupted during a motion. It trains on the corrections. In deployment the person is silent and nothing else
changes. The product Skydive has no part in the system: it is closed, it cannot be trained, and it needs a web page between
itself and the robot.

| Part | First choice | Fallback |
|---|---|---|
| Simulator and body | MuJoCo, Unitree G1 | None needed |
| Whole-body controller | SONIC, in our own port without TensorRT | holosoma |
| Hearing | Nemotron Speech Streaming, 80 ms pieces | Voxtral Realtime |
| Fast model | A small vision-language model with an action output, about 0.8B | A frozen image encoder with a small trained head |

The fast model must understand words such as "left" and "lower" before the first correction. It learns this from scripted
walks with matching words. A reviewer estimates 3 to 5 days of work for it and 3 to 5 GPU hours.

The commands go through one fixed rule of the body (`Legs` in `words.py`, `ROUTINE.md` section 5.2): a command names a place, a
heading, a place of the hand, and a press, and the rule chooses the gait. All arms use it.

## 3a. The tasks: long and with many steps

Munish set this on 2026-12-16: "The tasks need to be multistep and long horizon. Think like teaching a toddler to be potty
trained, learn how to write etc." And later: "These all have to be long horizon complex tasks though." So a single action, such as "walk to the table", is not a task of the paper. It is a step.

Both of his examples have a structure that the experiment can use:

| Example | What is hard | Task for the humanoid (draft) |
|---|---|---|
| Potty training | The order: see the signal, go there, do each step, finish, go back. The child knows most single steps | **Routine.** 12 or more steps in a fixed order that only the person knows, with a signal that starts it. For example: the light turns on, walk to the shelf, crouch, press, wait, go to the sink, press, go back |
| Learning to write | The motion itself. It grows from strokes to letters to words | **Writing.** Walk to the board, take the pen, write a word, put the pen back. The practice grows from strokes to letters to words |

- Only whole tasks count as results: the full routine, or a full written word that starts with the walk to the board. Single
  strokes, letters, and single steps are practice and are not results. My proposal for the lower limit is 12 steps and 2 minutes.
- Routine is mostly "what comes next". Writing is mostly "how to move". So the two tasks test the two sides of the claim.
- A teacher of a child helps a lot at first and less each day. The main curve of the paper is the same: how much help each
  session needs, until the robot does the whole task alone.
- Why length matters for the claim: with help during the attempt, the robot gets past an early mistake and practises
  the later steps. With help after the attempt, it stops at the first mistake and the later steps get no practice. So the
  gain of live speech must grow with the number of steps. This is a second prediction that a test can prove false.
- Presses and drawing need a controller that moves the wrist to a point. SONIC takes wrist targets. The simple walking
  policy of day 1 does not. This makes SONIC necessary, or another whole-body controller with wrist targets.

## 3b. What the demos of 2026-12-16 change

Three sources that Munish sent or that came up with them:

| Source | What it shows | What it does not show |
|---|---|---|
| Video "SkyDive + General S0" | A robot hand puts a bolt upright in about 4 s. The frames look like a simulation, and one report says so. Another repost says "real robot". The maker is not known | Success rate, teaching, or learning |
| RoboClock, arXiv 2611.32233, and a post of its first author | Skydive clicks on a panel with actions such as "Move by" and "Grasp" to drive two arms. The post says that it caught a rolling egg and stopped a fire within 6 s. The picture of the post shows a simulator speed of 0.76x | A score for Skydive. The table of the repository has none on 2026-12-16 |
| Dex-S0, arXiv 2611.38281, read in part | A planner sends a rough motion, and a trained controller moves the fingers | Teaching by a person, or weight changes |

So "it does what you name, with no training" is taken, and it gets better each week. Two parts stay open: a task that only the
person knows, and a robot that keeps it and does it alone. Three changes follow. Munish accepted the second on 2026-12-16. The
first and the third are my proposals.

1. Each main task has facts that no model can guess: the order, the places, and the signal of this person.
2. One more comparison, `notes`: the same robot hears the same live speech, keeps it only as text notes, and does not train. If notes
   are as good as training, then the claim about training is false. A reviewer asks for this first.
3. The simulator clock runs while the model thinks, in each result. RoboClock shows why: on its Easy level the success of GPT-6
   Astra goes from 19.0% to 3.0% with this rule.

## 4. The first test

This test can end the idea before a large build. It was planned for the 2D world. On 2026-12-17 Munish decided: "Drop the 2D and do the
humanoid." The 2D robot did only 60% and 44% of the routines with perfect words (`TALK_TEST.md`). The humanoid does 94% (`ROUTINE.md`).
So the arms, the human time, and the gate below now hold for the humanoid, and the routine is the one of `ROUTINE.md`.

- First the robot learns to follow words. The test tasks are routines of 3, 6, and 12 steps with a hidden plan. The check before the test:
  the silent robot solves less than 50% of the scenes, and the robot with words more than 90%.
- Arms: live speech; the same speech with weight changes between attempts; the same speech after the attempt; showing.
- A scripted person speaks or shows. It has a reaction delay of 0.5 or 1 s and makes errors. "After" gets the exact moment.
- Human time is the time of watching plus the time of speaking or showing. All arms get the same training steps for each
  labelled sample.
- Showing runs at several costs and qualities, from perfect to poor.
- 10 seeds. Measure: success with the person silent, against human time, as the area under the curve.

Go on if live speech needs at least 25% less human time than late speech at both delays, and beats showing in a part of
the cost range that is real for a humanoid. That range must come from a published source before the run. If not, the
hypothesis is dropped.

## 5. Timeline

| Dates | Work | Gate |
|---|---|---|
| Dec 17 to 20 | The fast model follows the words of the scripted person on the humanoid | Enough whole routines with words (`ROUTINE.md` section 5) |
| Dec 21 to 24 | The first test of section 4 on the humanoid, few seeds. Beside it: hearing, brain, and body run together | A spoken word changes the motion in less than 0.5 s while the training runs on the same GPU, and the robot does not fall |
| Dec 26 to Jan 2 | The routine on the humanoid, all arms, 10 seeds | The result of section 4 holds on the humanoid |
| Jan 3 to 11 | The second task (writing). Routines of several lengths. Changed delays and errors. A few real voices | The result holds on both tasks, or the paper says where it stops |
| Jan 12 | Results freeze | |
| Jan 14 | Abstract due | |
| Jan 22 | Paper due | |

There is no free week. If a gate slips by more than three days, ICML is not possible with this plan. `NOVELTY.md` gives
2027-03-01 for IROS 2027 (a search result, not checked) as the next venue.

Computer time is not the limit: a reviewer estimates about 440 simulated hours for the first draft, about 88 hours on the
first machine. With 10 seeds it is more, and the second machine takes a part.

## 6. Failure modes

| Failure | Answer |
|---|---|
| The scripted person decides the result | Vary its delay, errors, and words. Report the range in which the claim holds. Add real voices |
| Live speech wins only because it repairs the attempt | The arm with weight changes between attempts separates the two |
| A late word teaches the wrong moment | Move the label back by the known delay, and report both forms |
| Old corrections kept in the input are enough, with no training | An extra arm on the humanoid |
| "The humanoid adds nothing" | At least one task in which height or hands decide the success |
| Another group publishes first | The group of Live Imitation has each part. Section 4 comes first for this reason |

## 7. Setup

`STACK.md` section 6 has the commands. Since 2026-12-17 the G1 walks, strafes, squats, and moves both hands to points with
SONIC, in our own port (`sonic.py`, `arms.py`). It needs no TensorRT and no GPU.

Work split: the first machine (Linux) has SONIC and the live loop. The port is plain Python, so it
probably runs on the second machine (Windows) too. That is not tested. All arms of one comparison use one controller on one machine.

## 8. What the two reviewers changed

1. The step "the model with the words teaches the model without them" is known work. It is now a tool, not the claim.
2. "Live help is better than late help" is the expected result. The question "talking or showing" is now in the centre.
3. The script could show perfect actions for free. Showing now has a cost range and errors.
4. The first model that understands words was missing from the timeline.
5. Three seeds became ten, and the test in the 2D world is new.
