# Plan of the pivot: a humanoid that learns from live speech

Status: a draft of Claude from 2026-12-16. Munish gave the direction and has not accepted the hypothesis. Nothing here
has run. The research is in `SKYDIVE.md`, `NOVELTY.md`, and `STACK.md`.

Munish gave the narrative on 2026-12-16: "using human input through voice and the 'robots' visual perception it can
be trained faster in real time and deployed consistently using this architecture model." He then added: "We need that
skydive like model or functionality though."

## 1. What is taken and what is open

- Taken: Skydive, or an agent like it, drives a robot or a simulated humanoid. A community list had 174 such demos
  two days after the launch, eight of them with a humanoid. This cannot be our claim. It can be our demo.
- Taken: a robot learns from spoken corrections over some rounds (Yell At Your Robot, 2024, a real robot arm).
- Taken: a robot updates its weights while a person corrects it by hand (Live Imitation, 2026-12-10, real arms).
- Not found in the search: the same spoken correction given live or after the attempt, at equal speaking time, with
  weight updates while the robot moves. Not found on a humanoid at all.

## 2. The hypothesis

**A robot that obeys a spoken correction at once, and trains on it while it moves, reaches the same success with less
human speaking time than a robot that gets the same teacher's corrections after the attempt.**

It is false if the live robot needs the same or more speaking time to reach the target.

## 3. The method

1. The robot sees through its head camera and hears a stream of words. A small fast model reads both and gives a
   command to a ready walking controller: direction, facing, speed, and height.
2. A person speaks while the robot moves. The model has the words in its input, so the robot obeys at once.
3. The same model then trains to do the same thing without the words. The action that it took with the correction is
   the target for the same camera view without the correction. No person gives an action label.
4. The new weights act in the next decision, in the same attempt.
5. In deployment the person is silent. The model, its input, and its output stay the same.

Point 3 joins the live loop and the learning: the model with the words teaches the model without them. If this step
is new is not checked.

| Part | First choice | Fallback |
|---|---|---|
| Simulator and body | MuJoCo, Unitree G1 | None needed |
| Walking controller | Unitree policy on day 1, then SONIC | holosoma |
| Hearing | Nemotron Speech Streaming, 80 ms pieces | Voxtral Realtime |
| Fast model | A small vision-language model with an action output, built like Dexter-1-0.8B | A frozen image encoder with a small trained head |
| Slow planner | None at the start | MiniCPM-o 4.5 |

## 4. The experiment

Tasks, each from the head camera: go to a named object through clutter; stop at the right distance from it; go down to
the right height at a shelf; follow a moving person. Each has a success test from the simulator state.

The speaker is a script that knows the simulator state. It gives short sentences with a reaction delay of 0.5 to 1 s,
and its cost is the time of its speech. Its words vary. A small test with real voices comes at the end.

| Arm | When the person speaks | When the weights change |
|---|---|---|
| Live | During the attempt | During the attempt |
| Live, late update | During the attempt | Between attempts |
| After | After the attempt, about the same errors | Between attempts |
| Prompt only | During the attempt | Never: old corrections stay in the input |
| Plain imitation | Never: the script gives actions for the same human time | During the attempt |

- Main measure: seconds of human speech to 90% success with the person silent.
- Second measure: the delay from the end of a word to the new command.
- "Prompt only" is the arm that can make the training useless. It must be strong.
- "After" must get a fair form: the sentence names the moment that it speaks about.

## 5. Failure modes

| Failure | Answer |
|---|---|
| The script decides the result | Vary its delay, its errors, and its words. Report the range in which the claim holds |
| "Live" wins only because it repairs the attempt and so gives better data | That is part of the claim. The arm "live, late update" shows how much comes from the weights |
| The robot obeys a wrong correction and learns it | Count wrong corrections. A correction trains only if the robot then does better by the simulator test; report both forms |
| Weights that change during the motion make the robot fall | The walking controller is frozen. Only the fast model trains |
| A reviewer asks why a humanoid | The tasks use height and facing. The learning claim does not depend on the body; say so |
| Another group publishes first | Live Imitation can add speech. The gates below are early for this reason |

## 6. Gates and timeline

Each gate has a date and a stop rule. The first two cost little.

| Dates | Work | Gate |
|---|---|---|
| Dec 17 to 18 | Humanoid walks to a goal in MuJoCo and saves camera images. Measure the hearing model and the fast model on this GPU | The walk works, and both models together answer in less than 0.3 s |
| Dec 19 to 21 | The live loop: spoken words change the walk during the motion | Less than 0.5 s from the end of the word to the new command, median. If not: no live claim, stop |
| Dec 22 to 28 | One task, the arms "live", "after", and "prompt only", 3 seeds, scripted speaker | "Live" needs at least 25% less speech than both. If not: stop, and choose again |
| Dec 29 to Jan 8 | All tasks, all arms, 5 seeds, changed speaker delay and errors | The gain holds on at least 3 of 4 tasks |
| Jan 5 to 12 | Real voices, small. Figures. Text of the method | Results freeze on Jan 12 |
| Jan 14 | Abstract due | |
| Jan 15 to 22 | Writing and repeats only. Paper due Jan 22 | |

The plan has about three free days in total. The holidays are inside it.

## 7. Setup

`STACK.md` section 6 has the commands, none of them tested. They start after the GPU run of the night ends, in a new
environment outside this repository. SONIC needs TensorRT 10.13, which needs an NVIDIA Developer login of Munish.

Work split: the first machine (Linux) has the simulator, SONIC, and the live loop. The second machine (Windows) has MuJoCo
with the simple walking policy, and runs arms of the experiment. SONIC does not run on Windows.

## 8. Open for Munish

1. Accept, change, or reject the hypothesis of section 2.
2. The first body of tasks: walking and posture only, as here, or hands also. Hands add a controller and at least a week
   (an estimate of Claude).
3. Real voices: who speaks, and whether a university rule on tests with people applies.
