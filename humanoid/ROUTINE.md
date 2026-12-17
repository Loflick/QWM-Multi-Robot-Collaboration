# The task "Routine" on the humanoid

Status 2026-12-17: the world and the body work. No robot learns yet. The numbers here are checks and not results.
The design is a draft: Munish set the rule (long tasks with many steps), and the details below are a proposal.

## 1. The task

A light turns on. The G1 presses 12 buttons in an order that only the person knows, and goes back to the mat. One
routine takes about 3 minutes of robot time.

- Six posts stand around the mat, each with one button: two low (0.62 m), two middle (0.90 m), two high (1.15 m). A low
  button needs a squat. Places, heights, and the order change with the seed.
- The whole post has the color of its button, because the camera at the head looks down and often misses the button.
  This came after the checks of section 2 and the picture, and it changes only the color.
- A press is real contact: the hand moves the button 1.5 cm against a spring.
- A button out of order ends the attempt. The same button counts again only after the robot was 0.8 m away.
- Success is the whole routine, with the return to the mat. Single presses are not a result.

Code: `routine.py`. It uses `sonic.py` and `arms.py`.

## 2. Can the body do it?

A script with the exact order and the exact places moves the robot. This is the upper limit for a robot that learns. The
2D test failed at this point: with perfect words its robot did only 60% and 44% of the routines (`TALK_TEST.md`).

| Scenes | Version | Whole routines | Falls |
|---|---|---|---|
| 0 to 7 | served to fix the script | 8 of 8 | 0 |
| 100 to 119, new | commit `ceab818` | 18 of 20 | 0 |
| 200 to 219, new | commit `c435a9a` | 20 of 20 | 0 |

Both failures of the second row were walks that did not arrive. The last version walks at another speed near a place.

![The routine of scene 100. Left: outside. Right: the camera at the head](routine_check.jpg)

What the checks say about the commands of a later robot:

- Below about 0.3 m/s the robot can step in place for ever. At 0.8 m/s it can walk in circles around a near goal.
- A new direction each 0.1 s makes the walk about 50% faster (`STACK.md` section 6). Each arm needs the same limiter.
- After a stop, the robot walks on for 5 to 10 cm. A squat moves the pelvis back by about 0.25 m.

## 3. Is a small brain fast enough?

`brain_speed.py` measures Qwen3.5-0.8B (Apache-2.0, the same base as Dexter-1-0.8B) on the RTX 5090. The input is two head
pictures (320x240) and the last words, 205 tokens. The output is one command from a new layer, with no text generation.

| | One command, median | 95% | GPU memory |
|---|---|---|---|
| Alone | 26 ms | 27 ms | 1.6 GiB |
| Beside the training of all weights (batch of 8) | 80 ms | 117 ms | 1.6 + 11.0 GiB |

One training step takes 159 ms. The new layer is random, so this says nothing about how well the model learns.

Two traps of the setup, both fixed in the environment or the code: without the package `flash-linear-attention` a command
needs 1.8 s, and the 3D convolution of torch 2.9 needs 1.6 s in bfloat16. `brain_speed.py` uses an equal matrix product.

## 4. Is the hearing fast enough?

`hearing_speed.py` plays 20 short spoken corrections to Nemotron Speech Streaming 0.6B at the speed of speech. The voice is
synthetic (Piper) and clean, so this is the easy case. The delay is from the end of the phrase to its last word as text.

| Setting | Delay, median | Delay, worst | Exact phrases |
|---|---|---|---|
| Pieces of 80 ms | 98 ms | 330 ms | 17 of 20 |
| Pieces of 160 ms | 124 ms | 421 ms | 17 of 20 |
| Pieces of 560 ms | 303 ms | 891 ms | 17 of 20 |

- The memory is 2.4 GiB. We take pieces of 80 ms: a longer piece does not help here.
- "stop" became "top" with each setting, "squat" became "fat" or "flat", and one "no" became "know". So the brain must
  train on the text that the hearing gives, not on perfect text. The word for an emergency stop needs its own test.

The sum, from three separate measurements: hearing 98 ms, brain beside its training 80 ms, and a wait of at most 100 ms for
the next plan. This is about 0.3 s in the usual case, against the gate of 0.5 s. The worst cases together are about 0.55 s.
The parts have not run together yet, so the gate is not passed yet.

## 5. What is open

- The robot has no words yet. The next step is a scripted person that says what the script of section 2 does, and a
  first model that follows these words from the pictures.
- The button posts are easy to see, and the room is empty. The task "Writing" is not started.
- One person, one press at a time, right hand only.
