# Clips for the failure notes: task Deliver, options `layout=door,arena_half=5.0,horizon=300,num_pillars=2`

This page is step 2 of the way to the label list (`jev/LABELS.md` section 10.3). Two persons watch
the same clips of failed scenes. Each person writes notes alone. The label list comes later from
both sets of notes.

## What to do

1. Work alone. Do not read the notes of the other person before both persons are done.
2. Copy `notes_template.md` to `notes_<your name>.md`. Keep your file on your computer until both
   persons are done. Then commit both files to this folder.
3. Watch each clip. Write in your own words what went wrong. One clip can have more than one fault.
4. Write the step at which it starts to go wrong. Each clip shows its step at the top right.
5. Write "cannot tell" when you cannot tell. Do not guess.
6. Use no fixed list of words. A clip repeats without end, so you can watch it again.

## The task

One robot brings each of 3 crates to its own bay. The scene is solved when each crate is in its bay
and the robot holds no crate. The scene fails when 300 steps (75 s) end before that.
The robot gets a reward only for a solved scene.

## How to read a clip

- A ring is a bay. A filled disc is a crate. A crate and its bay have the same colour and the same number.
- The dark disc is the robot. The short dark line is its nose: it shows where the robot points.
- A grey line from the robot to a crate shows that the robot holds that crate.
- The thin light line is the path of the robot in the last 60 steps.
- A grey block is a wall, and the gap in it is the door.
- A grey disc is a pillar.
- A clip runs faster than the world. Its last picture stays for a moment before the clip starts again.

## Clips

### `omni`

It moves in each direction. It grips a crate at any side.

25 of 2,048 scenes failed (1.2 percent). The robot acts with the search at depth 2, a random pick.
The clips are the first 12 failed scenes in scene order.

A solved scene, for comparison (117 steps):

![omni-solved](omni_solved.gif)

| **omni-01** | **omni-02** | **omni-03** |
|---|---|---|
| ![omni-01](omni_01.gif) | ![omni-02](omni_02.gif) | ![omni-03](omni_03.gif) |
| seed 4000, scene 68 | seed 4002, scene 29 | seed 4002, scene 66 |

| **omni-04** | **omni-05** | **omni-06** |
|---|---|---|
| ![omni-04](omni_04.gif) | ![omni-05](omni_05.gif) | ![omni-06](omni_06.gif) |
| seed 4002, scene 180 | seed 4002, scene 191 | seed 4003, scene 23 |

| **omni-07** | **omni-08** | **omni-09** |
|---|---|---|
| ![omni-07](omni_07.gif) | ![omni-08](omni_08.gif) | ![omni-09](omni_09.gif) |
| seed 4003, scene 78 | seed 4003, scene 207 | seed 4004, scene 1 |

| **omni-10** | **omni-11** | **omni-12** |
|---|---|---|
| ![omni-10](omni_10.gif) | ![omni-11](omni_11.gif) | ![omni-12](omni_12.gif) |
| seed 4004, scene 70 | seed 4004, scene 77 | seed 4004, scene 96 |

### `diff`

It has two wheels and turns on the spot. It grips a crate at its front.

25 of 2,048 scenes failed (1.2 percent). The robot acts with an action sampled from the policy.
The clips are the first 12 failed scenes in scene order.

A solved scene, for comparison (134 steps):

![diff-solved](diff_solved.gif)

| **diff-01** | **diff-02** | **diff-03** |
|---|---|---|
| ![diff-01](diff_01.gif) | ![diff-02](diff_02.gif) | ![diff-03](diff_03.gif) |
| seed 4000, scene 76 | seed 4000, scene 251 | seed 4001, scene 94 |

| **diff-04** | **diff-05** | **diff-06** |
|---|---|---|
| ![diff-04](diff_04.gif) | ![diff-05](diff_05.gif) | ![diff-06](diff_06.gif) |
| seed 4001, scene 140 | seed 4001, scene 250 | seed 4002, scene 57 |

| **diff-07** | **diff-08** | **diff-09** |
|---|---|---|
| ![diff-07](diff_07.gif) | ![diff-08](diff_08.gif) | ![diff-09](diff_09.gif) |
| seed 4002, scene 103 | seed 4002, scene 121 | seed 4002, scene 141 |

| **diff-10** | **diff-11** | **diff-12** |
|---|---|---|
| ![diff-10](diff_10.gif) | ![diff-11](diff_11.gif) | ![diff-12](diff_12.gif) |
| seed 4002, scene 182 | seed 4002, scene 251 | seed 4003, scene 178 |

### `car`

It steers with a turn radius and it can reverse. It tows a crate behind it on a link.

46 of 2,048 scenes failed (2.2 percent). The robot acts with the search at depth 2, a random pick.
The clips are the first 12 failed scenes in scene order.

A solved scene, for comparison (135 steps):

![car-solved](car_solved.gif)

| **car-01** | **car-02** | **car-03** |
|---|---|---|
| ![car-01](car_01.gif) | ![car-02](car_02.gif) | ![car-03](car_03.gif) |
| seed 4000, scene 3 | seed 4000, scene 10 | seed 4000, scene 37 |

| **car-04** | **car-05** | **car-06** |
|---|---|---|
| ![car-04](car_04.gif) | ![car-05](car_05.gif) | ![car-06](car_06.gif) |
| seed 4000, scene 47 | seed 4000, scene 78 | seed 4000, scene 144 |

| **car-07** | **car-08** | **car-09** |
|---|---|---|
| ![car-07](car_07.gif) | ![car-08](car_08.gif) | ![car-09](car_09.gif) |
| seed 4000, scene 190 | seed 4001, scene 14 | seed 4001, scene 18 |

| **car-10** | **car-11** | **car-12** |
|---|---|---|
| ![car-10](car_10.gif) | ![car-11](car_11.gif) | ![car-12](car_12.gif) |
| seed 4001, scene 52 | seed 4001, scene 151 | seed 4001, scene 174 |

### `reach`

It has two wheels and it is slow. It grips a crate at the end of an arm, 1.2 m ahead. The arm passes above a wall.

88 of 2,048 scenes failed (4.3 percent). The robot acts with the search at depth 2, a random pick.
The clips are the first 12 failed scenes in scene order.

A solved scene, for comparison (143 steps):

![reach-solved](reach_solved.gif)

| **reach-01** | **reach-02** | **reach-03** |
|---|---|---|
| ![reach-01](reach_01.gif) | ![reach-02](reach_02.gif) | ![reach-03](reach_03.gif) |
| seed 4000, scene 4 | seed 4000, scene 10 | seed 4000, scene 16 |

| **reach-04** | **reach-05** | **reach-06** |
|---|---|---|
| ![reach-04](reach_04.gif) | ![reach-05](reach_05.gif) | ![reach-06](reach_06.gif) |
| seed 4000, scene 17 | seed 4000, scene 50 | seed 4000, scene 61 |

| **reach-07** | **reach-08** | **reach-09** |
|---|---|---|
| ![reach-07](reach_07.gif) | ![reach-08](reach_08.gif) | ![reach-09](reach_09.gif) |
| seed 4000, scene 127 | seed 4000, scene 136 | seed 4000, scene 173 |

| **reach-10** | **reach-11** | **reach-12** |
|---|---|---|
| ![reach-10](reach_10.gif) | ![reach-11](reach_11.gif) | ![reach-12](reach_12.gif) |
| seed 4000, scene 205 | seed 4000, scene 235 | seed 4001, scene 8 |

### `fork`

It steers with a turn radius and it can reverse. It grips a crate at its front.

66 of 2,048 scenes failed (3.2 percent). The robot acts with an action sampled from the policy.
The clips are the first 12 failed scenes in scene order.

A solved scene, for comparison (184 steps):

![fork-solved](fork_solved.gif)

| **fork-01** | **fork-02** | **fork-03** |
|---|---|---|
| ![fork-01](fork_01.gif) | ![fork-02](fork_02.gif) | ![fork-03](fork_03.gif) |
| seed 4000, scene 13 | seed 4000, scene 42 | seed 4000, scene 60 |

| **fork-04** | **fork-05** | **fork-06** |
|---|---|---|
| ![fork-04](fork_04.gif) | ![fork-05](fork_05.gif) | ![fork-06](fork_06.gif) |
| seed 4000, scene 65 | seed 4000, scene 87 | seed 4000, scene 94 |

| **fork-07** | **fork-08** | **fork-09** |
|---|---|---|
| ![fork-07](fork_07.gif) | ![fork-08](fork_08.gif) | ![fork-09](fork_09.gif) |
| seed 4000, scene 137 | seed 4000, scene 140 | seed 4000, scene 153 |

| **fork-10** | **fork-11** | **fork-12** |
|---|---|---|
| ![fork-10](fork_10.gif) | ![fork-11](fork_11.gif) | ![fork-12](fork_12.gif) |
| seed 4000, scene 221 | seed 4000, scene 224 | seed 4000, scene 250 |

## Source

Each robot is the best checkpoint of a plain training with no labels (`jev/LABELS.md` decision 18).
The scenes are development scenes: no result of a report uses them (`jev/LABELS.md` section 10.4).
`jev/workshop/notes_page.py` made this page with up to 12 failed scenes for each body.

| Body | Commit of the run | Training seed | First seed of the scenes | Scenes |
|---|---|---|---|---|
| `omni` | `224ed82` | 0 | 4000 | 2,048 |
| `diff` | `224ed82` | 0 | 4000 | 2,048 |
| `car` | `224ed82` | 0 | 4000 | 2,048 |
| `reach` | `224ed82` | 0 | 4000 | 2,048 |
| `fork` | `224ed82` | 0 | 4000 | 2,048 |
