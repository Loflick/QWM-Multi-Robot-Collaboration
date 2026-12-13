# Failed scenes: `car`, layout options `layout=door,arena_half=5.0,horizon=300,num_pillars=2`, training seed 0

Source: the best checkpoint of the run at commit `7f4774e`, evaluated with the search at depth 2 on 2,048 scenes.
644 scenes failed (31.4 percent). A scene fails when the 300 steps end
before each crate is in its bay and the robot holds no crate.
`jev/workshop/record_scenes.py` ran the evaluation again and kept each step. Each scene has the outcome
of the saved evaluation (0 scenes differ).
`jev/workshop/failure_page.py` made this page from the record.

The pictures are plots of the state of the world. They are not the camera of `jev/LABELS.md`.
No person chose the scenes: the sheet shows the first failed scenes in scene order, and the animations
are the first 2 failed scenes for each count of crates in the bay, then the first 2 failed scenes
in which the robot holds no crate at the end.

## How to read a picture

- A ring is a bay, with its number beside it. A disc with the same number and colour is its crate.
- The black disc is the robot. Its short black line points ahead. A grey line from the robot to a crate is the tow link or the grip.
- A grey block is a wall. A grey disc is a pillar. The gap in the wall is the door.

## A solved scene, for reference

![solved scene](scene_1000_0.gif)

## Counts over the 644 failed scenes

| Fact at the end of the scene | Failed scenes |
|---|---|
| 0 of 3 crates in the bay | 193 |
| 1 of 3 crates in the bay | 215 |
| 2 of 3 crates in the bay | 233 |
| 3 of 3 crates in the bay (the robot still holds a crate) | 3 |
| The robot holds a crate | 456 |
| The robot is less than 1.0 m from where it was 50 steps before | 496 |
| The robot is less than 0.6 m from a wall | 491 |
| The robot is less than 0.6 m from the arena edge (from its centre) | 58 |
| A crate that the robot does not hold is less than 1.0 m from its bay, but not in it | 88 |
| The robot holds a crate, and the bay of this crate is in the other room | 415 |
| Both: it holds a crate for the other room and is less than 0.6 m from a wall | 392 |

The failed scenes leave 1,242 crates out of the bay. 522 of them did not move in the scene.
821 of them end in the room that does not hold their bay.

Success by the number of crates that start in the other room than their bay (these crates must pass the door):

| Crates that must pass the door | Scenes | Success |
|---|---|---|
| 0 | 216 | 0.968 |
| 1 | 698 | 0.791 |
| 2 | 796 | 0.613 |
| 3 | 338 | 0.459 |

## The first 12 failed scenes

Each panel shows one whole scene.

![traces](traces.png)

## Failed scenes in motion

**seed 1000, scene 12.** Crates in the bay at the end: 0 of 3. The robot holds crate 1 at the end. It ends at a wall. In the last 50 steps it drove 7.4 m and ended 0.6 m from where it was 50 steps before. Crate 3 did not move.

![seed 1000, scene 12](scene_1000_12.gif)

**seed 1000, scene 27.** Crates in the bay at the end: 0 of 3. The robot holds crate 2 at the end. It ends at a wall. In the last 50 steps it drove 7.5 m and ended 0.8 m from where it was 50 steps before. Crate 1 did not move.

![seed 1000, scene 27](scene_1000_27.gif)

**seed 1000, scene 15.** Crates in the bay at the end: 1 of 3. The robot holds crate 2 at the end. It ends at a wall. In the last 50 steps it drove 0.7 m and ended 0.3 m from where it was 50 steps before. Crate 1 did not move.

![seed 1000, scene 15](scene_1000_15.gif)

**seed 1000, scene 24.** Crates in the bay at the end: 1 of 3. The robot holds crate 1 at the end. It ends at a wall. In the last 50 steps it drove 5.2 m and ended 0.4 m from where it was 50 steps before. Crate 3 did not move.

![seed 1000, scene 24](scene_1000_24.gif)

**seed 1000, scene 1.** Crates in the bay at the end: 2 of 3. The robot holds crate 3 at the end. It ends at a wall. In the last 50 steps it drove 1.8 m and ended 0.2 m from where it was 50 steps before.

![seed 1000, scene 1](scene_1000_1.gif)

**seed 1000, scene 16.** Crates in the bay at the end: 2 of 3. The robot holds crate 2 at the end. It ends at a wall. In the last 50 steps it drove 0.8 m and ended 0.1 m from where it was 50 steps before.

![seed 1000, scene 16](scene_1000_16.gif)

**seed 1004, scene 86.** Crates in the bay at the end: 3 of 3. The robot holds crate 2 at the end. In the last 50 steps it drove 13.4 m and ended 2.8 m from where it was 50 steps before.

![seed 1004, scene 86](scene_1004_86.gif)

**seed 1005, scene 11.** Crates in the bay at the end: 3 of 3. The robot holds crate 1 at the end. In the last 50 steps it drove 12.5 m and ended 3.6 m from where it was 50 steps before.

![seed 1005, scene 11](scene_1005_11.gif)

**seed 1000, scene 29.** Crates in the bay at the end: 2 of 3. The robot holds no crate at the end. In the last 50 steps it drove 6.2 m and ended 2.5 m from where it was 50 steps before.

![seed 1000, scene 29](scene_1000_29.gif)

**seed 1000, scene 54.** Crates in the bay at the end: 2 of 3. The robot holds no crate at the end. In the last 50 steps it drove 13.7 m and ended 2.5 m from where it was 50 steps before.

![seed 1000, scene 54](scene_1000_54.gif)
