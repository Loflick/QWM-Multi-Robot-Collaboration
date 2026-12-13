# Camera: a batched top view of the workshop world

Status on 2026-12-13: design. Not built. No learner has trained on it.

## 1. Problem

The labelling model of `LABELS.md` (decisions 1, 9, 14) watches a recording of a failed attempt
through a fixed camera on the scene. It selects a label from the fixed list of the task. The
workshop world has no renderer for many scenes at once. `jev/workshop/failure_page.py` draws one
scene at a time with matplotlib for a person. `jev/perception/render.py` draws the older team scene.

This file specifies `qwm/camera.py`. It is one function from a draw list to pictures
`uint8 [E, H, W, 3]`. It runs on the device of the state and has no Python loop over scenes. A
build agent builds it from this file alone.

## 2. Decisions that bind this file

- FD2, FD9: each task object has `draw(state, spec) -> DrawList`. The camera imports no task.
- FD9: a state with no geometry (gate, pad, stage, timer) gets a visible sign. A record holds
  each state that the picture shows.
- Main session: the states are stored, and a picture is rendered on request. No frame store.
- Main session: row 0 of a picture is the top (largest y). Column 0 is the left (smallest x).
- Main session: edges are smooth, with a ramp of one pixel.
- Main session: the resolution, the frame count, and the frame rate are parameters with no
  default. Question 4 of `LABELS.md` section 9 stays open (section 13).
- Main session: the pages of Deliver for the notes stay as they are now (section 12).
- Proposal of this file: `SceneSpec` (the world geometry of one run) lives in `qwm/camera.py`,
  because it is not a task. `draw(state, spec)` gets it.

## 3. Facts on the input of the labelling model (`LITERATURE.md`)

- Objev takes 8 video frames (section 3.3).
- d3 takes images and video and gives a track at 1 or 2 updates in one second (3.3).
- Jeveration takes one image. A dense call has 432 queries, one for each cell of 32 by 32 pixels
  (2, 3.3). This gives about 442,000 pixels. That is a calculation, not a statement.
- The vendor pattern "What changed" sends the frame before, or a short history of frames, and gets
  yes, no, or a choice (3.1).
- PlayJev: "one still frame carries no velocity" (2).
- One state holds many independent questions with typed outputs, for example Choice (3.1). GS1
  holds text items and images in one state, with a Qwen3.5 vision tower (3.3, 3.4). So the option
  list can be an input.
- Speed of one call: 31 to 43 ms (0.8B, H200), 78 ms for a dense call, 160.6 ms (B200), 0.6 s
  for ReSOAR with images (3.4, 3.5). No source gives a speed on an RTX 5090 (3.4).
- A merged option gets 5 to 12 points less probability (3.2). "None of these" is a merged option.
- Frames of one episode are not independent. A split by episode is the minimum (9.4).
- The document does not say: the input resolution of a model of the class; a frame count above
  8; a frame rate; the token cost of an image; whether a model reads a new option list with no
  new training.

## 4. Files

- `qwm/camera.py`: `Camera`, `Shapes`, `DrawList`, `SceneSpec`, `COLOURS`, `render`,
  `render_clip`, `clip_index`, `gather_frames`. It imports torch and numpy only.
- `tests/test_camera.py`: the acceptance criteria of section 10, and the helper
  `deliver_draw(state, spec)`.

The task files of FD2 do not exist yet. So for this build, the draw list of Deliver (section 7.2)
lives in `tests/test_camera.py` as a helper. When `qwm/workshop_tasks/deliver.py` exists, its
`draw` method takes this code, and the tests call the task.

## 5. Interface

```python
KINDS = {"disc": 3, "ring": 4, "box": 4, "box_ring": 5, "segment": 5}  # columns of geom
MIN_LINE_PX = 1.5  # the smallest width of a ring, a box outline, or a segment, in pixels

@dataclass(frozen=True)
class Camera:
    pixels: int                 # H = W. No default (question 4).
    half_view: float            # metres from the world origin to the picture edge
    min_feature_px: float = 2.0
    max_pixels_per_call: int = 2**25

@dataclass(frozen=True)
class Shapes:
    name: str                   # used in error messages, for example "crates"
    kind: str                   # a key of KINDS
    geom: Tensor                # float32 [E, n, KINDS[kind]]
    colour: Tensor              # uint8 [n, 3] or [E, n, 3]
    show: Tensor | None = None  # bool [E, n]; None shows all

DrawList = tuple[Shapes, ...]   # the order is the draw order, bottom first

@dataclass(frozen=True)
class SceneSpec:
    arena_half: float
    crate_radius: float
    bay_tol: float
    pillar_radius: float
    body_radius: float
    body_reach: float
    body_handle: str            # "grip" or "tow"
    walls: tuple[tuple[float, float, float, float], ...]
    gates: tuple[tuple[float, float, float, float], ...]  # empty for Deliver

    @classmethod
    def from_env(cls, env) -> "SceneSpec": ...
    @classmethod
    def from_record(cls, record: dict) -> "SceneSpec": ...

def render(draw: DrawList, cam: Camera) -> Tensor: ...          # uint8 [E, H, W, 3]
def render_clip(draw_fn, frames: dict[str, Tensor], spec: SceneSpec,
                cam: Camera) -> Tensor: ...                       # uint8 [E, T, H, W, 3]
def clip_index(length: Tensor, count: int, every: int, mode: str) -> Tensor: ...  # long [E, count]
def gather_frames(record: dict, frame_keys, scene_keys, rows: Tensor, index: Tensor,
                  device) -> dict[str, Tensor]: ...              # each value [E, T, ...]
```

Columns of `geom`, in metres:

- disc: cx, cy, r.
- ring: cx, cy, r, w. r is the middle line, w is the width.
- box: x0, y0, x1, y1. The sides are along the axes, x0 < x1, y0 < y1.
- box_ring: x0, y0, x1, y1, w. The outline of the box, width w.
- segment: ax, ay, bx, by, hw. hw is the half width.

`SceneSpec.from_env` reads `env.cfg` (arena_half, crate_radius, bay_tol, pillar_radius),
`env.body` (radius, reach, handle), `env.walls`, and `env.gates` when it exists (else empty).
`SceneSpec.from_record` reads the keys that `jev/workshop/record_scenes.py` writes (arena_half,
crate_radius, bay_tol, pillar_radius, body_radius, body_reach, body_handle, walls), and `gates`
when present.

`render_clip` takes `frames`, where each tensor has the leading shape `[E, T]`. It flattens them
to `[E*T]`, calls `draw_fn(state, spec)`, renders, and reshapes to `[E, T, H, W, 3]`. The caller
expands a tensor of the scene (for example `bays`) along T. `gather_frames` does this.

`gather_frames` takes a record as a dict of numpy arrays. For a key of `frame_keys` it takes
`record[k][rows[:, None], index]`. For a key of `scene_keys` it takes `record[k][rows]` and
expands it along T. It converts float64 to float32 and `held` to long.

`clip_index` gives the frame numbers of a clip. `length` is the record `length` `[E]`. Frame
`length[i]` is the last state of scene i, and the record repeats it after the end. So a clip must
use `length`, not the end of the array. The `count`, `every`, and `mode` arguments have no default.

- mode "end": index j = max(length - every * (count - 1 - j), 0), for j = 0 to count - 1.
- mode "spread": with count 1, the index is length. Else index j = round(j * length / (count - 1)).

## 6. Method

1. Pixel centres. For n = `cam.pixels` and h = `cam.half_view`: c_i = (i + 0.5) / n * 2h - h.
   The pixel at row r and column q is at x = c_q, y = -c_r. The pixel size is px = 2h / n.
2. Signed distance d of each pixel centre to each shape, negative inside, shape `[E_c, P]`:
   - disc: |p - c| - r.
   - ring: abs(|p - c| - r) - max(w, MIN_LINE_PX * px) / 2.
   - box: q = |p - centre| - half size; d = |max(q, 0)| + min(max(qx, qy), 0).
   - box_ring: abs(d_box) - max(w, MIN_LINE_PX * px) / 2.
   - segment: the distance from p to the segment ab, minus max(hw, MIN_LINE_PX * px / 2).
3. Coverage: m = clamp(0.5 - d / px, 0, 1), times `show`.
4. The picture starts as `COLOURS["outside"]` in float32 on the scale 0 to 255. For each shape in
   list order, and each index in order: img = img + m * (colour - img).
5. At the end: round, clamp to 0 to 255, change to uint8, and reshape to `[E, n, n, 3]`.
6. Chunks: the scenes go in chunks of max(1, max_pixels_per_call // n**2) rows. A loop over
   chunks is allowed. A loop over single scenes is not.
7. Determinism: use only element-wise operations along the scene axis. Do not use matmul, cdist,
   or a reduction over scenes. Then a scene in a batch gives the same bits as the scene alone.

Memory (calculated): at n = 224 and 2,048 scenes, one float32 `[E, P]` layer is 411 MB, and the
picture `[E, P, 3]` is 1.23 GB. The default chunk at 224 is 668 scenes, so one layer is 134 MB.

## 7. The draw list of a task

### 7.1 Rules for each task

- Draw what a camera on the ceiling sees: the floor, the static parts, the places, the bodies.
- A state with no geometry gets a visible sign (FD9). Section 8 gives the sign of each kit part.
- Order, bottom first: floor; walls; gates; pillars; tracks of movers; places (bays, pads, pot);
  arm or link; rim of a held crate; crates and movers; robot body; nose; timer bars.
- An absent crate (`crate_on` false, FD6) has `show` false. It is not drawn.
- A record of a task holds each state that its picture shows (FD9): for example `gate_closed`,
  `pad_on`, the mover position, the stage, the timer, `crate_on`, and the step.

### 7.2 Deliver (the helper of `tests/test_camera.py`)

The state has `robot` [E, 3], `crates` [E, N, 2], `bays` [E, N, 2], `pillars` [E, M, 2], and
`held` [E]. `crate_on` [E, N] is used when present, else all crates are shown.
Here a = `spec.arena_half` and u = (cos heading, sin heading).

1. floor: box (-a, -a, a, a), colour floor.
2. walls: box, one for each wall of `spec.walls`, colour static.
3. pillars: disc (pillar centre, `pillar_radius`), colour static.
4. bays: ring (bay k, `bay_tol`, w 0.06), colour crate_k.
5. arm: segment, hw 0.04, colour arm. A grip goes from the centre to centre + reach * u and is
   always shown. A tow goes from the hitch (centre - reach * u) to the held crate and is shown
   only when held >= 0.
6. held_rim: ring (crate k, `crate_radius`, w 0.3), colour held_rim, shown where held == k. The
   crate covers the inner half, so a rim of 0.15 m stays visible.
7. crates: disc (crate k, `crate_radius`), colour crate_k, show `crate_on`.
8. body: disc (robot x, y, `body_radius`), colour robot.
9. nose: segment from the centre to centre + 1.9 * body_radius * u, hw 0.05, colour robot.

The tests use half_view = arena_half + 0.25. With more crates than crate colours, the helper
raises `ValueError`.

## 8. Colour table (`COLOURS`)

- outside #2a2a2a: outside the arena. The arena edge has the highest contrast.
- floor #f4f4f4: the floor of the arena.
- static #8a8a8a: walls and pillars. Parts that never move share one neutral grey (as in
  `failure_page.py`).
- crate_0 #257de0, crate_1 #f47230, crate_2 #00b894: crate k is a disc, and bay k is a ring of
  the same hue. The hue pairs a crate with its bay. A ring is a place, and a disc is a body. These
  three passed the palette check of `failure_page.py`.
- robot #191919: body and nose. The darkest colour, for the actor.
- arm #666666: the arm of a grip and the tow link.
- held_rim #191919: the rim of a held crate. The crate keeps its hue, and the rim is the held flag.
- gate #8e5a2b: closed is a filled box, open is a box_ring with w 0.06. A gate looks different
  from a wall, and the outline keeps its place visible when it is open.
- pad #c9a400: off is a ring, on is a filled disc.
- mover #8e44ad: the disc of a mover.
- mover_track #d0d0d0: a segment under the mover along its track.
- stage_0 #c2c2c2, stage_1 #e0b000, stage_2 #2e9e44, stage_3 #7a1f1f: the ring of a pot (for
  example empty, cooking, done, burnt). The Cook design names its stages.
- timer #191919 on timer_back #d0d0d0: a bar. Its length is the share of the time, beside its
  object.
- An absent crate has no colour: `show` is false.

The hues after crate_2 have no palette check (section 14, question 7).

## 9. Failure modes

- A state of another task, with a missing key: the `draw` method raises `ValueError` and names the
  missing keys. The camera does not read states.
- A shape with a wrong kind, a wrong geom width, a wrong dtype, or a different E: `render` raises
  `ValueError` with the shape name and the shapes.
- Tensors on different devices: `ValueError` with the shape name and the devices. The camera
  does not move a tensor.
- A geom value that is not finite: `ValueError` with the shape name and the count of bad values.
  This is one combined check for each call. Without it, NaN gives an undefined uint8.
- A disc narrower than `min_feature_px` pixels: `ValueError` with the shape name, the radius, and
  the pixel size.
- A `Camera` with pixels below 1, or a half_view that is not positive and finite: `ValueError`
  at construction.
- An empty draw list: `ValueError`, because E is not known.
- `clip_index` with count below 1, every below 1, a negative length, or an unknown mode:
  `ValueError`.
- `gather_frames` with a missing record key: `ValueError` with the key names.
- More crates than crate colours: the `draw` method raises `ValueError`.
- A shape outside the view: the picture edge cuts it. No error.

## 10. Acceptance criteria (`tests/test_camera.py`)

1. Known scene. Use 64 px, arena_half 4.5, half_view 4.75, and one crate on a pixel centre near
   the origin. The pixel at the crate centre equals crate_0 exactly. A pixel 2 px outside its edge
   equals floor. Pixel (0, 0) equals outside. A crate at (+2, +2) m is in a row below n/2 and a
   column above n/2.
2. The same draw list rendered twice gives equal bits.
3. In a batch of 8 scenes, picture i equals the picture of scene i alone. A call with
   max_pixels_per_call = n**2 equals one call with no chunks.
4. CPU and GPU agree within 1 level in each channel. Skip this test with no CUDA.
5. Draw order: for a held crate on its bay, the centre pixel has the crate colour.
6. Each kit part changes the picture: gate open against closed at the gate centre; pad on
   against off; each stage value; timer 0.3 against 0.6; a moved mover. A crate with `show` false
   gives the picture with no such crate.
7. A crate move of 0.25 px changes at least one pixel.
8. Record path against live path. Run `WorkshopEnv` (layout door, arena_half 5.0, 2 pillars,
   8 scenes, CPU) for 5 steps with seeded actions. Keep `env.state()` at each step in arrays of
   the record form. `gather_frames` with `render_clip` equals `render` of each state.
9. `clip_index`: length 5, count 3, every 2, "end" gives [1, 3, 5]. Length 1 gives [0, 0, 1].
   Length 10, count 3, "spread" gives [0, 5, 10].
10. Each failure mode of section 9 raises its error, and the message names the shape or the key.

## 11. Storage and time

Storage is calculated for raw frames. The zlib values are an estimate from one measured episode
of 136 frames (one car scene, door layout), scaled to 301 frames. The times were measured on the
CPU with 2 threads, on a prototype (not in the repository), for 256 scenes with one frame each.

| Item | 64 px | 128 px | 224 px |
|---|---|---|---|
| One frame, raw | 12.3 kB | 49.2 kB | 150.5 kB |
| One episode of 301 frames, raw | 3.7 MB | 14.8 MB | 45.3 MB |
| 2,048 episodes, raw | 7.6 GB | 30.2 GB | 92.5 GB |
| 2,048 episodes, zlib (estimate) | 0.18 GB | 1.0 GB | 2.0 GB |
| Render, measured, CPU 2 threads | 0.62 ms/frame | 3.8 ms/frame | 12.9 ms/frame |
| 616,448 frames, CPU (estimate) | 6 min | 39 min | 2.2 h |

The states of 2,048 episodes need 49 B for each frame, or 30 MB raw (calculated). The present
record of the car is 8.8 MB on disk (measured). The prototype passed criteria 2 and 3 on the CPU.

Picture limits at 64 px (door layout, half_view 5.25, px 0.164 m), from the prototype picture:

- A crate is 3.7 px wide, and the robot body is 2.4 px wide.
- The body and the nose join into one blob, so the heading is hard to read.
- The in-bay distance of 0.35 m is 2.1 px.
- At 128 px a crate is 7.3 px wide, and the picture can be read.

## 12. The person and the model: one picture or two

The Deliver pages for the notes stay as they are now. They draw with matplotlib, with numbers on
the crates, a trail of the robot, and a clock. The notes page writes GIFs of 330 by 360 px at 8
fps, with one frame for each 4 steps. So the person does not see the pixels of the model.

If a later page uses the camera, the page scales the frames up by an integer factor, puts the
text outside the picture, and writes the GIF with PIL. The costs:

- about 30 changed lines in `save_animation`;
- no crate numbers and no trail, so the crate identity is shown by hue only;
- a render of about 58 s on the CPU for 60 clips at 224 px (estimate);
- if a page changes during step 2 of `LABELS.md` 10.3, the two persons can get different inputs.

## 13. Options for question 4 (no decision)

What the model sees:

- A. The last frame. This costs the least. It fits models with one image (Jeveration,
  GUI-Decisions). It shows no motion (PlayJev) and no "when" (decision 5). After a time-out the
  last frame shows only the stuck state.
- B. The last K frames (Objev: K = 8). The cost is K times A. The fault can be long before the
  end. A window before the first fault needs the true fault time, and the model must not get it.
- C. K frames spread evenly over the episode. 8 frames over 300 steps give one frame in each
  9.4 s. A one-step event, such as a broken tow link, can fall between two frames.
- D. One picture with trails, as the sheet of `failure_page.py` has. It fits models with one
  image. No source tests it. `render` does not build it. It needs a trail shape from the task.
- E. The full clip. At 1 Hz this is 75 frames, which is more than any input in `LITERATURE.md`.

The resolution: 64, 128, or 224 px. Section 11 gives the cost and the limits of each.

The frame rate: at most 4 Hz, because one step is 0.25 s. The notes page uses 1 Hz, and d3 uses
1 to 2 Hz. Only 4 Hz shows a one-step event.

`clip_index` covers A, B, C, and E with its parameters.

## 14. Open questions for the user

1. Question 4: the resolution, the option (A to E), the window, and the frame rate. The main
   session decided that these are parameters with no default. The values stay open.
2. Does a page use the camera picture, and when? Must the person in the loop of decision 9 see
   the pixels of the model? The main session decided that the Deliver pages for the notes stay as
   they are now. The rest is open.
3. Does the picture show the episode clock or a step bar? Open.
4. At model resolution, is hue alone enough as the crate identity? Open.
5. Does a picture show derived states such as "in bay"? FD9 answers in part: a state with no
   geometry gets a sign. "In bay" has geometry, so this file draws no mark for it. Confirm this.
6. What is the input resolution of the chosen labelling model? `LITERATURE.md` does not give it.
   Open, with question 5 of `LABELS.md` section 9.
7. The hues after crate_2 have no palette check. Who runs the check, and with which tool? Open.
8. Where to store the frames: answered by the main session. The states are stored, and a picture
   is rendered on request.

## 15. State of the build (2026-12-13)

`qwm/camera.py` and `tests/test_camera.py` exist. The ten criteria of section 10 pass: 10 tests on
the CPU, and criterion 4 (CPU against GPU) on the RTX 5090 of the first machine. Measured on the
CPU with 2 threads: 64 scenes at 128 pixels take 145 ms, which is 2.27 ms for each frame.

`camera_view.png` shows two scenes of the car on the layout `door` after 40 scripted steps. The
columns are 64, 128, and 224 pixels, scaled to one size. In the upper row the car tows crate 0,
and the dark rim marks the held crate.

![Two scenes at 64, 128, and 224 pixels](camera_view.png)

Corrections and choices of the build:

- Section 11 gives the robot body as 2.4 pixels wide at 64 pixels. The calculation gives 3.05.
- A disc is "too small" when its diameter is below `min_feature_px` pixels. Only shown discs are
  checked.
- The code also raises `ValueError` for four cases that section 9 does not name: frames of
  `render_clip` that are empty or have different leading shapes, a `length` of `clip_index` that
  is not an integer type, an unknown handle, and a record with missing keys.
- `state()` of the world gives `walls` with no scene axis. A caller must not pass it as a frame.
- Known limit: at 64 pixels the ramp of one pixel at the arena edge looks like a grey frame.
- Known limit: the draw list of Deliver takes the cosine and the sine of the heading on the
  batch. On another CPU these can differ in the last bit, so criterion 8 can fail there.
