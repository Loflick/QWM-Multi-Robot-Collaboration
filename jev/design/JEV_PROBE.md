# JEV_PROBE: can the hosted Jev model read our simulator pictures?

## 1. Purpose

The labelling plan (`jev/LABELS.md`) needs a model that reads the camera pictures of
`qwm/camera.py`. This probe asks the hosted Jev model of TypeSafe questions whose answer the
record of a Deliver run already holds. It measures accuracy, calibration, tokens, cost, and
latency before we build on the model. The tool is `jev/workshop/jev_probe.py`.

## 2. Request shape, with the page that says each part

The documentation was read on 2026-12-13. The JSON form with base64 needs only the standard library.

| Part | Value | Page |
|---|---|---|
| Endpoint | `POST https://api.typesafe.ai/v1/systemone` | api/system-one |
| Key | header `Authorization: Bearer <key>` | api/system-one |
| Images on | header `TypeSafe-Danger-Zone-Images: true` | images, api/system-one |
| Model | `"model": "jev-1.14.0"`; the response field `model` names the model that answered | models |
| Questions | `"questions": {id: {...}}`; the model does not see the id | primitives/choice, primitives/noul |
| Yes or no | `{"type": "noul", "instructions": str, "criteria": {"true": str, "false": str}}`; answer `{"noul": p_yes}`, no `confidence` | primitives/noul |
| Choice | `{"type": "choice", "instructions": str, "criteria": {option: description}}`; answer `choice`, `probabilities`, `confidence` | primitives/choice |
| Images | `"assets": {ref: {"type": "image", "format": "png", "data_base64": str}}`; the API puts the image where `ref` occurs | images, api/system-one |
| Tokens | `usage.input_tokens` (billed, images included), `usage.output_tokens` (free) | api/system-one, models |
| Price | $0.042 for one million input tokens | models |
| Limits | each side 280 to 1568 px; body at most 32 MiB; 64k tokens for each request | images, models |
| Errors | 429 and 529: retry after a wait. 400, 401, 413, 415, 422: fix the request | api/errors |

Parts that the documentation leaves open. Each one is in one function of the tool.

- O1. The shape of `state`. The API has no field for frames. The images page shows
  `{"seconds_ago": 2, "frame": "<ref>"}` only as an example that its author chose. The probe
  sends `{"description": ..., "frames": [{"seconds_ago": s, "frame": ref}, ...]}`, oldest first.
  Function: `build_request`.
- O2. The form of `ref`. The page says "an opaque placeholder, typically a UUID". The probe
  makes a UUID from the hash of the frame number and the PNG bytes. Function: `encode_assets`.
- O3. The number of tokens for one image. No page gives it, so no cost is known before the first
  call. The cost guard uses the tokens that each response reports. Function: `call_cost`.
- O4. The body of an error. No page gives a schema. The probe prints the first 500 characters.
- O5. No page names a `Retry-After` header. The wait grows: `retry_wait * 2**attempt`.
- O6. Option keys of a Choice. The probe uses the keys `"0"` to `"3"` and `"left"`, `"right"`.
  No page says that a digit key is valid. A 422 on the first call points here.
- O7. `urllib` sends the header name as `Typesafe-danger-zone-images`. HTTP header names are
  not case-sensitive, so this is correct. If the first call with images gives a 400 about images,
  check this first. Function: `headers`.

## 3. Questions

All true answers come from the record at the last frame of the clip. In both modes of
`clip_index`, the last frame of a clip is frame `length`, the end of the scene.

| Id | Type | Question | True answer |
|---|---|---|---|
| holding | noul | Does the robot hold a crate? | `held >= 0` |
| room | choice left, right | Which room holds the robot, left or right of the wall? | robot x below the mean x of the walls. The camera puts world x to the right of the picture (CAMERA.md section 6) |
| in_bays | choice 0 to N | How many crates are inside the ring of their colour? | count of `|crate - bay| < bay_tol` (`Deliver.in_bay`) |
| all_delivered | noul | Did the scene end with each crate in its bay? | each crate in its bay. This is not `success`: success also needs `held < 0` |
| moved | noul | Did the robot move more than 0.5 m from the first to the last frame? | distance of robot x, y. Only with more than one frame |

The question `room` is left out when the record has no wall. Each instruction starts with the
same legend: the robot is the dark disc with a nose line; a crate is a coloured disc; a bay is a
ring of the same colour; a held crate has a dark rim; a grey bar is a wall.

### 3.1 Follow-up: views, marks, and questions about places and paths

The first results (below) show that the model reads the room and not the small marks. The
follow-up tests two repairs. Each flag keeps its first value as the default.

| Flag | Values | Meaning |
|---|---|---|
| `--view` | `full`, `crop` | `crop` shows a square of `--crop-m` metres (3.5) round the robot of each frame, at `--pixels`. The tool draws a larger picture and cuts the window from it |
| `--marks` | `plain`, `loud` | `loud` draws a held crate with a rim of 0.4 m, not 0.15 m, and a dark square frame round a bay whose crate is inside |
| `--cut` | `end`, `half` | `half` ends the clip at half of the scene. At the end of a scene the robot holds a crate in 12 of 100 clips; at half it holds one more often |
| `--set` | `marks`, `places`, `failure` | `marks` is the table above. `places` is the table below. `failure` asks for the failure label of a failed scene (section "The label round"); it takes the failed scenes only and refuses `--view crop`, `--cut half`, and `--marks loud` |
| `--trail` | off, on | Draws the path of the robot since frame 0 as a purple line, with a purple ring at its start. The two path questions then ask about the drawn path, and one frame is enough for them |
| `--service` | `typesafe`, `gemini` | The hosted model that gets the request. `typesafe` is the Jev model, with the key in `TYPESAFE_API_KEY`. `gemini` is `gemini-decision-2` through the Decisions API of Google, with the key in `GEMINI_API_KEY` (section "The label round with `gemini-decision-2`"). Use one output folder for one service. `--resolution` sets the resolution of each image block and is for `gemini` only |

The square frame of `--marks loud` uses the rule of the true answer (`Deliver.in_bay`). So the
count of crates in bays becomes a count of frames: this tests if the model reads a status sign,
not if it judges the place of a crate. With `--view crop` the set `marks` keeps only `holding`,
and with `--cut half` it leaves out `all_delivered`, which asks how the scene ends.

The set `places`. A clip does not get a question whose value is near its limit; the last column
gives the band that is left out.

| Id | Type | Question | True answer | Left out |
|---|---|---|---|---|
| at_wall | noul | Does the dark disc of the robot touch a wall, a pillar, or the edge of the floor? | the clearance of the body is below 0.1 m | clearance from 0.1 m to 0.4 m |
| crate_room_blue, _orange, _green | choice left, right | Which room holds this crate? | crate x below the wall line | the crate is nearer than 0.6 m to the wall line |
| nearest | choice of the crate colours | Which crate is nearest to the robot? | the least distance | the two nearest differ by less than 0.5 m |
| half | choice upper, lower | Is the robot in the upper or the lower half of the picture? | robot y above 0 | robot y within 0.3 m of 0 |
| crossed | noul | Is the robot in a different room in the last frame than in the first frame? | the side of the wall line changes | the robot is nearer than 0.3 m to the wall line in one of the two frames |
| far_move | noul | Did the robot move more than 2 m between the first and the last frame? | distance of robot x, y | distance from 1.5 m to 2.5 m |

`crossed` and `far_move` need more than one frame, or `--trail`. With `--trail` their true answer
compares the last frame with frame 0, which is also the first frame of `--mode spread`. So a run
with 1 frame and the trail has the same true answers as a run with spread frames on the same
clips. With `--view crop` the set keeps only `at_wall`.

## 4. Scores

For each question and setting: the count; the accuracy; the share of the most common true answer
(the accuracy of a constant guess); the expected calibration error (ECE); the mean probability of
the true answer. The pick of a noul is yes when `noul >= 0.5`. The confidence of the pick is the
probability of the pick: `max(p, 1 - p)` for a noul, `probabilities[choice]` for a choice. The
vendor field `confidence` comes from the spread of the probabilities and is not a probability of
being right. The probe keeps it in the raw file but does not score it. ECE uses 10 bins of equal
width on [0, 1]: the sum over bins of (bin count / count) times |accuracy - mean confidence|.

The balanced accuracy is the mean, over the true answers, of the accuracy on the clips with that
answer. A constant guess gives 1 / (number of answers), also when one answer is frequent. Use it,
not the accuracy against the majority share, when one answer is rare: the first reading of the
first results did not, and it was too hard on `holding` and `moved`.

## 5. Failure modes

| Failure | What the tool does |
|---|---|
| No `--send`, or no `TYPESAFE_API_KEY` | Sends nothing. Prints what it would send and what to add. Exit 2 |
| `--pixels` below 280 or above 1568 | Refuses before it draws. Exit 2 |
| 429, 529, or a timeout | Waits, then tries again, at most 5 times. Then it stops. The clip has no file |
| Another 4xx or 5xx, or no connection | Stops. The message names the status, the body, and what to check. Exit 1 |
| A 200 with a body that is not JSON, or an answer that is missing | Saves the file (the call is paid). The report counts it as a bad answer |
| `--max-calls` reached (each attempt counts) | Stops before the next attempt. Exit 3 |
| `--max-usd` reached | Stops when the spend of all files in `--out` plus the largest call so far would pass it. Exit 3 |
| A crash while it writes a file | Each file goes to a temporary name first, then `os.replace`. Resume never sees half a file |
| The key in an output | The key goes only into the header. Each write refuses text that holds the key |
| A machine path or name in a request | The request holds only fixed text, numbers, and PNG bytes. The PNG has no text chunk |

## 6. Outputs

In `--out`, for each setting `f{frames}_{mode}_e{every}_p{pixels}`, with `_crop{m}`, `_half`, `_loud`, and `_places` added for a value that is not the default:

- `<setting>/clip<scene>.json`: the setting, the scene, the success flag, the frame numbers, the
  true answers, the request with `sha256:<hex>` in place of each image, the raw response, the
  HTTP status, the latency, and the attempts. Resume skips a clip that has this file.
- `dry_run/<setting>/clip<scene>.request.json` and `clip<scene>_f<k>.png`: first 3 clips only.
- `report.json`: the scores of all clip files in `--out`. The screen shows a short table.

## 7. How the user runs it

Prefix for each command:
`CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python jev/workshop/jev_probe.py --record <deliver record npz> --out runs/jev_probe`

1. Look at the pictures and one request: add `--clips 6 --frames 4 --dry-run`.
2. Send a first small set: `export TYPESAFE_API_KEY=...`, then add `--clips 6 --frames 1 --send --max-calls 10`.
   A 422 here points to O1, O2, or O6.
3. The full run: add `--clips 40 --frames 1 --send`, then `--frames 4`, then `--frames 8`.
   The default guards are 250 attempts and $2.00.
4. The scores again, with no call: add `--report-only`.
5. The follow-up, each with `--clips 100 --pixels 560 --send`: `--frames 1` with `--marks loud`,
   `--cut half`, `--view crop`, or `--set places`; and `--frames 4 --mode spread --set places`.
6. The trail, not sent yet: `--clips 100 --pixels 560 --frames 1 --set places --trail --send`.
   Compare it with `--frames 4 --mode spread --set places` on the same clips.

The tool runs on the CPU. It sends one request for each clip with all its questions.

## A dry run sample (2026-12-13)

The folder `jev_probe_sample/` holds what one request of a dry run holds: nothing was sent. The
clip is scene 127 of the development scenes of the Deliver baseline of `reach`, a failed scene,
with 4 frames at 280 pixels, 10 steps (2.5 s) apart, the last frame last.

| 7.5 s ago | 5.0 s ago | 2.5 s ago | now |
|---|---|---|---|
| ![frame 0](jev_probe_sample/clip00127_f0.png) | ![frame 1](jev_probe_sample/clip00127_f1.png) | ![frame 2](jev_probe_sample/clip00127_f2.png) | ![frame 3](jev_probe_sample/clip00127_f3.png) |

`jev_probe_sample/clip00127.request.json` is the request with the hash of each picture in the
place of its bytes, and with the true answers of the simulator: the robot holds no crate, it is in
the right room, 0 crates are in their bays, the scene did not end with each crate in its bay, and
the robot moved. A request holds the model name, the time stamps of the frames, the text of the
questions, and the pictures. It holds no path and no name of a machine or a person.

## First results with the real service (2026-12-13)

Munish gave the key and chose the hosted Jev model (`LABELS.md` decision 36). The first request
was accepted with status 200, so the request shape of this file is right. The model that
answered is `jev-1.14.0`.

The test: 40 clips of the development scenes of the Deliver baseline of `reach` (20 solved, 20
failed), each with the questions of this file, in six settings. 240 calls in all, $0.027.

"Majority" is the accuracy of the rule "always give the most frequent answer". An accuracy at or
below it shows no skill.

| Frames | Pixels | Room (majority 0.60) | Holds a crate (0.875) | Crates in bays, 4 options (0.50) | Each crate in its bay (0.50) | Moved (0.90) | Input tokens for a call | Time, median |
|---|---|---|---|---|---|---|---|---|
| 1 | 280 | 0.975 | 0.500 | 0.175 | 0.600 | | 1,062 | 0.15 s |
| 4 | 280 | 1.000 | 0.650 | 0.150 | 0.500 | 0.700 | 1,947 | 0.17 s |
| 8 | 280 | 0.950 | 0.525 | 0.175 | 0.600 | 0.850 | 2,963 | 0.18 s |
| 1 | 560 | 1.000 | 0.600 | 0.300 | 0.575 | | 1,662 | 0.16 s |
| 1 | 1,120 | 1.000 | 0.725 | 0.525 | 0.600 | | 4,063 | 0.18 s |
| 4 | 560 | 1.000 | 0.825 | 0.325 | 0.675 | 0.725 | 4,348 | 0.19 s |

What the numbers show, for this model as it comes and this picture:

- The model reads the coarse place: the room of the robot is right in 0.95 to 1.00 of the clips,
  and its probability is honest there (calibration error 0.03 to 0.12).
- The model does not read the small marks well. For "holds a crate" (a dark rim of 0.15 m), for the
  count of crates in their bays, for "each crate in its bay", and for "moved", its accuracy is at
  or below the majority rule in each setting.
- Correction after the follow-up: the line above is too hard on "holds a crate" and "moved". The
  true answer "no" is frequent for both, and the model says "yes" too often, so the accuracy is
  low. The balanced accuracy (section 4; 0.50 is a constant guess) is 0.63 to 0.90 for "holds a
  crate", with only 5 clips where the robot holds one, and 0.83 to 0.92 for "moved". For the count
  of crates in bays it is 0.26 to 0.31 at 280 pixels (a guess is 0.25) and 0.64 at 1,120 pixels.
- A larger picture helps the small marks: "holds a crate" goes from 0.50 to 0.60 to 0.725 with
  280, 560, and 1,120 pixels, and the count from 0.175 to 0.30 to 0.525. More frames at 280
  pixels do not help.
- A picture of 280 pixels costs about 295 input tokens, of 560 pixels about 900, and of 1,120
  pixels about 3,300. A call with 4 frames of 560 pixels costs $0.00018. The time for a call is
  0.15 to 0.22 s.

Limits of this test: 40 clips, one body, one task, one wording of each question, and a model that
saw no picture of this world before.

The follow-up below tests a crop round the robot, larger marks, and questions about places and
paths. Not tried yet: example pictures as the criteria of an option.

## Follow-up results (2026-12-13)

Munish ordered the follow-up ("Run the cheap follow ups."). The flags and the questions are in
section 3.1. The clips: 100 development scenes of the Deliver baseline of `reach`, 50 solved and
50 failed; the 40 clips of the first results are among them. Model `jev-1.14.0`. 1,081 calls,
$0.092. One wording of each question; nothing was tuned on these clips.

The four pictures of one clip (scene 50, the robot holds the green crate, 560 pixels):

| Full view, plain | Full view, loud | Crop, plain | Crop, loud |
|---|---|---|---|
| ![full plain](jev_probe_sample/follow_full_plain.png) | ![full loud](jev_probe_sample/follow_full_loud.png) | ![crop plain](jev_probe_sample/follow_crop_plain.png) | ![crop loud](jev_probe_sample/follow_crop_loud.png) |

"Balanced" is the balanced accuracy of section 4. "AUC" is the chance that a clip with one true
answer gets a higher probability of it than a clip with the other answer; 0.50 is no skill and it
does not depend on the cut at 0.5. With 100 clips, a value of 0.90 has a standard error of 0.03.

### Places in one frame (plain picture, full view, 1 frame)

| Question | Clips | 560 pixels: accuracy | Balanced | AUC | 280 pixels: accuracy | Balanced |
|---|---|---|---|---|---|---|
| Room of the robot (`room`, set `marks`) | 100 | 0.980 | 0.983 | 0.999 | | |
| Room of the blue crate | 100 | 1.000 | 1.000 | 1.000 | 0.990 | 0.990 |
| Room of the orange crate | 99 | 1.000 | 1.000 | 1.000 | 0.980 | 0.980 |
| Room of the green crate | 98 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Nearest crate, 3 options | 77 | 0.987 | 0.988 | | 0.974 | 0.974 |
| Upper or lower half | 92 | 0.978 | 0.978 | 0.998 | 0.913 | 0.905 |
| The robot touches a wall, a pillar, or the edge (11 yes) | 81 | 0.951 | 0.856 | 0.988 | 0.877 | 0.737 |

### Paths (plain picture, full view, frames spread over the scene)

| Setting | In another room than at the start: balanced | AUC | Moved more than 2 m: balanced | AUC | Upper or lower half in the last frame: accuracy |
|---|---|---|---|---|---|
| 1 frame, 560 pixels | | | | | 0.978 |
| 4 frames, 560 pixels | 0.773 | 0.838 | 0.941 | 0.985 | 0.880 |
| 8 frames, 280 pixels | 0.581 | 0.750 | 0.857 | 0.956 | 0.804 |

### Marks (1 frame, 560 pixels)

Each cell: accuracy / balanced / AUC.

| Question | Clip ends at | View | Plain marks | Loud marks |
|---|---|---|---|---|
| Holds a crate (12 yes of 100) | end | full | 0.500 / 0.716 / 0.994 | 0.360 / 0.456 / 0.363 |
| Holds a crate (57 yes of 100) | half | full | 0.870 / 0.860 / 0.966 | 0.500 / 0.510 / 0.529 |
| Holds a crate (57 yes of 100) | half | crop of 3.5 m | 0.840 / 0.854 / 0.946 | 0.480 / 0.507 / 0.646 |
| Crates in bays, 4 options | end | full | 0.310 / 0.403 | 0.960 / 0.941 |
| Crates in bays (the answers 0, 1, 2 occur) | half | full | 0.580 / 0.595 | 0.890 / 0.896 |
| Each crate in its bay | end | full | 0.650 / 0.650 / 0.959 | 0.960 / 0.960 / 0.991 |
| Room of the robot | end | full | 0.980 / 0.983 / 0.999 | 0.980 / 0.983 / 0.992 |
| Room of the robot | half | full | 0.920 / 0.919 / 0.971 | 0.880 / 0.878 / 0.959 |

The cut at 0.5 against a cut fitted on the other clips (leave one clip out, fit the cut on the
rest, then judge that clip), balanced accuracy, plain marks: "holds a crate" at the end 0.716
against 0.924, and at half 0.860 against 0.895; "each crate in its bay" 0.650 against 0.900; "the
robot touches a wall" 0.856 against 0.940; "in another room than at the start" 0.773 against
0.678.

### What the follow-up shows

- The model reads places in one frame of the plain picture: the room of the robot and of each
  crate, the nearest crate, and the half of the floor are right in 0.98 to 1.00 of the clips at
  560 pixels. 280 pixels lose a little.
- The model reads a status sign that has its own shape. With the square frame round a full bay,
  the count of crates in bays goes from 0.31 to 0.96, and no clip gets worse. This frame comes
  from the rule of the simulator, so it shows that the model reads a sign, not that it judges if
  a crate is in its bay. Without the frame, a crate in its bay is a disc of 0.30 m that overlaps a
  ring of 0.35 m, and the model does not judge it.
- The loud rim of a held crate makes "holds a crate" worse: AUC 0.95 to 0.99 with the plain rim
  and 0.36 to 0.65 with the loud rim. A possible cause, not tested: the loud rim is a dark disc
  larger than the robot, and the legend calls the robot "the dark disc". A new mark must not look
  like another object of the legend.
- For a yes or no question about a mark, the order of the probabilities is good and the cut at 0.5
  is not. The model says "yes" in 62 of 100 clips when the robot holds a crate in 12. A cut for
  each question, fitted on development clips, repairs most of it. This belongs to question 14 of
  `LABELS.md` section 9 (the probability threshold).
- The crop round the robot does not help at 560 pixels: 0.854 against 0.860 for "holds a crate"
  and no gain for "touches a wall".
- The weak part is time. "In another room than at the start" has a balanced accuracy of 0.77
  with 4 frames and 0.58 with 8 frames, and a fitted cut does not repair it. A question about the
  last frame also gets worse when the request holds more frames: the half of the floor goes from
  0.978 to 0.880 to 0.804. "Moved more than 2 m" is good (AUC 0.99 with 4 frames).

Limits: one body, one task, 100 clips, one wording of each question, the answers "yes" of two
questions are few (12 and 11 clips), and no failure label was asked. A failure label is about
what happens over time, which is the weak part. The test of a label as a Choice over the label
list needs the list (`LABELS.md` step 3). A path fact can also come from place facts of single
frames and a written rule; this was not tested as such.

### Built and not scored: the trail

The model reads one frame well and compares frames badly. The trail puts the time into one frame:
the path of the robot is a line in the picture, so "in another room than at the start" becomes a
question about two places. The flag `--trail` draws it (section 3.1); the picture below is scene
50 again. No request with a trail was sent on 2026-12-13. Munish decided that this test waits for
the label list and runs in one round with the label question (`LABELS.md` decision 38). The round
ran on 2026-12-14: the section "The label round" holds the result.

![trail](jev_probe_sample/follow_trail.png)

Two faults of the tool that the follow-up found, both repaired and tested: a clip in which no
question has a clear answer gave a request with no question, which the API refuses with 422; and
the report had no score for a question with a rare answer.

## The label round (2026-12-14)

Decision 38 of `LABELS.md`: one round scores the failure label and the trail picture. The label
list is the draft of `LABELS.md` section 11.3 (`stuck`, `knocks_out`, `fumbles`, none of these).
It is a draft of Claude from the notes of Logan, and it is not frozen. A change of the list needs
a new round; a change of a written test does not, because the scores are computed again from the
saved answers.

### What was sent

- The clips: each failed development scene of the five bodies of the Deliver baseline, 250 clips
  (`omni` 25, `diff` 25, `car` 46, `reach` 88, `fork` 66). The model is `jev-1.14.0` as it comes.
- Three views of each clip at 560 pixels: 4 frames spread over the attempt, 8 frames spread over
  the attempt, and the last frame with the trail.
- Four questions in each request (`--set failure`). One Choice "What went wrong first?" over the
  four entries of the list, with the definition of each label as its criterion. One yes or no
  question for each of the three labels: "Did this happen in the attempt?".
- The true answers come from the draft tests of `jev/workshop/deliver_labels.py`. The Choice is
  right when it names the label with the earliest fault.
- Two sends of 750 requests. The first send used an earlier wording of `knocks_out` ("is outside
  the ring again"). The tables hold the second send, with the wording of the list ("is outside
  its ring at the end"). The first send differs by at most 0.08 in a value of the tables. The
  largest difference is `knocks_out`: its AUC with 8 frames is 0.825 with the first wording and
  0.755 with the second, against the same true answers. So the wording of a criterion matters.
- For the path questions: the set `places` with the trail on the 100 clips of `reach` of the
  follow-up (100 requests).
- Cost: $0.154 for each send of 750 requests, and $0.011 for the 100 requests with the trail.

### The label as a Choice

The true label is `stuck` in 137 clips, `knocks_out` in 40, `fumbles` in 31, and none in 42. A
guess of `stuck` for each clip is right in 0.548. A constant guess has a balanced accuracy of 0.25.

| View | Accuracy | Balanced accuracy (95 percent interval) | The Choice is "none" |
|---|---|---|---|
| 8 frames | 0.484 | 0.443 (0.383 to 0.509) | 1 clip |
| 4 frames | 0.408 | 0.357 (0.308 to 0.410) | 5 clips |
| 1 frame with the trail | 0.344 | 0.359 (0.298 to 0.420) | 96 clips |

The Choice with 8 frames against the true label (rows are the truth):

| Truth | `stuck` | `knocks_out` | `fumbles` | none | Clips |
|---|---|---|---|---|---|
| `stuck` | 78 | 37 | 22 | 0 | 137 |
| `knocks_out` | 6 | 24 | 10 | 0 | 40 |
| `fumbles` | 1 | 12 | 18 | 0 | 31 |
| none | 2 | 20 | 19 | 1 | 42 |

### Each label as a yes or no question

142 clips have `stuck`, 57 have `knocks_out`, and 59 have `fumbles` (a clip can have more than
one). Each cell: the balanced accuracy at the cut 0.5, then the AUC.

| Label | 8 frames | 4 frames | 1 frame with the trail |
|---|---|---|---|
| `stuck` | 0.757 / 0.873 | 0.712 / 0.803 | 0.539 / 0.634 |
| `knocks_out` | 0.691 / 0.755 | 0.677 / 0.727 | 0.598 / 0.715 |
| `fumbles` | 0.603 / 0.677 | 0.597 / 0.612 | 0.544 / 0.689 |

The 95 percent intervals of the AUC with 8 frames: `stuck` 0.829 to 0.912, `knocks_out` 0.685 to
0.819, `fumbles` 0.596 to 0.759. With a cut fitted on the other clips (leave one clip out), the
balanced accuracy with 8 frames is 0.812 for `stuck`, 0.680 for `knocks_out`, and 0.560 for
`fumbles`. With 8 frames, the label with the highest yes probability is a label of the scene in
0.736 of the 208 clips that have a label; a guess of `stuck` for each clip gives 0.683.

### The trail and the path questions

The 100 clips of `reach` of the follow-up, 560 pixels. Each cell: the balanced accuracy at the cut
0.5, the AUC, and the balanced accuracy with a fitted cut.

| Question | 4 frames | 1 frame with the trail |
|---|---|---|
| In another room than at the start (49 yes of 96) | 0.773 / 0.838 / 0.678 | 0.652 / 0.856 / 0.791 |
| More than 2 m from the start (73 yes of 84) | 0.941 / 0.985 / 0.900 | 0.818 / 0.950 / 0.843 |

With the trail the model says "another room" in 19 of 96 clips when 49 are yes. The facts of the
last frame keep their single frame values with the trail: the half of the floor 0.978 (0.880 with
4 frames), the nearest crate 0.961, "touches a wall" 0.919 balanced and 0.981 AUC.

### What the round shows

- The model as it comes does not give the failure label as a Choice. With 8 frames it is right
  in 0.484 of the clips, and a guess of `stuck` for each clip is right in 0.548.
- The model does not use "none of these" with frames: 1 clip of 250 with 8 frames, when 42 clips
  have no label. This fits the warning of the maker for such an option (`LABELS.md` section 10.7).
- One yes or no question for each label is better than the Choice. `stuck` is the label that the
  model sees: AUC 0.87 with 8 frames. `knocks_out` (0.76) and `fumbles` (0.68) are weak.
- More frames help the label: 8 frames are better than 4 for each label. In the follow-up, more
  frames made a question about the last frame worse. So the label needs the frames, and a fact of
  one moment needs one frame.
- The trail does not replace the frames. It is the worst view for `stuck` (AUC 0.63), and for the
  path questions it is not better than 4 frames at the cut 0.5.

Limits: the list is a draft from the notes of one person; the true answers come from draft tests
whose numbers were set on 60 of these clips; one wording of each question; one task; the frames
are spread evenly and are not chosen near the fault; the order of the options was not changed
(the maker says that the first option gets more weight).

Not tested: the label from facts of single frames and a written rule. The model reads "the robot
touches a wall, a pillar, or the edge" in one frame with an AUC of 0.98 to 0.99 (follow-up), and
the test of `stuck` is a count of such contacts over time.

## The label round with `gemini-decision-2` (2026-12-16)

Decision 40 of `LABELS.md`: Munish gave a key for the model `gemini-decision-2` of Google and
asked for a test "in place of Jev". This section holds that test: the label round of 2026-12-14
again, with the same clips, the same questions, and the same scores. The label list is still the
draft of `LABELS.md` section 11.3.

### The model and its API

Agents read the pages of the maker on 2026-12-15. A quotation is from those pages.

- `gemini-decision-2` is a decision model for the Decisions API of Google, released on 2026-12-15.
  It answers yes or no (`noul`), choice, and score questions about text, images, video, audio, and
  PDF input. It returns a probability for each answer and no written text. So it is a model of the
  same class as the Jev model.
- The address is `POST https://generativelanguage.googleapis.com/v1beta/decisions`, with the key
  in the header `x-goog-api-key`. The maker says: "This API is in Beta."
- A request holds `model`, `input` (a list of text, image, and video blocks), and `questions` (a
  map from a key to a question with `type`, `instructions`, and `criteria`). An image block holds
  the picture as base64 text, its type, and an optional `resolution`.
- Limits: 262,144 tokens for one request, 1 to 1,000 questions, 2 to 255 options of a choice.
- Cost: $0.10 for a million input tokens on the paid tier, and no output tokens. A tier at no cost
  exists. For that tier the pricing table says "Yes" in the row "Used to improve our products", and
  "No" for the paid tier. The tier of the key of this test is not known here.
- The options of a choice: "Before evaluation, the API sorts option keys alphabetically in UTF-8
  byte order." And: "Choice questions always distribute probability across your options, even when
  none fits." The maker advises against a key such as "none_of_the_above".
- Not read: the rate limits, the terms on the use of the answers, and the retirement of a version.

### What was sent

- The same 250 clips at 560 pixels and the same three views as on 2026-12-14: 4 frames, 8 frames,
  and the last frame with the trail. One more view: 16 frames spread over the attempt. The Jev
  model did not get the view with 16 frames.
- The same four questions with the same words and criteria (`--set failure`).
- The request differs in its form. Each frame is an image block, and a text line stands before it
  ("Frame 3 of 4, 25 seconds ago:") in place of the time field of the Jev request. The criteria of
  a yes or no question have the names `true_description` and `false_description`. The API sorts
  the options, so their order is `fumbles`, `knocks_out`, `none`, `stuck`; the Jev model got
  `stuck` first.
- `jev_probe.py --service gemini` builds and sends the request. `failure_score.py` computes each
  number of both rounds; with two rounds it gives the paired differences.
- 1,000 requests, and none was refused. Two requests needed a second try. One picture of 560
  pixels costs 1,089 tokens at the default resolution. The three views of 2026-12-14 cost 4.33
  million tokens ($0.43 at the price of the paid tier), and the view with 16 frames costs 4.66
  million tokens ($0.47). The median time of a request is 0.88 s, and 1.38 s with 16 frames.

### The label as a Choice

The true label is `stuck` in 137 clips, `knocks_out` in 40, `fumbles` in 31, and none in 42. A
guess of `stuck` for each clip is right in 0.548.

| View | Accuracy | Accuracy of Jev | Balanced accuracy (95 percent interval) | Balanced accuracy of Jev | The Choice is "none" |
|---|---|---|---|---|---|
| 16 frames | 0.640 | not sent | 0.443 (0.384 to 0.510) | not sent | 14 clips, 11 of them with no label |
| 8 frames | 0.640 | 0.484 | 0.482 (0.418 to 0.552) | 0.443 | 27 clips, 14 of them with no label |
| 4 frames | 0.568 | 0.408 | 0.439 (0.378 to 0.504) | 0.357 | 73 clips, 23 of them with no label |
| 1 frame with the trail | 0.316 | 0.344 | 0.335 (0.297 to 0.372) | 0.359 | 39 clips, 4 of them with no label |

The Choice with 8 frames against the true label (rows are the truth):

| Truth | `stuck` | `knocks_out` | `fumbles` | none | Clips |
|---|---|---|---|---|---|
| `stuck` | 121 | 2 | 11 | 3 | 137 |
| `knocks_out` | 6 | 13 | 15 | 6 | 40 |
| `fumbles` | 12 | 3 | 12 | 4 | 31 |
| none | 5 | 9 | 14 | 14 | 42 |

### Each label as a yes or no question

Each cell: the balanced accuracy at the cut 0.5, then the AUC.

| Label | 16 frames | 8 frames | 4 frames | 1 frame with the trail | Jev, 8 frames |
|---|---|---|---|---|---|
| `stuck` | 0.862 / 0.952 | 0.836 / 0.934 | 0.746 / 0.851 | 0.620 / 0.687 | 0.757 / 0.873 |
| `knocks_out` | 0.744 / 0.850 | 0.782 / 0.862 | 0.745 / 0.835 | 0.540 / 0.734 | 0.691 / 0.755 |
| `fumbles` | 0.683 / 0.742 | 0.644 / 0.711 | 0.529 / 0.577 | 0.682 / 0.751 | 0.603 / 0.677 |

The 95 percent intervals of the AUC with 8 frames: `stuck` 0.902 to 0.959, `knocks_out` 0.811 to
0.908, `fumbles` 0.637 to 0.782. With a cut fitted on the other clips, the balanced accuracy with
8 frames is 0.829 for `stuck`, 0.792 for `knocks_out`, and 0.476 for `fumbles`; with 16 frames it
is 0.887, 0.793, and 0.689. With 8 frames, the label with the highest yes probability is a label
of the scene in 0.870 of the 208 clips that have a label (Jev 0.736, a guess of `stuck` 0.683).

### The two models on the same clips

The value of `gemini-decision-2` minus the value of the Jev model, with the 95 percent interval
over resamples of the 250 clips.

| Value | 8 frames | 4 frames | 1 frame with the trail |
|---|---|---|---|
| Accuracy of the Choice | +0.156 (+0.084 to +0.232) | +0.160 (+0.092 to +0.224) | -0.028 (-0.108 to +0.052) |
| AUC of `stuck` | +0.061 (+0.033 to +0.090) | +0.048 (+0.012 to +0.085) | +0.053 (-0.008 to +0.114) |
| AUC of `knocks_out` | +0.107 (+0.034 to +0.179) | +0.109 (+0.030 to +0.191) | +0.019 (-0.068 to +0.107) |
| AUC of `fumbles` | +0.035 (-0.036 to +0.106) | -0.035 (-0.110 to +0.049) | +0.062 (-0.016 to +0.141) |

### What this round shows

- With frames, `gemini-decision-2` is better than the Jev model on these clips. The Choice is right
  in 0.16 more of the clips, and the AUC is higher for `stuck` and for `knocks_out`. For `fumbles`
  the two models do not differ clearly.
- The Choice with 8 frames is right in 0.640 of the clips, above the guess of `stuck` (0.548). It
  is still wrong in more than a third of the clips. The errors are in the three small classes: it
  is right in 13 of 40 clips of `knocks_out`, 12 of 31 of `fumbles`, and 14 of 42 with no label.
- The model uses "none": 27 clips with 8 frames, and 14 of them have no label. The Jev model used
  it in 1 clip.
- One yes or no question for each label is the better form here also. `stuck` has an AUC of 0.93
  and `knocks_out` of 0.86. `fumbles` (0.71) is the weak label for both models; the two persons do
  not share a name for it either (`LABELS.md` section 12.3).
- 16 frames give no clear gain over 8 frames. The Choice has the same accuracy, `stuck` and
  `fumbles` rise by 0.02 to 0.03 in the AUC, and `knocks_out` falls by 0.01. The cost is double.
- The trail is the worst view for the label again.

Limits: those of the round of 2026-12-14 (a draft list; true answers from draft tests whose
numbers were set on 60 of these clips; one wording; one task; frames spread evenly). And for the
comparison: the order of the options differs between the two services, and the maker of the Jev
model says that the first option gets more weight, so a part of the difference in the Choice can
come from the order. The form of the request differs. The model came out one day before the test
and its API is in Beta, so it can change. The resolution was the default.

Not tested: video input, the `resolution` setting, a second wording, and the facts of single
frames with a written rule.
