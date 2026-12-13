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

## 4. Scores

For each question and setting: the count; the accuracy; the share of the most common true answer
(the accuracy of a constant guess); the expected calibration error (ECE); the mean probability of
the true answer. The pick of a noul is yes when `noul >= 0.5`. The confidence of the pick is the
probability of the pick: `max(p, 1 - p)` for a noul, `probabilities[choice]` for a choice. The
vendor field `confidence` comes from the spread of the probabilities and is not a probability of
being right. The probe keeps it in the raw file but does not score it. ECE uses 10 bins of equal
width on [0, 1]: the sum over bins of (bin count / count) times |accuracy - mean confidence|.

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

In `--out`, for each setting `f{frames}_{mode}_e{every}_p{pixels}`:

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
- The model does not read the small marks. For "holds a crate" (a dark rim of 0.15 m), for the
  count of crates in their bays, for "each crate in its bay", and for "moved", it is at or below
  the majority rule in each setting.
- A larger picture helps the small marks: "holds a crate" goes from 0.50 to 0.60 to 0.725 with
  280, 560, and 1,120 pixels, and the count from 0.175 to 0.30 to 0.525. More frames at 280
  pixels do not help.
- A picture of 280 pixels costs about 295 input tokens, of 560 pixels about 900, and of 1,120
  pixels about 3,300. A call with 4 frames of 560 pixels costs $0.00018. The time for a call is
  0.15 to 0.22 s.

Limits of this test: 40 clips, one body, one task, one wording of each question, and a model that
saw no picture of this world before.

Not tried yet, each cheap to test: a crop round the robot at full size (the advice of the vendor
page for detail), marks that a model can read (a larger sign for a held crate, a filled ring for
a crate in its bay), example pictures as the criteria of an option, and questions about places
and paths, which is what a failure label mostly needs.
