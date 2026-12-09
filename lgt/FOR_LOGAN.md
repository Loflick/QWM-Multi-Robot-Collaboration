# For Logan: two jobs for the RTX 5090 machine

From Munish, 2026-12-09. This file is for Logan and for Logan's Claude Code session.
Give this file to the session as its instruction.

**Update, 2026-12-09, 18:10.** Job A needs commit `60884cd` or later. With an earlier commit,
job A can fail in its first second with `FileExistsError` in a `train_` log. Job C does not
have this fault.

- You have an earlier clone and job A has not started: run `git pull --ff-only origin Munish`
  before step 5.
- Job A shows this failure: stop job A, run the pull, and type the start command of step 5
  again.
- The pull is safe while job C runs. It changes `explore/run_anchor.py`, documents, and result
  files only. The later steps of job C then record the new commit.

The full text is `lgt/NEXT.md` on branch `Munish`. Read sections 1, 4.3, 4.7, and 5 of it
before the first command. If this file and `NEXT.md` differ, `NEXT.md` wins.

## Goal

Run two jobs on the RTX 5090 machine. Send back the result lines.

- **Job C:** the Gaussian anchor with an image encoder from random weights. One job holds both
  camera settings: the gripper with the shared camera, and the gripper with a camera of its own.
- **Job A:** the Gaussian anchor with the frozen backbones of the gate, seed 1.

No full GPU run of job C exists yet. It passed the smoke tests on a CPU, also in a fresh clone.
The first 30 minutes on this machine are the real test (step 3).

## Rules

1. Work in `lgt/` on branch `Munish`, at commit `60884cd` or later.
2. Never push to `main`. Never force-push.
3. Do not edit a file of the repository.
4. Do not change a seed, a threshold, a step count, or a script argument.
5. If a step fails: stop. Do not repair it. Send Munish the last 30 lines of the failed log.
6. Do not run `explore/run_pivot.sh`, `scripts/run_gate.sh`, or `scripts/snapshot_results.sh`
   on this machine.
7. Do not copy a run, a PCA file, or an offline file between the two machines.
8. Never commit a `*.pt` file, a data file, or a log.
9. Type each start command with its parentheses and with `setsid`.

## Step 1. Setup (about 15 minutes)

The machine needs an NVIDIA driver for CUDA 12.8 and the internet.

```
git clone https://github.com/Loflick/QWM-Multi-Robot-Collaboration.git
cd QWM-Multi-Robot-Collaboration
git checkout Munish && git pull --ff-only origin Munish
git log --oneline -n 1
cd lgt
```

The `git log` line must show `60884cd` or a later commit. Run every later command in `lgt/`.

```
uv --version
uv sync --locked --python 3.13.13
uv run --locked python -c "from lgt.lock import check_environment as c; print(c())"
```

If `uv --version` fails, install it first: `curl -LsSf https://astral.sh/uv/install.sh | sh`.

Expected values: torch 2.9.0, timm 1.0.31, `cuda_build` 12.8, `cuda_available` True.
If a value differs, stop and tell Munish.

```
git config user.name "<your name>"
git config user.email "<your email>"
git push --dry-run origin Munish
```

The dry run must not fail. If it fails, repair the push access before the first job.

## Step 2. Start job C

Job C needs step 1 only.

```
mkdir -p explore/runs_scratch_anchor
(SEEDS="0" WEIGHTS="0.005 0" ARMS="on off" setsid nohup bash explore/run_scratch_anchor.sh >> explore/runs_scratch_anchor/job.out 2>&1 &)
```

The job runs weight 0.005 first. Then it runs weight 0, which is the baseline without the
anchor on this machine.

## Step 3. First check, 30 minutes after step 2

```
cat explore/runs_scratch_anchor/job.out
cat explore/runs_scratch_anchor/w0.005/logs/status
grep -h "^step=" explore/runs_scratch_anchor/w0.005/logs/train_*.log | cut -c1-200
```

Expected:

- `job.out` is empty.
- The status file has a `start:` line and no `failed:` line.
- Each of the two training logs has a row `step=500 ...` with a value `anchor=`.

If a log has no row after 60 minutes, or shows a Python error: stop job C (see "Stop and
restart") and send Munish the last 30 lines of that log.

## Step 4. While job C trains: step 0 and the data for job A (about 15 minutes)

```
uv run --locked python scripts/step0_probe.py --backbone dinov2 --form pusher --scenes 20000 --grids 4 8
uv run --locked python scripts/step0_probe.py --backbone siglip --form gripper --scenes 20000 --grids 4 8
uv run --locked python scripts/step0_probe.py --choose
python3 -c "import json; c=json.load(open('runs/step0/choice.json')); print(c['pusher']['backbone'], c['pusher']['g'], c['gripper']['backbone'], c['gripper']['g'])"
```

Expected output of the last command: `dinov2 4 siglip 4`. If it differs, stop and tell Munish.

```
for form in pusher gripper; do for seed in 1 2; do
  uv run --locked python scripts/collect.py --form $form --seed $seed --envs 256 --steps 800 --noise 0.2
done; done
```

## Step 5. Start job A, seed 1

First check the room on the machine. Job C needs about 2 GB of GPU memory for each of its two
trainings. Job A needs about 5 GB.

- `nvidia-smi` must show at least 12 GB of free GPU memory.
- `free -g` must show at least 16 GB of available host memory. This value is a safety margin,
  not a measurement.

If one check fails, do not start job A. Tell Munish.

```
mkdir -p explore/runs_anchor
(SEEDS="1" WEIGHTS="0.005 0.05" ARMS="on off" setsid nohup bash explore/run_anchor.sh >> explore/runs_anchor/job.out 2>&1 &)
```

After 30 minutes: `cat explore/runs_anchor/job.out` must be empty, and
`cat explore/runs_anchor/w0.005/logs/status` must have no `failed:` line.

## Step 6. Watch the status files

| Job | Status file |
|---|---|
| Job C | `explore/runs_scratch_anchor/w0.005/logs/status`, later `explore/runs_scratch_anchor/w0/logs/status` |
| Job A | `explore/runs_anchor/w0.005/logs/status`, later `explore/runs_anchor/w0.05/logs/status` |

Each finished step writes one line. These lines matter:

| Line | Meaning | Action |
|---|---|---|
| `arm on done`, `arm off done` | One arm of job C has its result. | Do step 7. |
| `all done; rule failures: ...` | One weight is complete. | Do step 7. |
| `failed: ...` | A step failed. | Stop and report (rule 5). |

A line `exit 2` for a `train_` or `own_` step, with a file `<step>.rule_failed`, is a rule
failure. The job records it and goes on. Report it. Do not repair it.

Time: job C needs 6 to 11 hours for each arm. Job A needs about half a day.

## Step 7. At each `arm ... done` line and each `all done` line: print, push, send

Print the result lines of the folder that the new line belongs to:

```
bash explore/summary.sh explore/runs_scratch_anchor/w0.005 | tee explore/runs_scratch_anchor/w0.005/summary_machine2.txt
```

Use the same two-part command for the other folders: `explore/runs_scratch_anchor/w0`,
`explore/runs_anchor/w0.005`, `explore/runs_anchor/w0.05`.

Then commit and push the small result files:

```
find explore/runs_anchor explore/runs_scratch_anchor explore/out/noise_key -not -path '*/smoke/*' \
  \( -name '*.json' -o -name '*.md' -o -name 'summary_machine2.txt' -o -path 'explore/out/noise_key/*.txt' \) -print0 | xargs -0 git add -f
git diff --cached --stat
git commit -m "Second machine: <job>, <the status line>"
git pull --rebase origin Munish && git push origin Munish
```

`git diff --cached --stat` must show only small `.json`, `.md`, and summary files. If it shows
a `.pt` file or a log, stop and do not commit.

Send Munish the commit hash and the full text of the summary file.

## Stop and restart

- Stop job C: `kill -- -$(cat explore/runs_scratch_anchor/job.pid)`
- Stop job A: `kill -- -$(cat explore/runs_anchor/job.pid)`
- Restart: type the same start command again. The job continues after the last finished step.
  A stopped training starts again at step 0.
- A second start while the job runs ends at once and changes nothing.

## After the last `all done`

- Job C: do not start another weight or seed. Munish and Logan choose the next run.
- Job A: start seed 2 only after Munish has read the result of seed 1 (`NEXT.md` section 5.2).

## How to read a summary

1. `train_*`: the line `done:` ends with `pass=True`. The value `anchor=` is near 0.63 when the
   latent has the shape of the anchor. Without the anchor it is 20 to 61. Note the encoder
   drift. Without the anchor it is 1.14 to 1.41.
2. `own_*`: the line `rule G1` ends with `pass=True`.
3. `align_*`: the lines `position read median (m)`. Compare `rotation_k...` and `rotation` with
   `ridge` and `native`.
4. `swap_*`: the line `search:`. Compare `rotation_k...` with `ridge`, `whitened`, and `native`.

Names in job C: `side_gripper` in a step name means the camera of its own. `gripper` alone
means the shared camera. `_first` means the control with the first weights.

## The baseline: the first machine, seed 0, no anchor

These numbers come from the pilot with the encoder from random weights. It ended on 2026-12-09
at 13:30 with no failure. One seed. `NEXT.md` section 3.1 has the complete tables, and
`explore/runs_scratch/summary_machine1.txt` has the result lines in the format of step 7.

Swap success with search. `rotation_k` is the value at the chosen `k`.

| Camera | Arm | Direction | `rotation_k` | ridge | `whitened` | robot itself |
|---|---|---|---|---|---|---|
| shared | on | pusher to gripper | 0.337 | 0.991 | 0.992 | 1.000 |
| shared | on | gripper to pusher | 0.630 | 0.930 | 0.937 | 0.921 |
| own | on | pusher to gripper | 0.323 | 0.975 | 0.976 | 0.997 |
| own | on | gripper to pusher | 0.620 | 0.929 | 0.935 | 0.921 |
| shared | off | pusher to gripper | 0.201 | 0.992 | 0.992 | 1.000 |
| shared | off | gripper to pusher | 0.434 | 0.936 | 0.940 | 0.926 |
| own | off | pusher to gripper | 0.210 | 0.986 | 0.986 | 0.999 |
| own | off | gripper to pusher | 0.415 | 0.937 | 0.931 | 0.926 |

Box position read in arm on, median error in meters, both directions:

| Pair | `rotation_k4` | ridge | `whitened` | robot itself |
|---|---|---|---|---|
| Shared camera | 0.415 / 0.413 | 0.103 / 0.068 | 0.103 / 0.067 | 0.040 / 0.086 |
| Own camera | 0.395 / 0.406 | 0.105 / 0.097 | 0.105 / 0.097 | 0.086 / 0.086 |
| Own camera, first weights | 0.398 / 0.463 | 0.252 / 0.329 | 0.252 / 0.330 | 0.236 / 0.125 |

What these numbers say:

- The `whitened` map hands goals over without the anchor, also across two cameras. Each robot
  whitens its own latent, with no pairs. Then one rotation is enough.
- So the anchor cannot beat the `whitened` map. With an anchored latent, the plain rotation
  and the `whitened` map are the same map. The anchor moves the whitening step into training.
- The control for job C is thus `whitened` and `ridge` at weight 0, not the plain rotation.
- In arm off the prediction loss does not reach the encoder. Arm off hands over as well as arm
  on under `ridge` and `whitened`. So this seed gives no support for "prediction is the cause"
  under these two maps.
- Under the plain rotation, arm on is higher than arm off in all four comparisons (0.34
  against 0.20, 0.63 against 0.43, 0.32 against 0.21, 0.62 against 0.42). This reading follows
  the result, and the comparisons share one pusher run for each arm. It needs more seeds.
  The pilot with unfrozen backbones shows the same sign (0.42 against 0.32, 0.73 against 0.47;
  `NEXT.md` section 3.2).
- With the own camera, in one direction, the `whitened` read is near the read of the robot
  itself before any training (0.252 against 0.236 m). So the pilot does not show that training
  makes the `whitened` map possible.
- The own camera is also a weaker camera. Only 39 percent of its picture shows the arena. So
  the two camera settings do not compare by raw numbers.

## For Logan himself (no GPU needed)

1. Read `lgt/NEXT.md` sections 1, 3, and 4. The registered gate ended with no claim: a ridge
   map hands goals over, and a plain rotation keeps about half of the success.
2. Question 1: the `whitened` map works without the anchor, across two cameras (one seed).
   Is that the claim of the paper, with the anchor as an option?
3. Question 2: does the paper give each robot a camera of its own as the main setting?
4. Question 3: arm off hands over as well as arm on under the `whitened` map. Arm on is higher
   only under the plain rotation. What does that leave of hypothesis H2?
5. Create your OpenReview profile now. The activation can take two weeks.
