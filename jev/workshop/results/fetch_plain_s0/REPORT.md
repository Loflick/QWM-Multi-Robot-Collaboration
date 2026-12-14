# Fetch, plain baseline, seed 0: the run on the second machine

All five bodies are done. The run used commit `cb8ba6a` and the settings of the task message, with no
change of code. Each training stopped by the stop rule ("flat"). No step failed.

## Results

Success on 2,048 scenes (seeds from 3000), with the standard error.

| Body | Last step | Search depth 2 | No search |
|---|---|---|---|
| omni | 27,500 | 0.9946 (0.0010) | 0.9980 (0.0007) |
| diff | 28,500 | 0.9951 (0.0016) | 0.9980 (0.0010) |
| car | 35,000 | 0.9966 (0.0009) | 0.9971 (0.0010) |
| reach | 38,000 | 0.9722 (0.0050) | 0.9541 (0.0058) |
| fork | 39,500 | 0.9937 (0.0010) | 0.9580 (0.0049) |

## Time of each body

From `status`: the prior data, the training, and both evaluations.

| Body | Time |
|---|---|
| omni | 2 h 05 min |
| diff | 2 h 06 min (3 h 46 min on the clock, with the pause) |
| car | 2 h 06 min |
| reach | 2 h 43 min |
| fork | 2 h 48 min |
| All | 11 h 48 min without the pause, 13 h 28 min with it |

This is about twice the estimate of 6 hours. The GPU use was 25 to 30 percent when it was read.
The cause was not looked for.

## What was not as planned

- **A pause in `diff`.** Logan needed the GPU. The training process was suspended in memory from
  2026-12-13 21:05:11 to 22:44:50, after step 15,500, and then went on. It did not restart.
  `wall_min` of `diff` is 99.7 minutes too high from step 16,000 on. The code uses the clock for
  `wall_min` only.
- **Other programs on the GPU.** This is a desktop PC. Programs such as a browser, Discord, and Steam
  were open and used the GPU a little during the run.

## Versions

| Part | Version |
|---|---|
| System | Windows 11 Pro 10.0.26300, Git Bash |
| Python | 3.13.13 |
| torch | 2.9.0+cu128 |
| numpy | 2.5.3 |
| Driver | 621.47 |
| GPU | NVIDIA GeForce RTX 5090, 32 GB, WDDM |

## What was changed in the environment

- A new Python environment from `uv.lock` (`uv sync --frozen`). The old one had a later numpy and pytest.
- The checkout has LF line ends (`core.autocrlf false`), and `lgt/` is left out (sparse checkout). On
  Windows `lgt/results/gate/gate/DONE` and `done/` are the same name, so a full checkout is never clean
  and `first_run.sh` refuses it.
- Git Bash has no `free`. A small script gives the free memory from `/proc/meminfo`.
- Git Bash has no `flock`. A stand-in does nothing, and the start script holds its own lock.
- The start script runs Fetch and then Build as a hidden process that survives a closed terminal.

## Checks before the run

1. `pytest tests/test_workshop_golden.py tests/test_task_fetch.py`: 45 passed.
2. `tests/workshop_golden.py` on cuda, the 17 lines. They are not compared with the first machine yet.

```
QWM QWM-ws-fetch\qwm
DEVICE cuda
CASE omni open3 c2de3d5d25d1fd0d2d95ae0f79780550f0a6055c8a2bbf051f328cfabfbe5213
CASE diff open3 3f196cd025c9f47a1fb49380ad0b35c28fda4bc27305e9a55f932e8653ec9539
CASE car open3 6a9846860f352d731dd5a4c87b5e0ea92de97d66f0ab2ef51f8eb894fdaeaafa
CASE reach open3 0eb41f92655bfc15f4a4b32f8ba2ea6612d09177e7d8fab62fa38709f7f0e8f6
CASE fork open3 938f33e46455e5cff402c80d66e18f9fb0a13c82bddc516fdca65d80d9bac1ce
CASE omni open1 ce13835afed1496b8da153643b4cd06d3c67d111f7562d31f794e628642884ac
CASE diff open1 c0a9c3aa4e78e00c690bfb178dea0aa72a768d1c57aea2200d70c78015d7181d
CASE car open1 9f48d478713d558fc49799ce907cb16f6cb78f7b8225f7f25fcd5ad1d336d764
CASE reach open1 7f0894d96d3a896b3beac9c6e3ba218a4ba7dd4cd8910cae711752477615ce95
CASE fork open1 48d6be20e6f54a641a65e38589f03467ae14a0239de3dc7b435ef8caf2109930
CASE omni door 25941980a57cca11dc9b0f4809c1b5fd4bb0cbfdf7eee48ec3b8cf07a02c6285
CASE diff door 13ad330be25117812b299016f85c572f131b981808e263bcca1f8a077ccd8be7
CASE car door f7724931462611a1c836780293a6aa76ae53ce6c603e4f5276fa44d52274140a
CASE reach door 87afcb99e5bcd835bca0aa4ebbc9a626535b65d5a7fa7482873322af9a9a5603
CASE fork door d5843b65d06d1b029869b111efd79c60bbc6f3d00f7837fc1bd46968e5d90dcc
```

3. The smoke run (`omni car`) ended with "all done".

## Kept on this machine

The whole folder `QWM-ws-fetch/runs/workshop_plain_fetch`, with the checkpoints.
