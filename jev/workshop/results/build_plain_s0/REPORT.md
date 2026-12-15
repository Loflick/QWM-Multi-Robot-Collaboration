# Build, plain baseline, seed 0: the run on the second machine

All five bodies are done. The run used commit `6541582` in its own checkout, not the Fetch
checkout, with the settings of the task message and no change of code. Each training stopped by
the stop rule ("flat"). No step failed, and there was no pause.

## Results

Success on 2,048 scenes (seeds from 3000), with the standard error.

| Body | Last step | Search depth 2 | No search |
|---|---|---|---|
| omni | 27,000 | 0.9995 (0.0005) | 0.9990 (0.0010) |
| diff | 28,000 | 0.9575 (0.0053) | 1.0000 (0.0000) |
| car | 43,500 | 0.9858 (0.0029) | 0.8843 (0.0072) |
| reach | 37,000 | 0.9868 (0.0024) | 0.9741 (0.0042) |
| fork | 29,000 | 0.9961 (0.0010) | 0.9780 (0.0021) |

For `diff` the search is below no search. The cause was not looked for.

## Time of each body

From `status`: the prior data, the training, and both evaluations.

| Body | Time |
|---|---|
| omni | 3 h 30 min |
| diff | 3 h 37 min |
| car | 5 h 05 min |
| reach | 5 h 54 min |
| fork | 3 h 42 min |
| All | 21 h 47 min |

This is about 2.7 times the estimate of 8 hours. One step of training took 1.7 to 2.8 times as
long as in Fetch on this machine. The cause was not looked for.

## What was not as planned

- **Other programs on the GPU.** This is a desktop PC. Programs such as a browser, Discord, and Steam
  were open and used the GPU a little during the run.

## Versions

The environment of the Fetch run, unchanged.

| Part | Version |
|---|---|
| System | Windows 11 Pro 10.0.26300, Git Bash |
| Python | 3.13.13 |
| torch | 2.9.0+cu128 |
| numpy | 2.5.3 |
| Driver | 621.47 |
| GPU | NVIDIA GeForce RTX 5090, 32 GB, WDDM |

## What was changed in the environment

Nothing beyond the Fetch run (`../fetch_plain_s0/REPORT.md`). This checkout has the same two
settings: LF line ends, and `lgt/` left out by a sparse checkout.

## Checks before the run

1. `pytest tests/test_workshop_golden.py tests/test_task_build.py`: 49 passed.
2. `tests/workshop_golden.py` on cuda, the 17 lines. The 15 hashes are equal to those of the Fetch
   checkout. They are not compared with the first machine yet.

```
QWM QWM-ws-build\qwm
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

The whole folder `QWM-ws-build/runs/workshop_plain_build`, with the checkpoints.
