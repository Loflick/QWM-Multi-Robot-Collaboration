# Humanoid simulation stack for the live-command direction

Status: the setup works on the first machine since 2026-12-17 (section 6). Text that section 6 does not name as
tested is research only.
Date of the research: 2026-12-16. `<repo>` is this repository. `<env>` is a new virtual
environment. `<work>` is a new folder outside `<repo>`. The existing project `.venv` stays unchanged.

## 1. Recommended stack

| Layer | Choice | Reason in one line |
|---|---|---|
| Simulator | Plain MuJoCo (CPU physics, EGL camera render) for the closed loop | Every 2026 humanoid benchmark and every controller with released weights runs its control loop in plain MuJoCo. |
| Body | Unitree G1, 29 DoF, optional Dex3 hands | G1 is the robot of SONIC, holosoma, AMO, HUMANO, HumanoidDojo and HumanoidMimicGen. |
| Controller (target) | GEAR-SONIC with its kinematic planner | Released weights, 50 Hz, a command of mode + direction + facing + speed + height, MuJoCo sim2sim and an ego camera stream. |
| Controller (day one) | unitree_rl_gym G1 policy, then holosoma G1 29-DoF ONNX | Pure Python, CPU, weights in git, velocity command. No TensorRT. |
| Tasks | Own MuJoCo tasks: walk to a named place, redirect mid-walk, stop or change posture on command; stretch: HumanoidMimicGen Push Button | The planner command space covers these with no new training. |
| Batched RL, if needed later | mjlab (MuJoCo Warp), already pinned in `<repo>` | Same MJCF, Apache-2.0, our port measured 718 MiB of GPU memory at 4 to 256 envs (`<repo>/docs/mjlab_port.md`). |

Why not Isaac Lab for the closed loop: Isaac Sim 6.0 asks for at least 16 GB of VRAM and an RTX
renderer, which leaves too little of 32 GB for a 7B to 8B vision-language model
([requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)).
Its GPU-batched physics gives no gain for one robot that waits on a language model.

Evidence that the field converged on SONIC + G1 + MuJoCo:
- HUMANO (2026-11-30): "All policies operate through a shared SONIC-based motion-latent interface"; the
  project page says the live control loop is MuJoCo and Isaac Sim is an offline replay
  ([arXiv 2611.41337](https://arxiv.org/abs/2611.41337), [page](https://symbiosis-robotics.github.io/HUMANO/)).
- HumanoidDojo (2026-12-07): G1 + Dex3-1, "MuJoCo physics", Isaac Sim PathTracing observations,
  teleoperation through SONIC ([repo](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark), [arXiv 2612.11989](https://arxiv.org/abs/2612.11989)).
- HumanoidMimicGen (NVIDIA): nine G1 tasks in MuJoCo 3.2.6 with a shipped WBC
  ([repo](https://github.com/NVlabs/humanoidmimicgen)).

## 2. Simulators

| Simulator | Use in 2025 and 2026 humanoid work | Licence | Humanoids in the box | Camera in a closed loop | Memory | Install here / on Windows |
|---|---|---|---|---|---|---|
| MuJoCo 3.11 / 4.2 (CPU) | Sim2sim test of almost every G1 controller; control loop of HUMANO, HumanoidDojo, HumanoidMimicGen, HumanoidBench | Apache-2.0 | G1 via Unitree MJCF and MuJoCo Menagerie (not verified) | OpenGL rasteriser, textured images; `libEGL_nvidia` is present on this machine; speed not published, see section 5 | CPU for physics; GPU only for the EGL context | cp313 wheel 18.9 MB for Linux, 15.8 MB `win_amd64` ([PyPI](https://pypi.org/project/mujoco/3.11.0/)). Easy on both. |
| MuJoCo Warp / mjlab 1.6.1 | mjlab report 2026-01 ([arXiv 2601.22074](https://arxiv.org/abs/2601.22074)); Unitree publishes [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab); holosoma trains on MJWarp | Apache-2.0 | G1 velocity and G1 motion tracking tasks ([README](https://github.com/mujocolab/mjlab)) | Ray-traced `CameraSensor`, batched RGB-D, example 160x120 ([doc](https://github.com/mujocolab/mjlab/blob/main/docs/source/sensors/rgbd_camera.rst)); MJWarp calls its renderer "single hit raycaster ... low fidelity" ([docs](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html)) | 718 MiB flat at 4 to 256 envs (our port) | Linux, driver 580+; Windows only through WSL for evaluation ([install](https://mujocolab.github.io/mjlab/main/source/installation.html)). mjlab 1.6.1 pins `mujoco~=3.11.0`. |
| MuJoCo Playground (MJX/Warp) | Joystick humanoid policies "in minutes on a single GPU" ([arXiv 2502.08844](https://arxiv.org/abs/2502.08844)) | Apache-2.0 | G1, Booster T1, Berkeley Humanoid (not verified) | Batch renderer (Madrona), pixel policies reported in the paper | not verified | JAX stack; Windows not verified |
| Isaac Lab 3.0 on Isaac Sim 6.0 | Training of SONIC, HOVER, BeyondMimic; HumanoidArena and Zero-HLM evaluate in it | Code licence not verified (GitHub API: NOASSERTION); Isaac Sim own licence | G1, H1 and more | RTX tiled render; ManiSkill3 authors call it ray tracing ([docs](https://maniskill.readthedocs.io/en/latest/user_guide/additional_resources/performance_benchmarking.html)) | Min 16 GB VRAM, 32 GB RAM, 50 GB SSD, Linux driver 595.58.03 ([req.](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)) | Ubuntu 22.04/24.04 and Windows 11. Ubuntu 26.04 is not listed. Heavy. |
| Newton 1.0 | Released 2026-03; backend of Isaac Lab 3.0; MuJoCo Warp is one solver ([report](https://dataconomy.com/2026/03/17/nvidia-launches-newton-1-0-physics-engine-for-industrial-robot-training/), not primary) | Apache-2.0 ([repo](https://github.com/newton-physics/newton)) | not verified | not verified | not verified | Warp has `win_amd64` wheels ([PyPI](https://pypi.org/project/warp-lang/)) |
| Genesis | Wide use as a fast GPU simulator; no humanoid benchmark found that uses it | Apache-2.0 ([repo](https://github.com/Genesis-Embodied-AI/genesis-world)) | not verified | not verified; no published comparison found | not verified | not verified |
| ManiSkill3 | Manipulation focus; claims 30,000+ FPS with rendering and 2 to 3x less GPU memory ([arXiv 2410.00425](https://arxiv.org/abs/2410.00425)) | Apache-2.0 | some G1 tasks (not verified) | SAPIEN rasteriser, fastest published batched rendering | Lowest published memory | Linux; Windows not verified |

Recommendation: plain MuJoCo for the closed loop, because one robot, one camera and one language
model need real-time stepping and good images, not thousands of worlds. Keep mjlab for any
controller fine-tuning. Isaac Lab stays out unless a benchmark forces it.

## 3. Pretrained low-level controllers for G1

| Controller | Licence | Weights now | Input (command) | Output, rate | Native sim | Plain MuJoCo evidence |
|---|---|---|---|---|---|---|
| GEAR-SONIC (NVIDIA), [repo](https://github.com/NVlabs/GR00T-WholeBodyControl), [HF](https://huggingface.co/nvidia/GEAR-SONIC), [arXiv 2511.07820](https://arxiv.org/abs/2511.07820) | Code Apache-2.0; weights NVIDIA Open Model License | Yes. HF repo is public, not gated (HF API, checked). Deploy set: encoder 50 MB + decoder 41 MB + `planner_sonic.onnx` 774 MB. Also `low_latency/` and `sonic_v1_1/` | Planner topic: `mode` (i32), `movement` (3), `facing` (3), `speed` (m/s, -1 = default), `height` ([zmq_planner_sender.py](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/gear_sonic/utils/teleop/zmq/zmq_planner_sender.py)). Modes include slow walk, walk, run, squat, kneel, crawl, boxing, styled walks ([keyboard doc](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/tutorials/keyboard.md)). Also SMPL pose, G1 reference, VR 3-point, 64-d token + 7+7 hand joints for a VLA ([VLA doc](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/tutorials/vla_inference.md)) | 29-DoF joint targets, controller at 50 Hz (README) | Isaac Lab (training, eval) | Yes, documented: "Sim2Sim in MuJoCo", `run_sim_loop.py` + `deploy.sh sim` ([quickstart](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/getting_started/quickstart.md)). Sim at 200 Hz, control 50 Hz, optional offscreen `ego_view` 640x480 at about 30 Hz on ZMQ port 5555 ([base_sim.py](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/gear_sonic/utils/mujoco_sim/base_sim.py), configs.py) |
| holosoma (Amazon FAR), [repo](https://github.com/amazon-far/holosoma) | Apache-2.0 | Yes, in git: `fastsac_g1_29dof.onnx`, `ppo_g1_29dof.onnx`, WBT dance ONNX | Linear and angular velocity (keyboard `wasd`, `qe`, or joystick) | 29-DoF targets | IsaacSim, MJWarp | Yes: "Sim-to-Sim Locomotion" workflow in MuJoCo, two processes over loopback DDS ([doc](https://github.com/amazon-far/holosoma/blob/main/src/holosoma_inference/docs/workflows/sim-to-sim-locomotion.md)) |
| unitree_rl_gym, [repo](https://github.com/unitreerobotics/unitree_rl_gym) | BSD-3-Clause | Yes, in git: `deploy/pre_train/g1/motion.pt` (146 kB TorchScript) | `cmd` = (vx, vy, yaw rate), 47-d observation | 12 leg joints, PD, 50 Hz (`simulation_dt` 0.002, decimation 10) ([g1.yaml](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_mujoco/configs/g1.yaml)) | Isaac Gym | Yes: single-process `deploy_mujoco.py`, about 120 lines |
| AMO (UCSD), [repo](https://github.com/OpenTeleVision/AMO) | Apache-2.0 (LICENSE file text) | Yes, in git: `amo_jit.pt` 17.8 MB, `adapter_jit.pt` | Velocity, torso height, torso pitch and yaw, arm targets (keyboard) | G1 joints, rate not verified | Isaac Gym | Yes: `play_amo.py` in MuJoCo; conda Python 3.8 |
| GR00T Decoupled WBC | Apache-2.0 code; ONNX weights NVIDIA OML | Yes (git LFS, not checked in detail) | RL lower body (velocity, height) + IK upper body (wrist poses) | not verified | MuJoCo / RoboCasa sim in Docker ([doc](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/references/decoupled_wbc.md)) | Yes, Ubuntu 22.04 Docker |
| GMT, [repo](https://github.com/zixuan417/humanoid-general-motion-tracking) | not verified | Yes: `pretrained.pt` 8.3 MB | Reference motion | G1 joints | Isaac Gym | `sim2sim.py` in MuJoCo (search result, not opened) |
| HOVER (NVIDIA) | Apache-2.0 | No checkpoint found in the git tree | Multi-mode command | H1 | Isaac Lab | MuJoCo wrapper exists, no weights |
| mjlab velocity / tracking | Apache-2.0 | Only a tracking demo checkpoint (`model_49999.pt`, dance); no velocity weights found | Velocity or motion | G1 | MuJoCo Warp | Same MJCF family |

Conclusion: SONIC is the only released controller whose command space already matches a
language agent (where to go, which way to face, how fast, which style, how high) and that benchmarks
now share. The risk is its C++ and TensorRT deploy (section 7). holosoma and unitree_rl_gym are
the fallback and the day-one path.

## 4. Task sets and benchmarks

| Benchmark | Robot, sim | Tasks | Success test | Camera | Licence | Results now |
|---|---|---|---|---|---|---|
| HumanoidBench ([repo](https://github.com/carlosferrazza/humanoid-bench), [arXiv 2403.10506](https://arxiv.org/abs/2403.10506)) | H1 + hands, MuJoCo | 15 manipulation + 12 locomotion | Per-task reward threshold | State based | not stated by API | RL "struggles with most tasks" |
| LeVERB-Bench ([arXiv 2506.13751](https://arxiv.org/abs/2506.13751)) | G1, Isaac (not verified) | 150+ tasks, 10 categories, vision-language | Closed loop | Rendered | Code not found on GitHub | LeVERB 80% simple visual navigation, 58.5% overall |
| HUMANO ([arXiv 2611.41337](https://arxiv.org/abs/2611.41337)) | G1, MuJoCo loop, Isaac Sim offline render | 100 tasks, 8 suites, 17.5K eval episodes, 7 OOD shifts incl. language | Mean success; details in report | Egocentric | Code release not verified | Baselines ACT, pi0.5, GR00T; numbers not on page |
| HumanoidDojo ([repo](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark)) | G1 + Dex3-1, MuJoCo physics, Isaac Sim PathTracing | 56 tasks, 164 verifiable stages, 2,800 demos | Stage-wise and full success | Rendered by Isaac Sim | MIT | VLA, WAM, agentic baselines in paper (not read) |
| HumanoidMimicGen ([repo](https://github.com/NVlabs/humanoidmimicgen)) | G1, MuJoCo 3.2.6 + RoboSuite 1.5.1 | 9: Box Lift Floor, Push Button, Box Lift, Push Shelf Forward, Drill Lift, Drill PnP, Box Table To Shelf, Pick Drill From Holder, Obstacle-Aware Pick Drill | Task predicate (`--require-task-success`) | `ego_view` | Apache-2.0; WBC ONNX under NVIDIA OML | About 9K demos; no leaderboard claim |
| Humanoid World ([arXiv 2612.11498](https://arxiv.org/abs/2612.11498)) | G1 and H2, sim not verified | 100 tasks, 50 scanned scenes | Within and cross scene | 3DGS scenes | not verified | Best VLAs 2 of 50 on the longest cross-room task (search summary, not read) |

Tasks that an existing controller can do now (SONIC planner or holosoma velocity, no new training):
1. Go to a named place or object in view. Success: pelvis within 0.5 m of the goal, inside 30 s.
2. Redirect: a new command arrives mid-walk. Success: reach the new goal; measure the delay from command to turn.
3. Stop, crouch, kneel or change speed on command (SONIC modes and `height` 0.2 to 0.8 m). Success: pelvis height and speed inside a band within 2 s.
4. Follow a moving target (a scripted box or person mesh). Success: distance below 1.5 m for 80% of the episode.
5. Stretch: HumanoidMimicGen Push Button with its shipped WBC and a scripted or language-chosen wrist goal (35-d WBC-goal action). Not tested.
Tasks 1 to 4 need own MuJoCo scenes; LeVERB-Bench navigation is the closest published reference.

## 5. Budget of the closed loop on one 32 GB card

| Part | GPU memory | Rate | Basis |
|---|---|---|---|
| MuJoCo physics of one G1 | 0 (CPU) | 200 Hz real time in the SONIC sim | Published config (`sim_frequency` 200) |
| Ego camera 640x480 | under 0.5 GB (estimate) | 30 Hz published by the SONIC sim; one EGL frame about 1 to 3 ms (estimate) | `IMAGE_DT` 0.0333 in base_sim.py; render time to measure in step G2 |
| SONIC planner + encoder + decoder (TensorRT) | 1 to 2 GB (estimate from 0.87 GB of ONNX files) | Controller 50 Hz | README |
| Vision-language model, 2B | about 4.4 GB weights in bf16 | GR00T N1 2.2B: 63.9 ms per action chunk on an L40, VLM part at 10 Hz | [arXiv 2503.14734](https://arxiv.org/abs/2503.14734) |
| Vision-language model, 7B to 8B | about 14 to 16 GB weights in bf16, plus 1 to 4 GB KV cache and image tokens (estimate) | 2 to 5 decisions per second for a short answer (estimate; no trusted 5090 number found) | 2 bytes per parameter |
| mjlab batched RL, if used | 0.7 GB at 4 to 256 envs | 11,850 env steps/s at 256 envs on this card | `<repo>/docs/mjlab_port.md` |
| Total, 8B case | about 20 to 23 GB (estimate) | Low level 50 Hz, high level 2 to 10 Hz | Leaves about 9 GB; the 01:00 training must end first |

The rate split is the design point: the controller holds balance at 50 Hz while the language
model reads frames and commands at its own slower rate and writes planner commands at any time.

## 6. Setup plan (after the GPU training ends, about 01:00)

Network speed is not known; times assume 20 to 50 MB/s (estimate).

State on 2026-12-17: steps 0, 1, 2 (unitree_rl_gym at `276801e` only), C1, C2, and D1 ran and passed on the first
machine. SONIC works too, but not by step S1: see "SONIC without TensorRT" below. Steps S1 and H1 are not tested, and
nothing needs them now.

- `humanoid/demo_walk.py` walks the G1 through four goals in 27.1 s of robot time, with no fall, in one run. This
  is a check of the setup and not a result.
- The run takes about 2.6 s on the CPU with no pictures, and 5.6 s with 677 frames of two cameras.
- Torch must be 2.9.0. Version 2.16.0 has no `torch.jit.load`, and the walking policy needs it. Step 1 has
  the right version.
- The command: `demo_walk.py --gym unitree_rl_gym --goals "3,1 0,2 -1,-1 2,0" --seconds 80 --out first_demo`,
  with `MUJOCO_GL=egl`. Left: the view from outside. Right: the camera at the head, with the two hands.

![The G1 walks, and what its camera sees](first_walk.jpg)

### SONIC without TensorRT (2026-12-17)

`humanoid/sonic.py` is our port of the SONIC planner path to Python and ONNX Runtime. It needs no TensorRT, ROS,
Docker, or CUDA, and it runs in one process. The original runs in threads on wall-clock time. Our port moves only when
the simulator moves, so a run repeats exactly, and we can charge the thinking time of a model in robot time.
`humanoid/arms.py` moves the hands to points in the world.

| Check (`humanoid/check_sonic.py`) | Result |
|---|---|
| `stress`: 20 random command sequences of 60 s (walk, strafe, turn, carry, squat) | 0 falls |
| `reach`: 24 random hand points, half of them in a squat | 0 falls; median error 0.8 cm; 20 of 24 below 3 cm |
| `film`: two places, both hands to points, squat, stand | pass; errors 0.3 to 2.0 cm |
| Speed | about 5 times real time with 4 CPU threads; 0 GPU memory; a plan takes about 45 ms, a control step about 3 ms |

These are checks of the setup and not results. Limits:

- We did not compare the port with the original program, because the original is not built here.
- The hands follow a point, not an orientation. The fingers have no control yet. No object is in the scene yet.
- A caller that changes the direction ten times in one second gets a walk that is about 50% faster than the same
  command with one plan in each second (0.8 m/s asked: 1.05 against 0.68 m/s). Each plan starts exactly on the old
  one, so this is a property of the planner and not a fault of the port. Each arm of an experiment must use the same
  rule for a new direction. If not, an arm with more commands looks faster for a wrong reason.

Setup: the environment of step 1, then in `<work>/sonic`:
```
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/NVlabs/GR00T-WholeBodyControl.git   # 1e1ec4f
cd GR00T-WholeBodyControl && git lfs pull --include="gear_sonic/data/robot_model/model_data/g1/**" && cd ..
mkdir models && cd models      # huggingface.co/nvidia/GEAR-SONIC at 6733128, 0.9 GB
for f in model_encoder.onnx model_decoder.onnx planner_sonic.onnx; do
  curl -sSfLO https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/$f; done
MUJOCO_GL=egl python <repo>/humanoid/check_sonic.py film --sonic <work>/sonic --out <work>/sonic_demo
```

![Two places, both hands up, squat, stand. Right: the camera at the head](sonic_check.jpg)

Step 0. Check the GPU is free. `nvidia-smi --query-compute-apps=pid,used_memory --format=csv`.
Expected: no training process. Fail: training still running; wait.

Step 1. New environment (never the project `.venv`). Disk about 1.2 GB. Time 3 to 6 min.
```
mkdir -p <work> && cd <work>
uv venv <env> --python 3.12
source <env>/bin/activate
uv pip install "mujoco==3.11.0" numpy pyyaml imageio onnxruntime pyzmq
uv pip install "torch==2.9.0" --index-url https://download.pytorch.org/whl/cpu
```
Expected: `python -c "import mujoco, torch; print(mujoco.__version__, torch.__version__)"` prints 3.11.0 and a CPU torch.
Fail: no cp312 wheel for a package; use `--python 3.11`.

Step 2. Sources. Disk about 0.2 GB. Time 1 to 2 min. Record each commit hash in the run log.
```
cd <work>
git clone --depth 1 https://github.com/unitreerobotics/unitree_rl_gym.git
git clone --depth 1 https://github.com/amazon-far/holosoma.git
```
Fail: none expected; repos are 57 MB and 130 MB (GitHub API).

Step C1. CPU check of physics. Time under 1 min.
```
python -c "import mujoco; m=mujoco.MjModel.from_xml_path('unitree_rl_gym/resources/robots/g1_description/scene.xml'); d=mujoco.MjData(m); [mujoco.mj_step(m,d) for _ in range(5000)]; print(m.nu, round(d.time,2))"
```
Expected: `12 10.0` (12 actuators; the 0.002 s step of g1.yaml). Fail: the XML has a different
name; list `resources/robots/g1_description/`.

Step C2. CPU check of the walking policy. Write `<repo>/humanoid/demo_walk.py` first (about
120 lines, adapted from `deploy_mujoco.py`, BSD-3): load `motion.pt`, build the 47-d observation as
the original does, PD torques at 500 Hz, policy at 50 Hz, `cmd` from a heading P-controller toward
a goal, no viewer. Time to write 1 to 2 h. Run time under 1 min.
```
python <repo>/humanoid/demo_walk.py --goal 3.0 1.0 --seconds 20 --no-render
```
Expected: pelvis height stays above 0.6 m and the log prints "reached goal" inside 15 s at 0.5 m/s.
Fail: the robot falls at once; the observation order or scales differ from `g1.yaml`.

Step G1. GPU check of the camera (EGL). Time under 1 min.
```
MUJOCO_GL=egl python -c "import mujoco,time; m=mujoco.MjModel.from_xml_path('unitree_rl_gym/resources/robots/g1_description/scene.xml'); d=mujoco.MjData(m); mujoco.mj_forward(m,d); r=mujoco.Renderer(m,480,640); t=time.time(); [ (r.update_scene(d), r.render()) for _ in range(300)]; print(r.render().shape, 300/(time.time()-t))"
```
Expected: `(480, 640, 3)` and a frame rate; record it in section 5. Fail: EGL error; set
`EGL_PLATFORM=surfaceless` or `MUJOCO_GL=osmesa` (OSMesa is not installed here).

Step D1. First demo. Time under 2 min.
```
MUJOCO_GL=egl python <repo>/humanoid/demo_walk.py --goal 3.0 1.0 --seconds 20 --out <work>/first_demo
```
The script adds a camera to `torso_link` through `mujoco.MjSpec`, because the 12-DoF model has no
head camera. Expected: `first_demo/ego.png` (640x480) after the stop, `first_demo/walk.mp4`, and
a log with the final distance below 0.3 m. Fail: the camera points into the torso; move it 0.1 m forward.

Step S1 (day 2). SONIC sim2sim. Disk about 15 GB. Time 1 to 3 h.
1. TensorRT 10.13 exactly (README: other versions give "wrong motion"). The TAR is about 10 GB and
   needs an NVIDIA Developer login: the user does this step. This machine has CUDA 13.1 only;
   pick the CUDA 13 build (PyPI lists `tensorrt-cu13` 10.13.3.9, so a CUDA 13 build exists).
2. `git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git && cd GR00T-WholeBodyControl && git lfs pull` (403 MB git).
3. `python download_from_hf.py` (about 0.9 GB: encoder, decoder, planner).
4. `bash install_scripts/install_mujoco_sim.sh` (own `.venv_sim`, Python 3.11 by uv).
5. Deploy build: `cd gear_sonic_deploy && ./scripts/install_deps.sh && source scripts/setup_env.sh && just build`.
   `install_deps.sh` uses sudo apt; `just` is not installed here. Alternative: `./docker/run-ros2-dev.sh`
   (docker and NVIDIA CDI are present).
6. Terminal 1: `source .venv_sim/bin/activate && python gear_sonic/scripts/run_sim_loop.py` with
   offscreen image publish on (flag names from `enable_offscreen`, `enable_image_publish`; not verified).
   Terminal 2: `bash deploy.sh --input-type zmq_manager sim`.
7. Our sender: `build_command_message` (start, planner=1) and `build_planner_message(mode=2, movement=[1,0,0], facing=[1,0,0])`; a ZMQ subscriber on port 5555 saves one `ego_view` frame.
Expected: the G1 walks forward in MuJoCo and one 640x480 frame is saved. Fail: see risks 1 to 3.

Step H1 (fallback if S1 fails). holosoma 29-DoF in MuJoCo: `bash scripts/setup_mujoco_via_uv.sh`,
`bash scripts/setup_inference.sh`, then the two commands of its sim-to-sim workflow. Disk 2 to 4 GB
(estimate). Its gantry needs keys 8 and 9 in the viewer; a headless run needs a small patch.

## 7. Risks

1. SONIC deploy targets Ubuntu 20.04 to 24.04 and CUDA 12 paths; this machine has Ubuntu 26.04
   and CUDA 13.1. Docker (CUDA 12.4.1 image) is the fallback; CUDA 12.4 predates Blackwell, so
   kernels for sm_120 may be missing (not verified). This is the largest risk.
2. Closed on 2026-12-17: our ONNX Runtime port works, so TensorRT is not necessary.
3. SONIC was trained in Isaac Lab; MuJoCo sim2sim is documented but drift on our own scenes is unmeasured.
4. The day-one policy (unitree_rl_gym) has 12 leg DoF and arms fixed; it shows the loop, not the final body.
5. The Windows machine: MuJoCo and Warp have Windows wheels, mjlab needs WSL, SONIC deploy and
   holosoma are Linux only. Use it for the language model server or plain MuJoCo checks only.
6. The new benchmarks (HUMANO, HumanoidDojo, Humanoid World) are days to weeks old; code
   maturity and HUMANO code release are not verified.
7. Licences: SONIC and HumanoidMimicGen WBC weights use the NVIDIA Open Model License; read it before release of derived weights.

Not verified in this research: Genesis, Newton and ManiSkill humanoid details; Playground robot
list; LeVERB-Bench code; HUMANO code and numbers; SONIC sim CLI flag names; any 5090 language
model latency; MuJoCo EGL render speed.

## For the other agents

- SONIC already has a VLA path: GR00T N1.7 fine-tuned with embodiment `UNITREE_G1_SONIC`, 78-d action (64-d token + 7 + 7 hands), 50 Hz publish, 40-step chunks ([VLA doc](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/tutorials/vla_inference.md)). Novelty must differ from this.
- HUMANO benchmarks pi0.5 and GR00T through the SONIC latent; Humanoid World reports VLAs fail in unseen scenes. Both bear on novelty.
- SONIC links Kimodo text-to-motion and MotionBricks (real-time generative motion, G1 MuJoCo demo): text-command baselines.
