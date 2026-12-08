# Gate report

Root: `runs`. Intervals: paired bootstrap, 95 percent, 10000 resamples over episodes. A missing value is written as "not measured" with the reason.

## 11.1 Verdict

```
Gate verdict:        NO CLAIM
H1, arm on:          weak
H1, arm off:         weak
H1, arm on_nc:       no verdict
Third arm reading:   no row of section 10.5 applies
H2:                  not supported
Preconditions:       P0 pass, P1 pass, P2 on pass, P3 on pass, P2 off pass, P3 off pass, P2 on_nc fail, P3 on_nc pass
Qualifiers:          Q1 on false, off false, on_nc false; Q2 on true, off true, on_nc true; Q3 on false, off false, on_nc false; Q4 on false, off false, on_nc false
Commit, date, and the check_environment() record of each machine: commit 187205bd5d59, 1a348add9d16, 23072e2e32be, 286c8e788447, 478995789284, 4be6c0af1a1f, 7f8d30b17d1f, 80b0a523d830, 88b1afd48d25, 9350acaeab91, 98504aee61e9 (dirty tree), a2907b360876, a671b7d75f07, b23b6c2b6641, b57dad469115, d71a39edbe78, eeaf71f8d20e; date 2026-12-08; NVIDIA GeForce RTX 5090 on Linux-7.0.0-44-generic-x86_64-with-glibc2.43: python 3.13.13, torch_build 2.9.0+cu128, torchvision 0.24.0, timm 1.0.31, numpy 2.5.3, cuda_build 12.8 (102 files)
Deviations from PLAN.md: 
  - The gate ran on the RTX 5090 of Munish, not on the machine of Logan. Claude Code wrote the code of `src/lgt/` and `scripts/` on 2026-12-07; the code was not committed when the runs started, so each run record holds a hash of every code file.
  - Step 2 runs two training jobs at the same time, one for each form. The short run measured 2.7 GiB of GPU memory for one job before this choice.
  - A run that fails the participation ratio rule (P2) does not stop the gate. The failure is recorded under `runs/gate/rule_failed/` and the other runs continue. PLAN.md prompt 0, rule 8 says stop.
  - The PCA output is divided by one number, the standard deviation of the projected fit set, so that the stored float16 features have unit size. PLAN.md 5.3 does not state this.
  - On a GPU the frozen backbone runs in half precision. Step 0 fits the PCA and the probes on the same path.
  - Step 0 scenes show the robot in touch with the box in half of the cases and at a free pose in the other half. PLAN.md step 0 does not state the robot pose.
  - The offline data of seed s uses env seed 100 + s, so that it differs from the online episodes of the run with seed s.
  - The action generator of an evaluation has the seed env seed + 9,000,000. A reviewer found that with equal seeds the first policy noise repeats the random numbers that drew the start and the goal.
  - A map named `whitened` (a rotation between whitened latents, chosen without labels on the selection scenes) is reported next to `ridge`. It is in no rule of section 10. Reason: on the selection scenes of an early pair file the plain rotation read the box position at 0.5 m and a ridge map at 0.15 m, which is case E of section 11.4, and that case names whitening as the next test.
  - Before any swap ran, the position read of several map variants was inspected on the 1,000 selection scenes of one pair file made from unfinished checkpoints (pusher step 4,000, gripper step 5,000, arm on, seed 0). No report scene and no report seed was used. No rule and no primary map changed after this look.
  - The same-form pairs run in one direction only: seeds (0,1), (1,2), (0,2) with the lower seed as the donor.
  - Rule G1 uses the report seeds 3000 to 3005, as PLAN.md step 3 states. So the runs that enter the swap test are judged on the same episodes that give the `native` success. This makes retention conservative.
  - The body model has an error floor near 0.35 for the pusher, because the touch flag flips in 45 percent of the scripted transitions and proprioception cannot predict it.
  - The P2 threshold is 2, not 4 (PLAN.md section 15, decision 3; decided by Munish on 2026-12-07 before any swap ran).
  - The world model target is the live encoder with a stop-gradient, not the Polyak copy (PLAN.md section 15, decision 4; decided by Munish on 2026-12-07). All 18 runs started again after this change; two finished runs and one unfinished run of the first version are in `runs/ema_*` and are in no table.
  - The own task of `ema_pusher_dinov2_on_s0` ran on the report seeds 3000 to 3005 before the restart (search success 0.971). The decision to restart did not use this number.
  - The same-form pairs leave out the maps random, shuffled, and oracle and the second variant, to save GPU time. Rule Q3 needs rotation_k, mean, and native only.
  - The code was committed and pushed on 2026-12-07 near 15:20, while the gate ran. No code file changed in that commit. The runs before it record commit 98504ae with a dirty tree, and the runs after it record a later commit. The file hashes in each record show that the code is the same.
  - On 2026-12-07 the world latents of the six seed 0 checkpoints (both forms; arms on, off, and on_nc) were probed on 3,000 fresh scenes (seed 4242) on the CPU, before the registered step 4 ran. The look read the box position, the box angle, and the robot position with a linear and an MLP probe, the canonical correlations between the two robots, and the position through a ridge map. It used no report scene, no report seed, and no swap. No rule and no map changed after this look. Three more reads (controls under a linear map, the number of paired scenes, an alignment with no paired scene) used the pair file of the `ema_` runs, which is in no table.
  - On 2026-12-07 a second early look used the seed 0 checkpoints of the arms on and off on the CPU: the world model of robot A rolled 5 to 40 steps ahead on scripted episodes (sim seed 777), and the position was read from the predicted latent through a ridge map fitted on 2,000 fresh scenes (seed 4242). It used no report scene, no report seed, and no swap. No rule and no map changed after this look.
  - On 2026-12-07 Munish approved two tests outside the registered plan, while stage 4 of the gate ran. Their code is in `explore/`, their files are in `explore/runs/` and `explore/out/`, and they are in no table of the report. Test 1 (`explore/imagined_closed_loop.py`): a recipient acts toward a goal latent that the world model of the donor predicted 20 or 40 steps ahead, with the checkpoints of the arms on and off, env seeds 5000 and 5001, and a ridge map from 2,000 fresh scenes (seed 4242). Test 2 (`explore/run_scrambled.py`): four new seed 0 runs (both forms, arms on and off) train on features that pass through a fixed nonlinear scramble for each backbone; nothing of these runs is below `runs/`. Both tests use no report seed and no selection seed. They share the GPU with the gate, so the gate takes longer. No rule and no map changed.
  - unit train_gripper_on_nc_s2 ran and failed its pass rule; log runs/gate/logs/train_gripper_on_nc_s2.log
```

## 11.2 Criteria

| Criterion | Value | Threshold | Pass or fail | File |
|---|---|---|---|---|
| P0 | pusher dinov2 G=4: box 0.0468 m; gripper siglip G=4: box 0.059 m | step 0 passes (MLP box median <= 0.10 m) for two different backbones | pass | step0/choice.json, step0/<form>_<bb>.json |
| P1 | smallest success 0.965 | every form, seed, and noise value succeeds in at least 0.90 | pass | step1/result.json |
| P2 on | 6 of 6 runs pass | all 6 runs finish, participation ratio >= 2 | pass | runs/<form>_<bb>_on_s<seed>/metrics.json |
| P3 on | 6 of 6 runs pass | rule G1: search success >= 0.70 in all 6 runs | pass | runs/<form>_<bb>_on_s<seed>/own_task.json |
| P2 off | 6 of 6 runs pass | all 6 runs finish, participation ratio >= 2 | pass | runs/<form>_<bb>_off_s<seed>/metrics.json |
| P3 off | 6 of 6 runs pass | rule G1: search success >= 0.70 in all 6 runs | pass | runs/<form>_<bb>_off_s<seed>/own_task.json |
| P2 on_nc | 1 of 6 runs fail: gripper_siglip_on_nc_s2 participation ratio 1.58 | all 6 runs finish, participation ratio >= 2 | fail | runs/<form>_<bb>_on_nc_s<seed>/metrics.json |
| P3 on_nc | 6 of 6 runs pass | rule G1: search success >= 0.70 in all 6 runs | pass | runs/<form>_<bb>_on_nc_s<seed>/own_task.json |
| match pusher | search success on 0.959, off 0.947; participation ratio on 6.86, off 4.91 | search success of on and off within 0.05, participation ratio within a factor of 2 | pass | runs/<form>_<bb>_{on,off}_s<seed>/own_task.json, metrics.json |
| match gripper | search success on 0.958, off 0.998; participation ratio on 2.57, off 2.61 | search success of on and off within 0.05, participation ratio within a factor of 2 | pass | runs/<form>_<bb>_{on,off}_s<seed>/own_task.json, metrics.json |
| H1 on d | 6 | interval of d above zero in 6 of 6 pairs (pass rule) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on d, fail rule | 6 | interval of d above zero in at least 4 of 6 pairs (else fail) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on retention | 0.527 | median retention over the 6 pairs >= 0.5 (pass rule) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on retention | 0.527 | median retention over the 6 pairs >= 0.7 (strong pass rule) | fail | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on retention | 0.527 | median retention over the 6 pairs >= 0.25 (else fail) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on position read | 7.371 | position read of rotation_k <= 2 x native in all 6 pairs (pass rule) | fail | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q1 on | identity under the H1 rule: fail | identity meets the H1 pass rule | false | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q2 on | median over pairs: raw features 0.423 m, z_w rotation 0.411 m | raw-feature rotation within 20 percent of the z_w rotation | true | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q3 on | median retention: same-form 0.829, cross-form 0.527 | within 0.05 | false | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q4 on | median search success: oracle 0.975, rotation_k 0.513 | within 0.03 | false | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 off d | 6 | interval of d above zero in 6 of 6 pairs (pass rule) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 off d, fail rule | 6 | interval of d above zero in at least 4 of 6 pairs (else fail) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 off retention | 0.463 | median retention over the 6 pairs >= 0.5 (pass rule) | fail | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 off retention | 0.463 | median retention over the 6 pairs >= 0.7 (strong pass rule) | fail | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 off retention | 0.463 | median retention over the 6 pairs >= 0.25 (else fail) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 off position read | 6.512 | position read of rotation_k <= 2 x native in all 6 pairs (pass rule) | fail | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q1 off | identity under the H1 rule: fail | identity meets the H1 pass rule | false | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q2 off | median over pairs: raw features 0.423 m, z_w rotation 0.513 m | raw-feature rotation within 20 percent of the z_w rotation | true | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q3 off | median retention: same-form 0.758, cross-form 0.463 | within 0.05 | false | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q4 off | median search success: oracle 0.981, rotation_k 0.497 | within 0.03 | false | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on_nc d | 6 | interval of d above zero in 6 of 6 pairs (pass rule) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on_nc d, fail rule | 6 | interval of d above zero in at least 4 of 6 pairs (else fail) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on_nc retention | 0.508 | median retention over the 6 pairs >= 0.5 (pass rule) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on_nc retention | 0.508 | median retention over the 6 pairs >= 0.7 (strong pass rule) | fail | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on_nc retention | 0.508 | median retention over the 6 pairs >= 0.25 (else fail) | pass | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H1 on_nc position read | 26.844 | position read of rotation_k <= 2 x native in all 6 pairs (pass rule) | fail | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q1 on_nc | identity under the H1 rule: fail | identity meets the H1 pass rule | false | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q2 on_nc | median over pairs: raw features 0.423 m, z_w rotation 0.518 m | raw-feature rotation within 20 percent of the z_w rotation | true | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q3 on_nc | median retention: same-form 0.839, cross-form 0.508 | within 0.05 | false | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| Q4 on_nc | median search success: oracle 0.990, rotation_k 0.544 | within 0.03 | false | swap/<donor>__to__<recipient>.pt, align/<A>__<B>.json |
| H2 r search | 0.058, -0.052, 0.093, -0.039, 0.128, 0.035 | r above zero in all 6 pairs with the search | fail | swap/<donor>__to__<recipient>.pt of arms on and off |
| H2 r mean | 0.056, -0.053, 0.072, 0.123, 0.147, -0.230 | r above zero in all 6 pairs with the mean action | fail | swap/<donor>__to__<recipient>.pt of arms on and off |
| H2 r k4 | 0.067, -0.023, 0.130, -0.020, 0.146, 0.053 | r above zero in all 6 pairs at k = 4 | fail | swap/<donor>__to__<recipient>.pt of arms on and off |
| H2 interval | 0.037 [0.024, 0.051] | interval of the mean of r over the 6 pairs above zero | pass | swap/*.pt of arms on and off |

## 11.3 Detail tables

### 1. Step 0

| Form | Backbone | G | box ridge median | box ridge p90 | box MLP median | box MLP p90 | robot ridge median | robot ridge p90 | robot MLP median | robot MLP p90 | Pass | Chosen G |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gripper | siglip | 4 | 0.094 | 0.176 | 0.059 | 0.114 | 0.253 | 0.483 | 0.123 | 0.248 | true | chosen |
| gripper | siglip | 8 | 0.080 | 0.147 | 0.051 | 0.098 | 0.212 | 0.397 | 0.103 | 0.212 | true |  |
| pusher | dinov2 | 4 | 0.046 | 0.089 | 0.047 | 0.092 | 0.147 | 0.284 | 0.108 | 0.217 | true | chosen |
| pusher | dinov2 | 8 | 0.038 | 0.077 | 0.047 | 0.089 | 0.119 | 0.236 | 0.101 | 0.200 | true |  |

### 2. Step 1

| Form | Seed | Noise | Success | Pass |
|---|---|---|---|---|
| pusher | 0 | 0.000 | 0.965 | true |
| pusher | 0 | 0.200 | 0.992 | true |
| pusher | 1 | 0.000 | 0.984 | true |
| pusher | 1 | 0.200 | 0.996 | true |
| pusher | 2 | 0.000 | 0.984 | true |
| pusher | 2 | 0.200 | 0.988 | true |
| pusher | 3 | 0.000 | 0.977 | true |
| pusher | 3 | 0.200 | 0.984 | true |
| gripper | 0 | 0.000 | 1.000 | true |
| gripper | 0 | 0.200 | 1.000 | true |
| gripper | 1 | 0.000 | 1.000 | true |
| gripper | 1 | 0.200 | 1.000 | true |
| gripper | 2 | 0.000 | 1.000 | true |
| gripper | 2 | 0.200 | 1.000 | true |
| gripper | 3 | 0.000 | 1.000 | true |
| gripper | 3 | 0.200 | 1.000 | true |

### 3. Training (participation, std, and world model error at the saved checkpoint)

| Form | Arm | Seed | Finished | Final eval success | Best eval success | Best step | Participation | Smallest z_w std | final q | final wm_b | final wm_w | final clone | final pi | final alpha | wm err 1 | wm err 2 | wm err 4 | P2 rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pusher | on | 0 | true | 0.559 | 0.660 | 11000 | 7.786 | 0.174 | 0.002 | 0.020 | 0.005 | 0.042 | -0.611 | 4.707 | 0.004 | 0.006 | 0.011 | true |
| pusher | on | 1 | true | 0.629 | 0.715 | 10000 | 6.577 | 0.241 | 0.001 | 0.029 | 0.004 | 0.052 | -0.606 | -2.073 | 0.005 | 0.008 | 0.013 | true |
| pusher | on | 2 | true | 0.727 | 0.727 | 12000 | 6.225 | 0.219 | 0.001 | 0.023 | 0.004 | 0.042 | -0.582 | 6.789 | 0.004 | 0.006 | 0.011 | true |
| pusher | off | 0 | true | 0.504 | 0.660 | 10500 | 5.255 | 0.216 | 0.002 | 0.017 | 0.011 | 0.037 | -0.602 | 5.333 | 0.011 | 0.017 | 0.026 | true |
| pusher | off | 1 | true | 0.613 | 0.613 | 12000 | 4.444 | 0.130 | 0.002 | 0.023 | 0.010 | 0.050 | -0.607 | 0.881 | 0.009 | 0.014 | 0.022 | true |
| pusher | off | 2 | true | 0.496 | 0.520 | 11500 | 5.025 | 0.181 | 0.003 | 0.016 | 0.010 | 0.036 | -0.579 | 0.948 | 0.009 | 0.015 | 0.025 | true |
| pusher | on_nc | 0 | true | 0.754 | 0.754 | 12000 | 2.901 | 0.137 | 0.001 | 0.005 | 0.000 | 0.055 | -0.616 | 0.388 | 0.000 | 0.000 | 0.001 | true |
| pusher | on_nc | 1 | true | 0.773 | 0.891 | 9000 | 2.989 | 0.169 | 0.001 | 0.003 | 0.000 | 0.073 | -0.628 | -3.427 | 0.001 | 0.001 | 0.001 | true |
| pusher | on_nc | 2 | true | 0.785 | 0.801 | 11000 | 3.171 | 0.214 | 0.001 | 0.003 | 0.000 | 0.048 | -0.604 | 1.401 | 0.000 | 0.001 | 0.001 | true |
| gripper | on | 0 | true | 1.000 | 1.000 | 12000 | 2.486 | 0.115 | 0.000 | 0.000 | 0.001 | 0.024 | -0.794 | -1.732 | 0.001 | 0.001 | 0.001 | true |
| gripper | on | 1 | true | 0.996 | 1.000 | 11500 | 2.703 | 0.097 | 0.000 | 0.001 | 0.001 | 0.024 | -0.781 | 0.118 | 0.001 | 0.001 | 0.002 | true |
| gripper | on | 2 | true | 0.996 | 1.000 | 11000 | 2.528 | 0.095 | 0.000 | 0.000 | 0.001 | 0.022 | -0.795 | -1.943 | 0.001 | 0.001 | 0.002 | true |
| gripper | off | 0 | true | 0.996 | 1.000 | 11500 | 2.528 | 0.088 | 0.000 | 0.001 | 0.003 | 0.024 | -0.800 | -1.399 | 0.003 | 0.004 | 0.005 | true |
| gripper | off | 1 | true | 1.000 | 1.000 | 12000 | 2.442 | 0.082 | 0.000 | 0.001 | 0.002 | 0.022 | -0.804 | 2.904 | 0.002 | 0.003 | 0.004 | true |
| gripper | off | 2 | true | 1.000 | 1.000 | 12000 | 2.848 | 0.168 | 0.001 | 0.001 | 0.005 | 0.021 | -0.805 | 0.041 | 0.006 | 0.008 | 0.011 | true |
| gripper | on_nc | 0 | true | 0.996 | 1.000 | 11500 | 2.580 | 0.181 | 0.000 | 0.001 | 0.000 | 0.023 | -0.801 | 0.166 | 0.000 | 0.001 | 0.001 | true |
| gripper | on_nc | 1 | true | 1.000 | 1.000 | 12000 | 2.023 | 0.124 | 0.000 | 0.002 | 0.001 | 0.028 | -0.789 | -1.004 | 0.000 | 0.001 | 0.001 | true |
| gripper | on_nc | 2 | true | 1.000 | 1.000 | 12000 | 1.581 | 0.110 | 0.000 | 0.001 | 0.001 | 0.026 | -0.802 | -0.027 | 0.001 | 0.001 | 0.002 | false |

### 4. Own task (success [95 percent interval])

| Form | Arm | Seed | Mean action | Sampled policy | Search | Episodes | G1 |
|---|---|---|---|---|---|---|---|
| pusher | on | 0 | 0.672 [0.648, 0.695] | 0.942 [0.930, 0.954] | 0.939 [0.927, 0.951] | 1536 | true |
| pusher | on | 1 | 0.766 [0.745, 0.786] | 0.963 [0.953, 0.972] | 0.962 [0.952, 0.971] | 1536 | true |
| pusher | on | 2 | 0.736 [0.714, 0.758] | 0.979 [0.971, 0.985] | 0.975 [0.967, 0.982] | 1536 | true |
| pusher | off | 0 | 0.666 [0.642, 0.689] | 0.917 [0.904, 0.931] | 0.933 [0.920, 0.945] | 1536 | true |
| pusher | off | 1 | 0.621 [0.597, 0.645] | 0.958 [0.947, 0.967] | 0.969 [0.961, 0.977] | 1536 | true |
| pusher | off | 2 | 0.558 [0.533, 0.582] | 0.911 [0.897, 0.924] | 0.939 [0.928, 0.951] | 1536 | true |
| pusher | on_nc | 0 | 0.785 [0.764, 0.805] | 0.983 [0.977, 0.989] | 0.977 [0.969, 0.984] | 1536 | true |
| pusher | on_nc | 1 | 0.869 [0.852, 0.885] | 0.970 [0.962, 0.979] | 0.951 [0.939, 0.961] | 1536 | true |
| pusher | on_nc | 2 | 0.785 [0.764, 0.805] | 0.954 [0.944, 0.964] | 0.961 [0.951, 0.970] | 1536 | true |
| gripper | on | 0 | 0.999 [0.998, 1.000] | 0.999 [0.998, 1.000] | 0.999 [0.998, 1.000] | 1536 | true |
| gripper | on | 1 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1536 | true |
| gripper | on | 2 | 1.000 [1.000, 1.000] | 0.998 [0.995, 1.000] | 0.874 [0.857, 0.890] | 1536 | true |
| gripper | off | 0 | 0.999 [0.998, 1.000] | 0.999 [0.998, 1.000] | 0.998 [0.995, 1.000] | 1536 | true |
| gripper | off | 1 | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.998 [0.995, 1.000] | 1536 | true |
| gripper | off | 2 | 0.999 [0.997, 1.000] | 0.999 [0.997, 1.000] | 0.997 [0.993, 0.999] | 1536 | true |
| gripper | on_nc | 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1536 | true |
| gripper | on_nc | 1 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1536 | true |
| gripper | on_nc | 2 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1536 | true |

### 5. Maps, offline (cross-form)

| Arm | Donor | Recipient | Map | Key | Position read median (p90), m | Value read rank correlation | Best-candidate agreement |
|---|---|---|---|---|---|---|---|
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | rotation_k | rotation_k2 | 0.455 (0.732) | 0.660 | 0.565 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | rotation | rotation_k31 | 0.528 (1.039) | 0.564 | 0.489 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | ridge | ridge | 0.106 (0.201) | 0.878 | 0.781 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | whitened | whitened | 0.104 (0.200) | 0.876 | 0.776 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | identity | identity | 2.536 (3.616) | 0.080 | 0.234 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | random | random | 1.412 (2.120) | 0.263 | 0.338 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | shuffled | shuffled_k2 | 1.267 (2.170) | 0.352 | 0.398 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | mean | mean | 1.268 (1.777) | 0.331 | 0.368 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | oracle | oracle | 0.032 (0.063) | 0.908 | 0.820 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | native | native | 0.062 (0.121) | 1.000 | 1.000 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | rotation_k | rotation_k2 | 0.376 (0.510) | 0.604 | 0.567 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | rotation | rotation_k31 | 0.412 (0.587) | 0.611 | 0.559 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | ridge | ridge | 0.097 (0.176) | 0.824 | 0.736 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | whitened | whitened | 0.099 (0.177) | 0.823 | 0.741 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | identity | identity | 1.752 (2.681) | 0.068 | 0.256 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | random | random | 1.194 (2.110) | 0.191 | 0.332 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | shuffled | shuffled_k2 | 1.747 (3.006) | 0.211 | 0.322 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | mean | mean | 1.283 (1.781) | 0.206 | 0.337 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | oracle | oracle | 0.100 (0.164) | 0.882 | 0.806 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | native | native | 0.078 (0.152) | 1.000 | 1.000 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | rotation_k | rotation_k2 | 0.422 (0.701) | 0.726 | 0.631 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | rotation | rotation_k31 | 0.403 (0.771) | 0.620 | 0.545 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | ridge | ridge | 0.110 (0.216) | 0.874 | 0.766 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | whitened | whitened | 0.110 (0.215) | 0.875 | 0.762 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | identity | identity | 1.738 (3.204) | 0.251 | 0.251 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | random | random | 1.340 (2.116) | 0.350 | 0.387 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | shuffled | shuffled_k2 | 1.468 (2.405) | 0.374 | 0.424 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | mean | mean | 1.292 (1.796) | 0.424 | 0.439 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | oracle | oracle | 0.040 (0.077) | 0.906 | 0.807 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | native | native | 0.059 (0.113) | 1.000 | 1.000 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | rotation_k | rotation_k4 | 0.442 (0.618) | 0.656 | 0.592 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | rotation | rotation_k31 | 0.487 (0.722) | 0.639 | 0.596 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | ridge | ridge | 0.101 (0.181) | 0.832 | 0.756 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | whitened | whitened | 0.102 (0.182) | 0.832 | 0.753 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | identity | identity | 1.838 (3.398) | 0.173 | 0.277 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | random | random | 1.554 (2.163) | 0.178 | 0.283 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | shuffled | shuffled_k4 | 1.664 (2.832) | 0.299 | 0.341 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | mean | mean | 1.283 (1.790) | 0.253 | 0.330 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | oracle | oracle | 0.075 (0.141) | 0.887 | 0.798 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | native | native | 0.078 (0.153) | 1.000 | 1.000 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | rotation_k | rotation_k3 | 0.315 (0.545) | 0.789 | 0.692 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | rotation | rotation_k31 | 0.391 (0.704) | 0.553 | 0.505 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | ridge | ridge | 0.105 (0.202) | 0.883 | 0.804 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | whitened | whitened | 0.105 (0.203) | 0.882 | 0.799 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | identity | identity | 2.758 (3.778) | 0.232 | 0.332 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | random | random | 1.345 (2.170) | 0.296 | 0.340 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | shuffled | shuffled_k3 | 1.513 (2.562) | 0.316 | 0.406 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | mean | mean | 1.270 (1.774) | 0.422 | 0.457 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | oracle | oracle | 0.040 (0.073) | 0.902 | 0.817 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | native | native | 0.058 (0.111) | 1.000 | 1.000 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | rotation_k | rotation_k6 | 0.393 (0.717) | 0.606 | 0.563 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | rotation | rotation_k31 | 0.409 (0.710) | 0.603 | 0.569 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | ridge | ridge | 0.098 (0.187) | 0.804 | 0.718 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | whitened | whitened | 0.098 (0.187) | 0.804 | 0.714 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | identity | identity | 1.810 (3.274) | 0.021 | 0.249 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | random | random | 0.798 (1.429) | 0.336 | 0.412 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | shuffled | shuffled_k6 | 1.640 (2.823) | 0.185 | 0.303 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | mean | mean | 1.267 (1.773) | 0.264 | 0.374 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | oracle | oracle | 0.068 (0.137) | 0.872 | 0.786 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | native | native | 0.076 (0.148) | 1.000 | 1.000 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | rotation_k | rotation_k3 | 0.429 (0.743) | 0.712 | 0.624 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | rotation | rotation_k31 | 0.628 (1.171) | 0.518 | 0.488 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | ridge | ridge | 0.120 (0.213) | 0.866 | 0.748 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | whitened | whitened | 0.118 (0.213) | 0.866 | 0.749 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | identity | identity | 1.768 (2.920) | 0.169 | 0.260 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | random | random | 1.453 (2.134) | 0.231 | 0.318 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | shuffled | shuffled_k3 | 1.437 (2.305) | 0.397 | 0.433 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | mean | mean | 1.278 (1.784) | 0.376 | 0.407 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | oracle | oracle | 0.038 (0.076) | 0.893 | 0.772 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | native | native | 0.072 (0.134) | 1.000 | 1.000 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | rotation_k | rotation_k3 | 0.472 (0.710) | 0.656 | 0.629 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | rotation | rotation_k31 | 0.535 (0.796) | 0.645 | 0.599 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | ridge | ridge | 0.112 (0.194) | 0.864 | 0.787 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | whitened | whitened | 0.113 (0.194) | 0.863 | 0.797 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | identity | identity | 2.064 (3.030) | 0.135 | 0.288 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | random | random | 1.227 (1.954) | 0.318 | 0.398 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | shuffled | shuffled_k3 | 1.815 (3.011) | 0.293 | 0.374 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | mean | mean | 1.277 (1.809) | 0.349 | 0.434 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | oracle | oracle | 0.103 (0.180) | 0.883 | 0.811 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | native | native | 0.102 (0.189) | 1.000 | 1.000 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | rotation_k | rotation_k2 | 0.439 (0.716) | 0.693 | 0.623 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | rotation | rotation_k31 | 0.437 (0.785) | 0.517 | 0.477 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | ridge | ridge | 0.118 (0.216) | 0.859 | 0.756 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | whitened | whitened | 0.117 (0.218) | 0.858 | 0.756 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | identity | identity | 2.810 (4.077) | -0.056 | 0.215 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | random | random | 1.180 (1.832) | 0.274 | 0.337 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | shuffled | shuffled_k2 | 1.297 (2.268) | 0.457 | 0.453 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | mean | mean | 1.268 (1.774) | 0.346 | 0.402 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | oracle | oracle | 0.034 (0.069) | 0.902 | 0.808 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | native | native | 0.067 (0.127) | 1.000 | 1.000 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | rotation_k | rotation_k2 | 0.453 (0.589) | 0.663 | 0.604 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | rotation | rotation_k31 | 0.500 (0.695) | 0.665 | 0.609 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | ridge | ridge | 0.090 (0.168) | 0.837 | 0.766 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | whitened | whitened | 0.092 (0.173) | 0.836 | 0.760 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | identity | identity | 2.791 (5.211) | 0.094 | 0.285 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | random | random | 1.521 (2.635) | 0.241 | 0.366 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | shuffled | shuffled_k2 | 1.768 (3.072) | 0.229 | 0.362 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | mean | mean | 1.278 (1.796) | 0.296 | 0.392 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | oracle | oracle | 0.071 (0.128) | 0.886 | 0.793 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | native | native | 0.097 (0.185) | 1.000 | 1.000 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | rotation_k | rotation_k3 | 0.356 (0.655) | 0.762 | 0.678 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | rotation | rotation_k31 | 0.527 (1.048) | 0.543 | 0.495 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | ridge | ridge | 0.128 (0.237) | 0.888 | 0.781 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | whitened | whitened | 0.126 (0.236) | 0.889 | 0.784 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | identity | identity | 1.313 (2.236) | -0.048 | 0.181 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | random | random | 1.268 (2.029) | 0.307 | 0.360 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | shuffled | shuffled_k3 | 1.346 (2.300) | 0.406 | 0.437 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | mean | mean | 1.283 (1.810) | 0.371 | 0.432 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | oracle | oracle | 0.037 (0.068) | 0.914 | 0.829 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | native | native | 0.068 (0.130) | 1.000 | 1.000 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | rotation_k | rotation_k3 | 0.435 (0.651) | 0.601 | 0.556 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | rotation | rotation_k31 | 0.470 (0.725) | 0.580 | 0.551 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | ridge | ridge | 0.115 (0.212) | 0.816 | 0.741 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | whitened | whitened | 0.112 (0.210) | 0.819 | 0.742 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | identity | identity | 1.996 (3.896) | 0.064 | 0.248 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | random | random | 1.364 (2.483) | 0.227 | 0.338 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | shuffled | shuffled_k3 | 1.662 (2.944) | 0.236 | 0.317 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | mean | mean | 1.279 (1.786) | 0.318 | 0.383 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | oracle | oracle | 0.084 (0.153) | 0.854 | 0.791 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | native | native | 0.103 (0.196) | 1.000 | 1.000 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | rotation_k | rotation_k4 | 0.314 (0.590) | 0.806 | 0.700 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | rotation | rotation_k31 | 0.330 (0.651) | 0.765 | 0.649 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | ridge | ridge | 0.074 (0.147) | 0.933 | 0.848 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | whitened | whitened | 0.074 (0.147) | 0.933 | 0.846 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | identity | identity | 2.441 (2.907) | 0.211 | 0.251 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | random | random | 1.697 (2.621) | 0.409 | 0.396 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | shuffled | shuffled_k4 | 1.702 (3.026) | 0.410 | 0.395 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | mean | mean | 1.272 (1.763) | 0.426 | 0.414 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | oracle | oracle | 0.034 (0.063) | 0.969 | 0.922 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | native | native | 0.048 (0.089) | 1.000 | 1.000 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | rotation_k | rotation_k2 | 0.366 (0.634) | 0.697 | 0.604 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | rotation | rotation_k31 | 0.311 (0.546) | 0.617 | 0.548 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | ridge | ridge | 0.068 (0.126) | 0.822 | 0.726 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | whitened | whitened | 0.068 (0.128) | 0.823 | 0.725 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | identity | identity | 1.624 (2.618) | -0.003 | 0.206 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | random | random | 1.728 (2.554) | 0.237 | 0.328 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | shuffled | shuffled_k2 | 1.788 (2.765) | 0.251 | 0.352 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | mean | mean | 1.274 (1.768) | 0.358 | 0.388 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | oracle | oracle | 0.049 (0.088) | 0.910 | 0.804 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | native | native | 0.050 (0.095) | 1.000 | 1.000 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | rotation_k | rotation_k4 | 0.715 (1.464) | 0.733 | 0.613 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | rotation | rotation_k31 | 0.758 (1.477) | 0.713 | 0.586 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | ridge | ridge | 0.092 (0.177) | 0.917 | 0.799 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | whitened | whitened | 0.093 (0.177) | 0.917 | 0.803 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | identity | identity | 2.099 (3.259) | 0.325 | 0.308 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | random | random | 1.295 (2.284) | 0.311 | 0.328 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | shuffled | shuffled_k4 | 1.644 (3.272) | 0.369 | 0.368 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | mean | mean | 1.270 (1.767) | 0.443 | 0.405 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | oracle | oracle | 0.042 (0.078) | 0.973 | 0.917 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | native | native | 0.050 (0.098) | 1.000 | 1.000 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | rotation_k | rotation_k2 | 0.398 (0.737) | 0.648 | 0.606 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | rotation | rotation_k31 | 0.405 (0.752) | 0.506 | 0.508 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | ridge | ridge | 0.072 (0.149) | 0.827 | 0.756 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | whitened | whitened | 0.074 (0.148) | 0.828 | 0.750 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | identity | identity | 1.443 (2.257) | 0.087 | 0.243 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | random | random | 1.181 (2.094) | 0.235 | 0.335 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | shuffled | shuffled_k2 | 1.851 (2.675) | 0.186 | 0.301 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | mean | mean | 1.273 (1.778) | 0.280 | 0.375 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | oracle | oracle | 0.040 (0.081) | 0.890 | 0.837 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | native | native | 0.057 (0.107) | 1.000 | 1.000 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | rotation_k | rotation_k31 | 1.317 (2.103) | 0.600 | 0.502 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | rotation | rotation_k31 | 1.317 (2.103) | 0.600 | 0.502 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | ridge | ridge | 0.082 (0.191) | 0.928 | 0.844 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | whitened | whitened | 0.081 (0.189) | 0.929 | 0.846 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | identity | identity | 2.029 (3.862) | 0.356 | 0.340 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | random | random | 1.257 (2.349) | 0.336 | 0.343 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | shuffled | shuffled_k31 | 2.499 (3.913) | 0.365 | 0.350 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | mean | mean | 1.268 (1.778) | 0.410 | 0.409 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | oracle | oracle | 0.040 (0.082) | 0.965 | 0.904 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | native | native | 0.049 (0.094) | 1.000 | 1.000 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | rotation_k | rotation_k2 | 0.571 (0.889) | 0.611 | 0.524 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | rotation | rotation_k31 | 0.632 (1.064) | 0.527 | 0.491 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | ridge | ridge | 0.069 (0.142) | 0.835 | 0.746 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | whitened | whitened | 0.069 (0.140) | 0.835 | 0.750 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | identity | identity | 1.469 (2.734) | 0.121 | 0.270 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | random | random | 1.669 (2.560) | 0.245 | 0.314 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | shuffled | shuffled_k2 | 1.632 (2.562) | 0.303 | 0.368 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | mean | mean | 1.276 (1.767) | 0.399 | 0.403 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | oracle | oracle | 0.044 (0.075) | 0.901 | 0.835 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | native | native | 0.054 (0.107) | 1.000 | 1.000 |

### 6. Swap (cross-form; success [95 percent interval])

| Arm | Donor | Recipient | Map | Search | Mean action | Retention, search | Retention, mean action | Chosen k | Scale s |
|---|---|---|---|---|---|---|---|---|---|
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | rotation_k | 0.354 [0.329, 0.378] | 0.342 [0.320, 0.367] | 0.300 [0.275, 0.325] | 0.292 [0.268, 0.318] | 2 | 0.887 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | rotation | 0.293 [0.270, 0.316] | 0.281 [0.258, 0.303] | 0.234 [0.210, 0.259] | 0.226 [0.202, 0.250] | 2 | 0.887 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | ridge | 0.986 [0.980, 0.992] | 0.985 [0.979, 0.991] | 0.986 [0.979, 0.992] | 0.985 [0.978, 0.991] | 2 | 0.887 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | whitened | 0.987 [0.981, 0.992] | 0.984 [0.978, 0.990] | 0.987 [0.980, 0.993] | 0.984 [0.977, 0.990] | 2 | 0.887 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | identity | 0.014 [0.008, 0.020] | 0.005 [0.002, 0.009] | -0.068 [-0.086, -0.052] | -0.071 [-0.087, -0.056] | 2 | 0.887 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | random | 0.059 [0.048, 0.072] | 0.059 [0.048, 0.071] | -0.019 [-0.034, -0.004] | -0.013 [-0.027, 0.001] | 2 | 0.887 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | shuffled | 0.104 [0.090, 0.120] | 0.102 [0.087, 0.117] | 0.030 [0.013, 0.047] | 0.033 [0.016, 0.050] | 2 | 0.887 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | mean | 0.077 [0.064, 0.090] | 0.071 [0.059, 0.084] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2 | 0.887 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | oracle | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.001 [1.000, 1.002] | 1.001 [1.000, 1.002] | 2 | 0.887 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | native | 0.999 [0.998, 1.000] | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2 | 0.887 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | rotation_k | 0.544 [0.520, 0.569] | 0.507 [0.481, 0.531] | 0.534 [0.504, 0.564] | 0.668 [0.619, 0.716] | 2 | 1.128 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | rotation | 0.561 [0.536, 0.585] | 0.520 [0.494, 0.544] | 0.554 [0.525, 0.584] | 0.694 [0.643, 0.744] | 2 | 1.128 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | ridge | 0.908 [0.894, 0.923] | 0.702 [0.680, 0.725] | 0.963 [0.945, 0.982] | 1.062 [1.011, 1.115] | 2 | 1.128 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | whitened | 0.902 [0.888, 0.917] | 0.702 [0.680, 0.725] | 0.956 [0.938, 0.974] | 1.062 [1.011, 1.116] | 2 | 1.128 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | identity | 0.023 [0.016, 0.031] | 0.068 [0.055, 0.081] | -0.080 [-0.100, -0.060] | -0.215 [-0.268, -0.166] | 2 | 1.128 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | random | 0.103 [0.088, 0.118] | 0.226 [0.205, 0.247] | 0.014 [-0.005, 0.031] | 0.103 [0.055, 0.149] | 2 | 1.128 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | shuffled | 0.154 [0.136, 0.172] | 0.150 [0.133, 0.169] | 0.074 [0.051, 0.096] | -0.048 [-0.094, -0.005] | 2 | 1.128 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | mean | 0.091 [0.077, 0.105] | 0.174 [0.156, 0.194] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2 | 1.128 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | oracle | 0.940 [0.928, 0.952] | 0.711 [0.688, 0.733] | 1.001 [0.984, 1.017] | 1.079 [1.028, 1.132] | 2 | 1.128 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | native | 0.939 [0.927, 0.951] | 0.672 [0.648, 0.695] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2 | 1.128 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | rotation_k | 0.463 [0.438, 0.488] | 0.440 [0.415, 0.465] | 0.423 [0.397, 0.450] | 0.399 [0.372, 0.425] | 2 | 0.877 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | rotation | 0.285 [0.262, 0.309] | 0.268 [0.246, 0.291] | 0.232 [0.207, 0.257] | 0.214 [0.190, 0.239] | 2 | 0.877 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | ridge | 0.993 [0.989, 0.997] | 0.990 [0.985, 0.995] | 0.993 [0.988, 0.997] | 0.990 [0.984, 0.994] | 2 | 0.877 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | whitened | 0.993 [0.988, 0.997] | 0.990 [0.984, 0.994] | 0.992 [0.987, 0.997] | 0.989 [0.983, 0.994] | 2 | 0.877 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | identity | 0.074 [0.061, 0.088] | 0.045 [0.035, 0.055] | 0.006 [-0.014, 0.025] | -0.026 [-0.045, -0.008] | 2 | 0.877 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | random | 0.077 [0.064, 0.091] | 0.069 [0.057, 0.082] | 0.009 [-0.007, 0.025] | 0.000 [-0.016, 0.015] | 2 | 0.877 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | shuffled | 0.090 [0.076, 0.104] | 0.085 [0.072, 0.100] | 0.022 [0.006, 0.039] | 0.017 [0.001, 0.034] | 2 | 0.877 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | mean | 0.069 [0.057, 0.082] | 0.069 [0.057, 0.082] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2 | 0.877 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | oracle | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2 | 0.877 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | native | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2 | 0.877 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | rotation_k | 0.605 [0.580, 0.630] | 0.597 [0.572, 0.621] | 0.583 [0.554, 0.612] | 0.727 [0.686, 0.768] | 4 | 1.140 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | rotation | 0.554 [0.529, 0.579] | 0.564 [0.540, 0.589] | 0.524 [0.494, 0.554] | 0.675 [0.634, 0.716] | 4 | 1.140 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | ridge | 0.943 [0.930, 0.954] | 0.747 [0.726, 0.769] | 0.978 [0.963, 0.993] | 0.971 [0.935, 1.007] | 4 | 1.140 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | whitened | 0.938 [0.925, 0.949] | 0.750 [0.729, 0.771] | 0.972 [0.956, 0.987] | 0.975 [0.939, 1.012] | 4 | 1.140 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | identity | 0.098 [0.083, 0.113] | 0.087 [0.074, 0.102] | -0.010 [-0.035, 0.015] | -0.097 [-0.136, -0.059] | 4 | 1.140 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | random | 0.098 [0.083, 0.113] | 0.145 [0.128, 0.163] | -0.009 [-0.026, 0.008] | -0.003 [-0.032, 0.026] | 4 | 1.140 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | shuffled | 0.135 [0.118, 0.152] | 0.148 [0.131, 0.166] | 0.033 [0.011, 0.055] | 0.001 [-0.033, 0.033] | 4 | 1.140 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | mean | 0.106 [0.090, 0.122] | 0.147 [0.130, 0.165] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4 | 1.140 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | oracle | 0.966 [0.957, 0.975] | 0.790 [0.770, 0.811] | 1.005 [0.994, 1.016] | 1.040 [1.005, 1.076] | 4 | 1.140 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | native | 0.962 [0.952, 0.971] | 0.766 [0.745, 0.786] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4 | 1.140 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | rotation_k | 0.482 [0.458, 0.507] | 0.564 [0.540, 0.589] | 0.519 [0.491, 0.547] | 0.534 [0.508, 0.560] | 3 | 1.008 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | rotation | 0.319 [0.296, 0.342] | 0.348 [0.324, 0.371] | 0.318 [0.290, 0.346] | 0.302 [0.275, 0.328] | 3 | 1.008 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | ridge | 0.862 [0.844, 0.879] | 0.993 [0.990, 0.997] | 0.986 [0.972, 0.999] | 0.993 [0.989, 0.997] | 3 | 1.008 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | whitened | 0.859 [0.842, 0.876] | 0.993 [0.988, 0.997] | 0.982 [0.969, 0.996] | 0.992 [0.987, 0.997] | 3 | 1.008 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | identity | 0.003 [0.001, 0.007] | 0.005 [0.002, 0.009] | -0.070 [-0.086, -0.055] | -0.065 [-0.080, -0.051] | 3 | 1.008 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | random | 0.044 [0.035, 0.055] | 0.058 [0.047, 0.070] | -0.019 [-0.033, -0.006] | -0.008 [-0.022, 0.006] | 3 | 1.008 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | shuffled | 0.066 [0.055, 0.079] | 0.073 [0.061, 0.086] | 0.008 [-0.007, 0.023] | 0.008 [-0.006, 0.021] | 3 | 1.008 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | mean | 0.060 [0.049, 0.072] | 0.066 [0.054, 0.078] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3 | 1.008 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | oracle | 0.869 [0.852, 0.886] | 1.000 [1.000, 1.000] | 0.994 [0.981, 1.007] | 1.000 [1.000, 1.000] | 3 | 1.008 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | native | 0.874 [0.857, 0.890] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 1.008 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | rotation_k | 0.604 [0.579, 0.628] | 0.474 [0.448, 0.499] | 0.570 [0.540, 0.599] | 0.543 [0.500, 0.586] | 6 | 0.992 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | rotation | 0.583 [0.558, 0.607] | 0.479 [0.454, 0.504] | 0.546 [0.516, 0.576] | 0.552 [0.509, 0.593] | 6 | 0.992 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | ridge | 0.977 [0.969, 0.984] | 0.717 [0.695, 0.740] | 1.002 [0.990, 1.013] | 0.966 [0.926, 1.008] | 6 | 0.992 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | whitened | 0.975 [0.967, 0.983] | 0.711 [0.688, 0.733] | 1.000 [0.989, 1.012] | 0.956 [0.917, 0.997] | 6 | 0.992 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | identity | 0.045 [0.035, 0.055] | 0.036 [0.027, 0.046] | -0.077 [-0.098, -0.056] | -0.219 [-0.261, -0.180] | 6 | 0.992 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | random | 0.244 [0.223, 0.266] | 0.230 [0.209, 0.251] | 0.154 [0.131, 0.176] | 0.118 [0.080, 0.155] | 6 | 0.992 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | shuffled | 0.135 [0.119, 0.153] | 0.148 [0.131, 0.166] | 0.028 [0.005, 0.051] | -0.024 [-0.062, 0.013] | 6 | 0.992 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | mean | 0.111 [0.096, 0.128] | 0.162 [0.144, 0.181] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 6 | 0.992 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | oracle | 0.984 [0.977, 0.990] | 0.767 [0.746, 0.788] | 1.010 [1.000, 1.020] | 1.053 [1.016, 1.093] | 6 | 0.992 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | native | 0.975 [0.967, 0.982] | 0.736 [0.714, 0.758] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 6 | 0.992 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | rotation_k | 0.295 [0.271, 0.318] | 0.291 [0.268, 0.314] | 0.242 [0.217, 0.266] | 0.236 [0.211, 0.261] | 3 | 1.233 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | rotation | 0.182 [0.163, 0.202] | 0.180 [0.161, 0.199] | 0.120 [0.096, 0.144] | 0.116 [0.092, 0.139] | 3 | 1.233 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | ridge | 0.988 [0.982, 0.993] | 0.988 [0.982, 0.993] | 0.989 [0.984, 0.995] | 0.987 [0.981, 0.993] | 3 | 1.233 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | whitened | 0.988 [0.982, 0.993] | 0.990 [0.984, 0.994] | 0.989 [0.983, 0.994] | 0.989 [0.984, 0.994] | 3 | 1.233 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | identity | 0.036 [0.027, 0.045] | 0.029 [0.020, 0.037] | -0.038 [-0.056, -0.020] | -0.047 [-0.065, -0.030] | 3 | 1.233 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | random | 0.065 [0.053, 0.077] | 0.053 [0.042, 0.064] | -0.006 [-0.021, 0.008] | -0.021 [-0.037, -0.006] | 3 | 1.233 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | shuffled | 0.084 [0.070, 0.098] | 0.081 [0.068, 0.095] | 0.014 [-0.003, 0.031] | 0.010 [-0.006, 0.026] | 3 | 1.233 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | mean | 0.071 [0.059, 0.085] | 0.072 [0.060, 0.086] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3 | 1.233 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | oracle | 0.997 [0.995, 0.999] | 1.000 [1.000, 1.000] | 0.999 [0.997, 1.001] | 1.001 [1.000, 1.002] | 3 | 1.233 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | native | 0.998 [0.995, 1.000] | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 1.233 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | rotation_k | 0.596 [0.572, 0.620] | 0.531 [0.507, 0.557] | 0.586 [0.556, 0.617] | 0.720 [0.667, 0.776] | 3 | 0.811 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | rotation | 0.538 [0.514, 0.563] | 0.492 [0.467, 0.516] | 0.516 [0.485, 0.547] | 0.638 [0.584, 0.693] | 3 | 0.811 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | ridge | 0.927 [0.913, 0.940] | 0.676 [0.653, 0.699] | 0.993 [0.977, 1.010] | 1.022 [0.969, 1.076] | 3 | 0.811 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | whitened | 0.936 [0.923, 0.948] | 0.666 [0.643, 0.689] | 1.003 [0.987, 1.020] | 1.000 [0.947, 1.054] | 3 | 0.811 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | identity | 0.010 [0.006, 0.016] | 0.000 [0.000, 0.000] | -0.132 [-0.155, -0.110] | -0.382 [-0.442, -0.329] | 3 | 0.811 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | random | 0.114 [0.098, 0.130] | 0.178 [0.158, 0.197] | -0.005 [-0.024, 0.014] | -0.014 [-0.054, 0.026] | 3 | 0.811 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | shuffled | 0.159 [0.141, 0.177] | 0.152 [0.134, 0.169] | 0.050 [0.025, 0.075] | -0.068 [-0.116, -0.022] | 3 | 0.811 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | mean | 0.118 [0.102, 0.134] | 0.184 [0.165, 0.204] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3 | 0.811 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | oracle | 0.944 [0.932, 0.956] | 0.709 [0.686, 0.731] | 1.014 [0.998, 1.031] | 1.089 [1.038, 1.144] | 3 | 0.811 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | native | 0.933 [0.920, 0.945] | 0.666 [0.642, 0.689] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 0.811 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | rotation_k | 0.382 [0.358, 0.406] | 0.374 [0.351, 0.398] | 0.331 [0.305, 0.356] | 0.327 [0.302, 0.352] | 2 | 1.360 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | rotation | 0.247 [0.225, 0.268] | 0.240 [0.218, 0.261] | 0.183 [0.159, 0.207] | 0.181 [0.157, 0.204] | 2 | 1.360 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | ridge | 0.991 [0.986, 0.995] | 0.984 [0.977, 0.990] | 0.992 [0.986, 0.998] | 0.984 [0.977, 0.990] | 2 | 1.360 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | whitened | 0.988 [0.982, 0.993] | 0.986 [0.980, 0.992] | 0.989 [0.983, 0.995] | 0.987 [0.980, 0.993] | 2 | 1.360 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | identity | 0.027 [0.020, 0.036] | 0.024 [0.017, 0.032] | -0.055 [-0.074, -0.038] | -0.051 [-0.068, -0.035] | 2 | 1.360 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | random | 0.083 [0.070, 0.098] | 0.077 [0.064, 0.091] | 0.006 [-0.009, 0.020] | 0.006 [-0.009, 0.021] | 2 | 1.360 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | shuffled | 0.105 [0.090, 0.120] | 0.095 [0.081, 0.109] | 0.030 [0.012, 0.047] | 0.025 [0.008, 0.043] | 2 | 1.360 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | mean | 0.078 [0.065, 0.092] | 0.072 [0.059, 0.085] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2 | 1.360 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | oracle | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.002 [1.000, 1.005] | 1.001 [1.000, 1.004] | 2 | 1.360 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | native | 0.998 [0.995, 1.000] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2 | 1.360 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | rotation_k | 0.648 [0.624, 0.673] | 0.443 [0.417, 0.467] | 0.622 [0.593, 0.650] | 0.604 [0.551, 0.657] | 2 | 0.735 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | rotation | 0.618 [0.594, 0.643] | 0.481 [0.456, 0.506] | 0.587 [0.558, 0.615] | 0.689 [0.635, 0.744] | 2 | 0.735 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | ridge | 0.960 [0.950, 0.969] | 0.600 [0.576, 0.626] | 0.989 [0.976, 1.003] | 0.954 [0.902, 1.009] | 2 | 0.735 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | whitened | 0.962 [0.952, 0.971] | 0.596 [0.572, 0.622] | 0.991 [0.978, 1.004] | 0.945 [0.892, 1.000] | 2 | 0.735 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | identity | 0.034 [0.025, 0.043] | 0.008 [0.004, 0.012] | -0.102 [-0.125, -0.080] | -0.361 [-0.421, -0.308] | 2 | 0.735 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | random | 0.137 [0.120, 0.155] | 0.174 [0.156, 0.194] | 0.020 [0.004, 0.036] | 0.009 [-0.033, 0.050] | 2 | 0.735 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | shuffled | 0.173 [0.154, 0.192] | 0.152 [0.134, 0.170] | 0.061 [0.038, 0.084] | -0.042 [-0.089, 0.004] | 2 | 0.735 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | mean | 0.120 [0.104, 0.137] | 0.171 [0.152, 0.189] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2 | 0.735 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | oracle | 0.966 [0.956, 0.975] | 0.626 [0.602, 0.650] | 0.996 [0.984, 1.008] | 1.010 [0.959, 1.065] | 2 | 0.735 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | native | 0.969 [0.961, 0.977] | 0.621 [0.597, 0.645] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2 | 0.735 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | rotation_k | 0.439 [0.414, 0.464] | 0.430 [0.405, 0.455] | 0.391 [0.364, 0.417] | 0.387 [0.360, 0.412] | 3 | 1.656 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | rotation | 0.215 [0.195, 0.236] | 0.215 [0.195, 0.236] | 0.146 [0.122, 0.170] | 0.154 [0.130, 0.178] | 3 | 1.656 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | ridge | 0.986 [0.980, 0.992] | 0.987 [0.981, 0.992] | 0.989 [0.983, 0.994] | 0.987 [0.981, 0.994] | 3 | 1.656 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | whitened | 0.986 [0.980, 0.992] | 0.982 [0.975, 0.988] | 0.989 [0.982, 0.994] | 0.982 [0.974, 0.989] | 3 | 1.656 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | identity | 0.044 [0.033, 0.054] | 0.029 [0.021, 0.038] | -0.042 [-0.061, -0.024] | -0.046 [-0.064, -0.030] | 3 | 1.656 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | random | 0.081 [0.068, 0.095] | 0.072 [0.060, 0.085] | -0.001 [-0.016, 0.014] | 0.000 [-0.013, 0.013] | 3 | 1.656 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | shuffled | 0.108 [0.093, 0.124] | 0.095 [0.081, 0.110] | 0.028 [0.011, 0.046] | 0.025 [0.008, 0.041] | 3 | 1.656 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | mean | 0.082 [0.069, 0.096] | 0.072 [0.060, 0.085] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3 | 1.656 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | oracle | 0.996 [0.993, 0.999] | 1.000 [1.000, 1.000] | 0.999 [0.997, 1.001] | 1.001 [1.000, 1.004] | 3 | 1.656 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | native | 0.997 [0.993, 0.999] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 1.656 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | rotation_k | 0.554 [0.529, 0.579] | 0.474 [0.449, 0.499] | 0.535 [0.502, 0.567] | 0.773 [0.708, 0.842] | 3 | 0.604 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | rotation | 0.544 [0.519, 0.569] | 0.451 [0.426, 0.477] | 0.522 [0.490, 0.554] | 0.712 [0.647, 0.780] | 3 | 0.604 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | ridge | 0.937 [0.924, 0.949] | 0.545 [0.520, 0.570] | 0.997 [0.980, 1.014] | 0.965 [0.904, 1.031] | 3 | 0.604 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | whitened | 0.943 [0.931, 0.954] | 0.536 [0.511, 0.561] | 1.004 [0.987, 1.021] | 0.940 [0.879, 1.006] | 3 | 0.604 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | identity | 0.027 [0.020, 0.036] | 0.012 [0.007, 0.018] | -0.101 [-0.124, -0.079] | -0.473 [-0.555, -0.401] | 3 | 0.604 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | random | 0.094 [0.080, 0.109] | 0.146 [0.129, 0.164] | -0.020 [-0.040, 0.000] | -0.111 [-0.165, -0.060] | 3 | 0.604 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | shuffled | 0.148 [0.130, 0.165] | 0.146 [0.129, 0.164] | 0.045 [0.020, 0.069] | -0.111 [-0.177, -0.050] | 3 | 0.604 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | mean | 0.111 [0.096, 0.127] | 0.188 [0.169, 0.207] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3 | 0.604 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | oracle | 0.954 [0.944, 0.964] | 0.552 [0.528, 0.576] | 1.018 [1.002, 1.034] | 0.984 [0.923, 1.049] | 3 | 0.604 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | native | 0.939 [0.928, 0.951] | 0.558 [0.533, 0.582] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 0.604 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | rotation_k | 0.783 [0.762, 0.803] | 0.783 [0.763, 0.803] | 0.765 [0.743, 0.787] | 0.767 [0.745, 0.789] | 4 | 1.005 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | rotation | 0.729 [0.707, 0.751] | 0.725 [0.703, 0.747] | 0.707 [0.682, 0.731] | 0.705 [0.681, 0.728] | 4 | 1.005 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | ridge | 0.997 [0.995, 0.999] | 0.996 [0.993, 0.999] | 0.997 [0.994, 0.999] | 0.996 [0.992, 0.999] | 4 | 1.005 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | whitened | 0.997 [0.995, 0.999] | 0.995 [0.992, 0.999] | 0.997 [0.994, 0.999] | 0.995 [0.991, 0.999] | 4 | 1.005 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | identity | 0.070 [0.057, 0.083] | 0.065 [0.053, 0.077] | -0.006 [-0.027, 0.013] | -0.005 [-0.025, 0.014] | 4 | 1.005 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | random | 0.077 [0.064, 0.091] | 0.066 [0.054, 0.078] | 0.002 [-0.012, 0.016] | -0.004 [-0.018, 0.009] | 4 | 1.005 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | shuffled | 0.130 [0.113, 0.147] | 0.126 [0.109, 0.143] | 0.059 [0.039, 0.078] | 0.060 [0.040, 0.080] | 4 | 1.005 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | mean | 0.076 [0.063, 0.089] | 0.070 [0.057, 0.083] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4 | 1.005 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | oracle | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4 | 1.005 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | native | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4 | 1.005 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | rotation_k | 0.626 [0.602, 0.650] | 0.320 [0.296, 0.342] | 0.590 [0.560, 0.619] | 0.354 [0.321, 0.385] | 2 | 0.995 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | rotation | 0.544 [0.519, 0.569] | 0.335 [0.312, 0.359] | 0.494 [0.463, 0.524] | 0.376 [0.341, 0.409] | 2 | 0.995 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | ridge | 0.971 [0.962, 0.980] | 0.697 [0.674, 0.719] | 0.994 [0.984, 1.004] | 0.878 [0.850, 0.905] | 2 | 0.995 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | whitened | 0.970 [0.961, 0.979] | 0.695 [0.672, 0.719] | 0.992 [0.982, 1.003] | 0.876 [0.848, 0.904] | 2 | 0.995 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | identity | 0.008 [0.004, 0.012] | 0.010 [0.006, 0.016] | -0.134 [-0.157, -0.113] | -0.076 [-0.095, -0.058] | 2 | 0.995 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | random | 0.091 [0.077, 0.106] | 0.054 [0.043, 0.065] | -0.037 [-0.055, -0.018] | -0.015 [-0.033, 0.001] | 2 | 0.995 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | shuffled | 0.085 [0.071, 0.098] | 0.055 [0.044, 0.067] | -0.044 [-0.067, -0.022] | -0.014 [-0.033, 0.006] | 2 | 0.995 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | mean | 0.122 [0.106, 0.139] | 0.065 [0.053, 0.077] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2 | 0.995 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | oracle | 0.979 [0.972, 0.986] | 0.780 [0.758, 0.801] | 1.003 [0.995, 1.012] | 0.994 [0.975, 1.012] | 2 | 0.995 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | native | 0.977 [0.969, 0.984] | 0.785 [0.764, 0.805] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2 | 0.995 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | rotation_k | 0.469 [0.444, 0.493] | 0.467 [0.443, 0.493] | 0.427 [0.400, 0.454] | 0.429 [0.402, 0.457] | 4 | 0.915 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | rotation | 0.464 [0.439, 0.489] | 0.457 [0.433, 0.482] | 0.422 [0.394, 0.449] | 0.418 [0.391, 0.446] | 4 | 0.915 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | ridge | 0.988 [0.982, 0.993] | 0.986 [0.980, 0.992] | 0.987 [0.981, 0.993] | 0.985 [0.979, 0.991] | 4 | 0.915 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | whitened | 0.989 [0.984, 0.994] | 0.986 [0.980, 0.992] | 0.988 [0.982, 0.994] | 0.985 [0.979, 0.991] | 4 | 0.915 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | identity | 0.059 [0.048, 0.072] | 0.023 [0.016, 0.031] | -0.015 [-0.032, 0.003] | -0.047 [-0.064, -0.032] | 4 | 0.915 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | random | 0.066 [0.055, 0.079] | 0.050 [0.040, 0.061] | -0.007 [-0.020, 0.006] | -0.018 [-0.032, -0.005] | 4 | 0.915 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | shuffled | 0.118 [0.102, 0.135] | 0.114 [0.098, 0.130] | 0.049 [0.030, 0.069] | 0.050 [0.030, 0.070] | 4 | 0.915 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | mean | 0.073 [0.060, 0.087] | 0.067 [0.055, 0.080] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4 | 0.915 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | oracle | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4 | 0.915 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | native | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4 | 0.915 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | rotation_k | 0.620 [0.595, 0.644] | 0.510 [0.485, 0.535] | 0.598 [0.569, 0.628] | 0.521 [0.487, 0.554] | 2 | 1.093 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | rotation | 0.403 [0.378, 0.427] | 0.309 [0.286, 0.332] | 0.335 [0.304, 0.365] | 0.253 [0.219, 0.287] | 2 | 1.093 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | ridge | 0.949 [0.938, 0.960] | 0.842 [0.824, 0.860] | 0.998 [0.984, 1.013] | 0.964 [0.941, 0.989] | 2 | 1.093 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | whitened | 0.944 [0.932, 0.956] | 0.842 [0.823, 0.859] | 0.992 [0.978, 1.006] | 0.964 [0.940, 0.987] | 2 | 1.093 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | identity | 0.063 [0.051, 0.076] | 0.109 [0.094, 0.126] | -0.077 [-0.102, -0.054] | -0.013 [-0.043, 0.016] | 2 | 1.093 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | random | 0.155 [0.137, 0.173] | 0.138 [0.121, 0.156] | 0.034 [0.009, 0.058] | 0.025 [0.001, 0.050] | 2 | 1.093 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | shuffled | 0.087 [0.074, 0.102] | 0.094 [0.079, 0.109] | -0.048 [-0.073, -0.024] | -0.034 [-0.060, -0.008] | 2 | 1.093 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | mean | 0.127 [0.111, 0.144] | 0.119 [0.103, 0.135] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2 | 1.093 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | oracle | 0.956 [0.945, 0.965] | 0.883 [0.867, 0.899] | 1.006 [0.993, 1.020] | 1.019 [1.002, 1.037] | 2 | 1.093 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | native | 0.951 [0.939, 0.961] | 0.869 [0.852, 0.885] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | rotation_k | 0.357 [0.334, 0.382] | 0.339 [0.315, 0.363] | 0.303 [0.275, 0.331] | 0.286 [0.259, 0.313] | 31 | 1.167 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | rotation | 0.357 [0.334, 0.382] | 0.339 [0.315, 0.363] | 0.303 [0.275, 0.331] | 0.286 [0.259, 0.313] | 31 | 1.167 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | ridge | 0.984 [0.977, 0.990] | 0.986 [0.980, 0.992] | 0.982 [0.975, 0.989] | 0.985 [0.979, 0.991] | 31 | 1.167 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | whitened | 0.983 [0.977, 0.989] | 0.986 [0.980, 0.992] | 0.982 [0.974, 0.988] | 0.985 [0.979, 0.991] | 31 | 1.167 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | identity | 0.079 [0.066, 0.093] | 0.068 [0.055, 0.081] | 0.001 [-0.016, 0.018] | -0.006 [-0.025, 0.012] | 31 | 1.167 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | random | 0.070 [0.058, 0.083] | 0.068 [0.055, 0.081] | -0.008 [-0.023, 0.006] | -0.006 [-0.022, 0.009] | 31 | 1.167 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | shuffled | 0.102 [0.087, 0.117] | 0.093 [0.079, 0.108] | 0.025 [0.006, 0.045] | 0.021 [0.002, 0.040] | 31 | 1.167 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | mean | 0.078 [0.065, 0.092] | 0.074 [0.061, 0.087] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 31 | 1.167 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | oracle | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 31 | 1.167 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | native | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 31 | 1.167 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | rotation_k | 0.448 [0.423, 0.473] | 0.373 [0.349, 0.397] | 0.382 [0.353, 0.411] | 0.391 [0.358, 0.426] | 2 | 0.857 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | rotation | 0.351 [0.327, 0.375] | 0.209 [0.189, 0.229] | 0.266 [0.238, 0.294] | 0.148 [0.116, 0.181] | 2 | 0.857 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | ridge | 0.941 [0.928, 0.952] | 0.748 [0.726, 0.770] | 0.976 [0.962, 0.990] | 0.946 [0.919, 0.975] | 2 | 0.857 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | whitened | 0.936 [0.924, 0.948] | 0.751 [0.729, 0.772] | 0.970 [0.956, 0.985] | 0.951 [0.923, 0.979] | 2 | 0.857 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | identity | 0.113 [0.097, 0.129] | 0.098 [0.083, 0.112] | -0.021 [-0.047, 0.004] | -0.016 [-0.046, 0.012] | 2 | 0.857 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | random | 0.094 [0.079, 0.109] | 0.061 [0.049, 0.072] | -0.044 [-0.067, -0.020] | -0.071 [-0.097, -0.046] | 2 | 0.857 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | shuffled | 0.106 [0.091, 0.122] | 0.107 [0.092, 0.123] | -0.029 [-0.055, -0.004] | -0.002 [-0.031, 0.027] | 2 | 0.857 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | mean | 0.130 [0.113, 0.147] | 0.109 [0.093, 0.124] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2 | 0.857 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | oracle | 0.968 [0.959, 0.977] | 0.793 [0.773, 0.812] | 1.009 [0.998, 1.019] | 1.013 [0.992, 1.033] | 2 | 0.857 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | native | 0.961 [0.951, 0.970] | 0.785 [0.764, 0.805] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2 | 0.857 |

### 7. Retention against k (search)

| Arm | Donor | Recipient | k=2 | k=3 | k=4 | k=6 | k=8 | k=16 | k=31 |
|---|---|---|---|---|---|---|---|---|---|
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | 0.300 [0.275, 0.325] | 0.289 [0.264, 0.314] | 0.277 [0.252, 0.302] | 0.265 [0.240, 0.289] | 0.273 [0.248, 0.298] | 0.242 [0.217, 0.267] | 0.234 [0.210, 0.259] |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | 0.534 [0.504, 0.564] | 0.543 [0.513, 0.574] | 0.534 [0.504, 0.565] | 0.544 [0.514, 0.574] | 0.543 [0.512, 0.573] | 0.554 [0.524, 0.584] | 0.554 [0.525, 0.584] |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | 0.423 [0.397, 0.450] | 0.403 [0.377, 0.430] | 0.388 [0.362, 0.414] | 0.341 [0.315, 0.366] | 0.299 [0.275, 0.325] | 0.248 [0.223, 0.273] | 0.232 [0.207, 0.257] |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | 0.517 [0.486, 0.548] | 0.526 [0.495, 0.556] | 0.583 [0.554, 0.612] | 0.578 [0.548, 0.607] | 0.540 [0.511, 0.570] | 0.548 [0.517, 0.577] | 0.524 [0.494, 0.554] |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | 0.494 [0.465, 0.522] | 0.519 [0.491, 0.547] | 0.494 [0.467, 0.522] | 0.402 [0.373, 0.430] | 0.370 [0.341, 0.398] | 0.329 [0.300, 0.358] | 0.318 [0.290, 0.346] |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | 0.549 [0.519, 0.579] | 0.549 [0.519, 0.578] | 0.572 [0.542, 0.601] | 0.570 [0.540, 0.599] | 0.570 [0.540, 0.599] | 0.558 [0.528, 0.587] | 0.546 [0.516, 0.576] |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | 0.235 [0.210, 0.260] | 0.242 [0.217, 0.266] | 0.209 [0.185, 0.234] | 0.192 [0.168, 0.217] | 0.148 [0.125, 0.173] | 0.141 [0.117, 0.165] | 0.120 [0.096, 0.144] |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | 0.565 [0.533, 0.596] | 0.586 [0.556, 0.617] | 0.557 [0.526, 0.588] | 0.551 [0.519, 0.583] | 0.530 [0.498, 0.561] | 0.504 [0.472, 0.536] | 0.516 [0.485, 0.547] |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | 0.331 [0.305, 0.356] | 0.309 [0.284, 0.335] | 0.258 [0.234, 0.283] | 0.265 [0.240, 0.289] | 0.230 [0.205, 0.254] | 0.185 [0.161, 0.209] | 0.183 [0.159, 0.207] |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | 0.622 [0.593, 0.650] | 0.611 [0.582, 0.640] | 0.603 [0.573, 0.632] | 0.594 [0.565, 0.623] | 0.586 [0.557, 0.615] | 0.587 [0.558, 0.616] | 0.587 [0.558, 0.615] |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | 0.379 [0.352, 0.405] | 0.391 [0.364, 0.417] | 0.348 [0.321, 0.375] | 0.234 [0.208, 0.260] | 0.214 [0.188, 0.239] | 0.147 [0.123, 0.172] | 0.146 [0.122, 0.170] |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | 0.518 [0.485, 0.550] | 0.535 [0.502, 0.567] | 0.519 [0.486, 0.552] | 0.506 [0.473, 0.538] | 0.497 [0.465, 0.529] | 0.515 [0.483, 0.548] | 0.522 [0.490, 0.554] |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | 0.707 [0.683, 0.731] | 0.726 [0.703, 0.749] | 0.765 [0.743, 0.787] | 0.709 [0.685, 0.733] | 0.712 [0.687, 0.736] | 0.708 [0.684, 0.731] | 0.707 [0.682, 0.731] |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | 0.590 [0.560, 0.619] | 0.473 [0.444, 0.503] | 0.494 [0.464, 0.524] | 0.496 [0.466, 0.526] | 0.495 [0.465, 0.526] | 0.492 [0.462, 0.521] | 0.494 [0.463, 0.524] |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | 0.380 [0.353, 0.408] | 0.378 [0.350, 0.406] | 0.427 [0.400, 0.454] | 0.407 [0.379, 0.434] | 0.404 [0.378, 0.432] | 0.417 [0.390, 0.444] | 0.422 [0.394, 0.449] |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | 0.598 [0.569, 0.628] | 0.355 [0.324, 0.385] | 0.313 [0.282, 0.343] | 0.313 [0.282, 0.343] | 0.324 [0.293, 0.355] | 0.321 [0.290, 0.351] | 0.335 [0.304, 0.365] |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | 0.285 [0.257, 0.312] | 0.278 [0.251, 0.305] | 0.275 [0.248, 0.303] | 0.292 [0.264, 0.319] | 0.287 [0.259, 0.314] | 0.304 [0.277, 0.332] | 0.303 [0.275, 0.331] |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | 0.382 [0.353, 0.411] | 0.251 [0.222, 0.279] | 0.251 [0.223, 0.279] | 0.263 [0.234, 0.290] | 0.263 [0.234, 0.291] | 0.264 [0.236, 0.293] | 0.266 [0.238, 0.294] |

### 8. Failure split of the swap (rotation_k, search)

| Arm | Donor | Recipient | Failed | Final distance of failures, median m | Share of failures within 0.6 m | Success, goal 1.0-1.5 m | Success, goal 1.5-2.0 m | Success, goal 2.0-2.5 m |
|---|---|---|---|---|---|---|---|---|
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | 993 of 1536 | 0.537 | 0.623 | 0.404 (n=698) | 0.340 (n=491) | 0.271 (n=347) |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | 700 of 1536 | 0.592 | 0.523 | 0.527 (n=698) | 0.599 (n=491) | 0.501 (n=347) |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | 825 of 1536 | 0.504 | 0.721 | 0.511 (n=698) | 0.444 (n=491) | 0.392 (n=347) |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | 607 of 1536 | 0.620 | 0.446 | 0.635 (n=698) | 0.652 (n=491) | 0.478 (n=347) |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | 795 of 1536 | 0.546 | 0.575 | 0.504 (n=698) | 0.468 (n=491) | 0.458 (n=347) |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | 609 of 1536 | 0.673 | 0.358 | 0.583 (n=698) | 0.656 (n=491) | 0.571 (n=347) |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | 1083 of 1536 | 0.597 | 0.508 | 0.341 (n=698) | 0.275 (n=491) | 0.231 (n=347) |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | 621 of 1536 | 0.657 | 0.399 | 0.574 (n=698) | 0.642 (n=491) | 0.573 (n=347) |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | 949 of 1536 | 0.544 | 0.638 | 0.415 (n=698) | 0.385 (n=491) | 0.311 (n=347) |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | 540 of 1536 | 0.620 | 0.454 | 0.666 (n=698) | 0.664 (n=491) | 0.591 (n=347) |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | 861 of 1536 | 0.540 | 0.618 | 0.477 (n=698) | 0.440 (n=491) | 0.363 (n=347) |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | 685 of 1536 | 0.700 | 0.324 | 0.556 (n=698) | 0.542 (n=491) | 0.568 (n=347) |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | 333 of 1536 | 0.618 | 0.456 | 0.746 (n=698) | 0.804 (n=491) | 0.827 (n=347) |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | 574 of 1536 | 0.591 | 0.528 | 0.666 (n=698) | 0.617 (n=491) | 0.559 (n=347) |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | 816 of 1536 | 0.911 | 0.167 | 0.440 (n=698) | 0.481 (n=491) | 0.510 (n=347) |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | 584 of 1536 | 0.640 | 0.423 | 0.668 (n=698) | 0.623 (n=491) | 0.519 (n=347) |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | 987 of 1536 | 1.044 | 0.088 | 0.287 (n=698) | 0.397 (n=491) | 0.444 (n=347) |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | 848 of 1536 | 0.744 | 0.265 | 0.519 (n=698) | 0.420 (n=491) | 0.346 (n=347) |

### 9. Body measures

Each run inside each pair file (probes on the report scenes):

| Arm | Run | z_w to box R2 | z_w to robot R2 | z_b to box R2 | z_b to robot R2 | Participation ratio | z_w box probe median m | File |
|---|---|---|---|---|---|---|---|---|
| on | pusher_dinov2_on_s0 | 0.994 | 0.969 | 0.352 | 0.996 | 6.864 | 0.078 | runs/align/pusher_dinov2_on_s0__gripper_siglip_on_s0.json |
| on | gripper_siglip_on_s0 | 0.996 | 0.945 | 0.159 | 0.997 | 2.348 | 0.062 | runs/align/pusher_dinov2_on_s0__gripper_siglip_on_s0.json |
| on | pusher_dinov2_on_s1 | 0.994 | 0.972 | 0.358 | 0.995 | 5.940 | 0.078 | runs/align/pusher_dinov2_on_s1__gripper_siglip_on_s1.json |
| on | gripper_siglip_on_s1 | 0.997 | 0.958 | 0.116 | 0.996 | 2.560 | 0.059 | runs/align/pusher_dinov2_on_s1__gripper_siglip_on_s1.json |
| on | pusher_dinov2_on_s2 | 0.994 | 0.967 | 0.344 | 0.994 | 5.423 | 0.076 | runs/align/pusher_dinov2_on_s2__gripper_siglip_on_s2.json |
| on | gripper_siglip_on_s2 | 0.997 | 0.966 | 0.179 | 0.998 | 2.417 | 0.058 | runs/align/pusher_dinov2_on_s2__gripper_siglip_on_s2.json |
| on | pusher_dinov2_on_s0 | 0.994 | 0.969 | 0.352 | 0.996 | 6.864 | 0.078 | runs/align/pusher_dinov2_on_s0__pusher_dinov2_on_s1.json |
| on | pusher_dinov2_on_s1 | 0.994 | 0.971 | 0.361 | 0.995 | 6.002 | 0.081 | runs/align/pusher_dinov2_on_s0__pusher_dinov2_on_s1.json |
| on | pusher_dinov2_on_s1 | 0.994 | 0.972 | 0.358 | 0.995 | 5.940 | 0.078 | runs/align/pusher_dinov2_on_s1__pusher_dinov2_on_s2.json |
| on | pusher_dinov2_on_s2 | 0.994 | 0.967 | 0.366 | 0.993 | 5.464 | 0.078 | runs/align/pusher_dinov2_on_s1__pusher_dinov2_on_s2.json |
| on | pusher_dinov2_on_s0 | 0.994 | 0.969 | 0.352 | 0.996 | 6.864 | 0.078 | runs/align/pusher_dinov2_on_s0__pusher_dinov2_on_s2.json |
| on | pusher_dinov2_on_s2 | 0.994 | 0.967 | 0.366 | 0.993 | 5.464 | 0.078 | runs/align/pusher_dinov2_on_s0__pusher_dinov2_on_s2.json |
| on | gripper_siglip_on_s0 | 0.997 | 0.939 | 0.186 | 0.997 | 2.346 | 0.062 | runs/align/gripper_siglip_on_s0__gripper_siglip_on_s1.json |
| on | gripper_siglip_on_s1 | 0.997 | 0.958 | 0.116 | 0.996 | 2.560 | 0.059 | runs/align/gripper_siglip_on_s0__gripper_siglip_on_s1.json |
| on | gripper_siglip_on_s1 | 0.996 | 0.962 | 0.158 | 0.997 | 2.560 | 0.063 | runs/align/gripper_siglip_on_s1__gripper_siglip_on_s2.json |
| on | gripper_siglip_on_s2 | 0.997 | 0.966 | 0.179 | 0.998 | 2.417 | 0.058 | runs/align/gripper_siglip_on_s1__gripper_siglip_on_s2.json |
| on | gripper_siglip_on_s0 | 0.997 | 0.939 | 0.186 | 0.997 | 2.346 | 0.062 | runs/align/gripper_siglip_on_s0__gripper_siglip_on_s2.json |
| on | gripper_siglip_on_s2 | 0.997 | 0.966 | 0.179 | 0.998 | 2.417 | 0.058 | runs/align/gripper_siglip_on_s0__gripper_siglip_on_s2.json |
| off | pusher_dinov2_off_s0 | 0.991 | 0.958 | 0.324 | 0.996 | 6.376 | 0.102 | runs/align/pusher_dinov2_off_s0__gripper_siglip_off_s0.json |
| off | gripper_siglip_off_s0 | 0.995 | 0.919 | 0.147 | 0.997 | 2.460 | 0.072 | runs/align/pusher_dinov2_off_s0__gripper_siglip_off_s0.json |
| off | pusher_dinov2_off_s1 | 0.991 | 0.943 | 0.364 | 0.996 | 6.670 | 0.097 | runs/align/pusher_dinov2_off_s1__gripper_siglip_off_s1.json |
| off | gripper_siglip_off_s1 | 0.996 | 0.928 | 0.116 | 0.996 | 2.343 | 0.067 | runs/align/pusher_dinov2_off_s1__gripper_siglip_off_s1.json |
| off | pusher_dinov2_off_s2 | 0.990 | 0.936 | 0.328 | 0.996 | 6.785 | 0.103 | runs/align/pusher_dinov2_off_s2__gripper_siglip_off_s2.json |
| off | gripper_siglip_off_s2 | 0.996 | 0.941 | 0.115 | 0.996 | 2.631 | 0.068 | runs/align/pusher_dinov2_off_s2__gripper_siglip_off_s2.json |
| off | pusher_dinov2_off_s0 | 0.991 | 0.958 | 0.324 | 0.996 | 6.376 | 0.102 | runs/align/pusher_dinov2_off_s0__pusher_dinov2_off_s1.json |
| off | pusher_dinov2_off_s1 | 0.991 | 0.942 | 0.396 | 0.996 | 6.717 | 0.101 | runs/align/pusher_dinov2_off_s0__pusher_dinov2_off_s1.json |
| off | pusher_dinov2_off_s1 | 0.991 | 0.943 | 0.364 | 0.996 | 6.670 | 0.097 | runs/align/pusher_dinov2_off_s1__pusher_dinov2_off_s2.json |
| off | pusher_dinov2_off_s2 | 0.991 | 0.942 | 0.369 | 0.996 | 6.853 | 0.095 | runs/align/pusher_dinov2_off_s1__pusher_dinov2_off_s2.json |
| off | pusher_dinov2_off_s0 | 0.991 | 0.958 | 0.324 | 0.996 | 6.376 | 0.102 | runs/align/pusher_dinov2_off_s0__pusher_dinov2_off_s2.json |
| off | pusher_dinov2_off_s2 | 0.991 | 0.942 | 0.369 | 0.996 | 6.853 | 0.095 | runs/align/pusher_dinov2_off_s0__pusher_dinov2_off_s2.json |
| off | gripper_siglip_off_s0 | 0.996 | 0.930 | 0.152 | 0.998 | 2.460 | 0.072 | runs/align/gripper_siglip_off_s0__gripper_siglip_off_s1.json |
| off | gripper_siglip_off_s1 | 0.996 | 0.928 | 0.116 | 0.996 | 2.343 | 0.067 | runs/align/gripper_siglip_off_s0__gripper_siglip_off_s1.json |
| off | gripper_siglip_off_s1 | 0.995 | 0.926 | 0.142 | 0.997 | 2.341 | 0.069 | runs/align/gripper_siglip_off_s1__gripper_siglip_off_s2.json |
| off | gripper_siglip_off_s2 | 0.996 | 0.941 | 0.115 | 0.996 | 2.631 | 0.068 | runs/align/gripper_siglip_off_s1__gripper_siglip_off_s2.json |
| off | gripper_siglip_off_s0 | 0.996 | 0.930 | 0.152 | 0.998 | 2.460 | 0.072 | runs/align/gripper_siglip_off_s0__gripper_siglip_off_s2.json |
| off | gripper_siglip_off_s2 | 0.996 | 0.941 | 0.115 | 0.996 | 2.631 | 0.068 | runs/align/gripper_siglip_off_s0__gripper_siglip_off_s2.json |
| on_nc | pusher_dinov2_on_nc_s0 | 0.998 | 0.591 | 0.277 | 0.999 | 2.757 | 0.050 | runs/align/pusher_dinov2_on_nc_s0__gripper_siglip_on_nc_s0.json |
| on_nc | gripper_siglip_on_nc_s0 | 0.998 | 0.346 | 0.195 | 0.999 | 2.844 | 0.048 | runs/align/pusher_dinov2_on_nc_s0__gripper_siglip_on_nc_s0.json |
| on_nc | pusher_dinov2_on_nc_s1 | 0.997 | 0.478 | 0.280 | 0.999 | 2.846 | 0.057 | runs/align/pusher_dinov2_on_nc_s1__gripper_siglip_on_nc_s1.json |
| on_nc | gripper_siglip_on_nc_s1 | 0.998 | 0.328 | 0.210 | 0.998 | 2.239 | 0.050 | runs/align/pusher_dinov2_on_nc_s1__gripper_siglip_on_nc_s1.json |
| on_nc | pusher_dinov2_on_nc_s2 | 0.997 | 0.631 | 0.304 | 0.999 | 2.979 | 0.054 | runs/align/pusher_dinov2_on_nc_s2__gripper_siglip_on_nc_s2.json |
| on_nc | gripper_siglip_on_nc_s2 | 0.998 | 0.459 | 0.189 | 0.999 | 1.727 | 0.049 | runs/align/pusher_dinov2_on_nc_s2__gripper_siglip_on_nc_s2.json |
| on_nc | pusher_dinov2_on_nc_s0 | 0.998 | 0.591 | 0.277 | 0.999 | 2.757 | 0.050 | runs/align/pusher_dinov2_on_nc_s0__pusher_dinov2_on_nc_s1.json |
| on_nc | pusher_dinov2_on_nc_s1 | 0.997 | 0.496 | 0.291 | 0.999 | 2.849 | 0.057 | runs/align/pusher_dinov2_on_nc_s0__pusher_dinov2_on_nc_s1.json |
| on_nc | pusher_dinov2_on_nc_s1 | 0.997 | 0.478 | 0.280 | 0.999 | 2.846 | 0.057 | runs/align/pusher_dinov2_on_nc_s1__pusher_dinov2_on_nc_s2.json |
| on_nc | pusher_dinov2_on_nc_s2 | 0.997 | 0.638 | 0.285 | 0.999 | 2.978 | 0.054 | runs/align/pusher_dinov2_on_nc_s1__pusher_dinov2_on_nc_s2.json |
| on_nc | pusher_dinov2_on_nc_s0 | 0.998 | 0.591 | 0.277 | 0.999 | 2.757 | 0.050 | runs/align/pusher_dinov2_on_nc_s0__pusher_dinov2_on_nc_s2.json |
| on_nc | pusher_dinov2_on_nc_s2 | 0.997 | 0.638 | 0.285 | 0.999 | 2.978 | 0.054 | runs/align/pusher_dinov2_on_nc_s0__pusher_dinov2_on_nc_s2.json |
| on_nc | gripper_siglip_on_nc_s0 | 0.998 | 0.295 | 0.222 | 0.999 | 2.844 | 0.043 | runs/align/gripper_siglip_on_nc_s0__gripper_siglip_on_nc_s1.json |
| on_nc | gripper_siglip_on_nc_s1 | 0.998 | 0.328 | 0.210 | 0.998 | 2.239 | 0.050 | runs/align/gripper_siglip_on_nc_s0__gripper_siglip_on_nc_s1.json |
| on_nc | gripper_siglip_on_nc_s1 | 0.998 | 0.423 | 0.261 | 0.998 | 2.240 | 0.049 | runs/align/gripper_siglip_on_nc_s1__gripper_siglip_on_nc_s2.json |
| on_nc | gripper_siglip_on_nc_s2 | 0.998 | 0.459 | 0.189 | 0.999 | 1.727 | 0.049 | runs/align/gripper_siglip_on_nc_s1__gripper_siglip_on_nc_s2.json |
| on_nc | gripper_siglip_on_nc_s0 | 0.998 | 0.295 | 0.222 | 0.999 | 2.844 | 0.043 | runs/align/gripper_siglip_on_nc_s0__gripper_siglip_on_nc_s2.json |
| on_nc | gripper_siglip_on_nc_s2 | 0.998 | 0.459 | 0.189 | 0.999 | 1.727 | 0.049 | runs/align/gripper_siglip_on_nc_s0__gripper_siglip_on_nc_s2.json |

Each pair (shared directions are canonical correlations above 0.9 on the report scenes):

| Arm | A | B | Shared, paired | Shared, reverse check | Spectrum of Z_B Z_A^T | Raw features rotation A to B, m | Raw B to A, m | Untrained z_w rotation A to B, m | Untrained B to A, m | Scale s A to B | Scale s B to A | Robot pose of the paired scenes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | 3 | 0 | 6171.53 5393.93 606.01 97.40 48.49 34.19 29.24 22.88 13.95 8.20 6.44 4.25 4.09 3.36 2.60 2.09 1.61 1.41 1.03 0.87 0.81 0.57 0.50 0.40 0.28 0.19 0.15 0.13 0.08 0.04 0.03 0.00 | 0.422 | 0.424 | 0.560 | 0.542 | 0.887 | 1.128 | free |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | 3 | 0 | 9989.03 8993.61 668.46 633.63 77.63 61.56 39.49 34.73 19.95 19.12 12.17 10.89 7.64 6.96 4.02 3.56 3.10 2.82 2.46 2.00 1.30 1.04 0.88 0.77 0.48 0.42 0.33 0.19 0.16 0.07 0.02 0.00 | 0.422 | 0.424 | 0.560 | 0.542 | 0.877 | 1.140 | free |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | 3 | 0 | 9384.26 6787.39 578.57 371.79 61.43 29.52 20.00 15.92 14.34 11.54 8.15 7.28 5.15 4.51 3.74 2.80 2.39 2.13 1.72 1.38 1.19 0.89 0.66 0.54 0.47 0.35 0.22 0.19 0.08 0.05 0.01 0.00 | 0.422 | 0.424 | 0.560 | 0.542 | 1.008 | 0.992 | free |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | 4 | 0 | 5977.53 5533.13 3860.13 956.18 830.41 162.37 123.04 74.87 70.42 63.60 56.94 33.50 28.16 24.27 20.32 15.21 11.45 10.99 8.34 5.62 5.02 4.78 3.76 3.14 2.59 1.72 1.19 0.85 0.66 0.57 0.35 0.00 | 0.402 | 0.405 | 0.537 | 0.566 | 1.279 | 0.782 | free |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | 5 | 1 | 8151.27 5402.73 4096.98 1910.07 606.81 138.99 93.74 79.62 59.07 44.44 43.68 32.65 26.84 24.74 18.78 11.91 10.31 8.17 6.48 5.89 4.89 3.99 3.45 3.15 2.08 1.65 1.13 0.83 0.41 0.30 0.07 0.00 | 0.402 | 0.405 | 0.537 | 0.566 | 0.835 | 1.198 | free |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | 5 | 0 | 5937.81 4270.32 2675.22 970.09 837.51 184.01 93.03 79.42 63.80 53.74 46.68 35.30 27.73 23.04 18.75 13.50 11.64 9.21 6.98 5.79 5.10 3.92 3.67 3.27 1.72 1.52 1.37 0.69 0.48 0.24 0.12 0.00 | 0.402 | 0.405 | 0.537 | 0.566 | 1.069 | 0.936 | free |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | 4 | 0 | 10116.35 8964.48 469.41 37.57 23.73 20.10 13.10 10.91 8.32 6.06 4.36 2.63 1.66 1.33 1.23 0.96 0.55 0.50 0.44 0.30 0.26 0.23 0.21 0.17 0.13 0.09 0.07 0.05 0.03 0.01 0.00 0.00 | 0.182 | 0.177 | 0.556 | 0.539 | 1.266 | 0.790 | free |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | 4 | 1 | 11525.77 11258.42 620.33 117.07 38.16 26.59 16.38 13.90 11.51 8.08 5.15 3.08 2.22 1.60 1.42 1.10 0.88 0.73 0.53 0.44 0.37 0.30 0.24 0.20 0.14 0.12 0.11 0.08 0.04 0.03 0.01 0.00 | 0.182 | 0.177 | 0.556 | 0.539 | 0.958 | 1.044 | free |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | 4 | 0 | 9602.86 8843.41 441.08 25.37 19.42 13.17 8.20 6.80 6.05 4.58 2.72 2.12 1.42 1.20 0.94 0.88 0.57 0.50 0.36 0.26 0.20 0.17 0.13 0.10 0.08 0.06 0.04 0.03 0.02 0.01 0.00 0.00 | 0.182 | 0.177 | 0.556 | 0.539 | 1.213 | 0.825 | free |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | 3 | 0 | 7292.44 5719.21 652.59 58.91 45.77 39.06 29.44 23.13 17.66 15.85 10.52 8.80 6.30 5.46 4.27 4.02 2.98 2.73 2.09 1.83 1.35 1.11 1.00 0.70 0.66 0.45 0.36 0.29 0.19 0.09 0.05 0.00 | 0.422 | 0.424 | 0.560 | 0.542 | 1.233 | 0.811 | free |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | 2 | 0 | 5679.93 4443.91 346.79 40.65 32.04 28.94 20.37 17.07 13.06 11.93 9.50 7.27 5.45 4.64 3.73 2.94 2.45 2.29 1.81 1.29 1.08 0.66 0.59 0.57 0.45 0.33 0.31 0.20 0.13 0.11 0.03 0.00 | 0.422 | 0.424 | 0.560 | 0.542 | 1.360 | 0.735 | free |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | 2 | 0 | 7517.13 6227.20 704.75 74.96 65.85 44.74 39.86 33.15 31.39 20.38 13.66 9.80 8.89 7.37 6.00 5.21 4.26 3.30 2.40 2.17 1.93 1.65 1.30 1.10 0.91 0.75 0.59 0.35 0.18 0.08 0.04 0.00 | 0.422 | 0.424 | 0.560 | 0.542 | 1.656 | 0.604 | free |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | 2 | 0 | 3302.01 2707.32 542.66 302.49 210.04 109.81 71.95 46.68 44.41 36.16 31.17 20.87 18.40 16.44 12.07 11.05 9.83 9.33 7.11 6.02 5.03 3.66 3.28 3.04 2.37 1.89 1.53 0.95 0.72 0.37 0.23 0.00 | 0.402 | 0.405 | 0.537 | 0.566 | 0.829 | 1.207 | free |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | 2 | 0 | 2841.40 2613.39 532.40 252.50 175.17 74.62 62.39 53.06 44.87 36.66 25.28 20.74 17.73 16.65 12.58 11.67 9.67 8.32 7.25 6.25 4.27 3.32 3.24 2.67 2.02 1.41 0.95 0.82 0.58 0.33 0.18 0.00 | 0.402 | 0.405 | 0.537 | 0.566 | 1.076 | 0.929 | free |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | 2 | 0 | 3643.83 2838.02 643.07 416.80 177.27 106.82 64.19 51.47 39.46 37.05 31.40 24.70 21.89 16.63 13.96 11.54 9.91 7.70 7.20 6.05 4.79 4.36 3.64 3.28 2.38 1.94 1.43 0.99 0.89 0.10 0.00 0.00 | 0.402 | 0.405 | 0.537 | 0.566 | 0.890 | 1.123 | free |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | 3 | 0 | 12353.71 9505.81 569.52 38.11 26.76 22.19 16.28 15.46 11.02 5.83 4.21 2.50 1.81 1.62 1.24 1.18 0.99 0.77 0.68 0.50 0.45 0.31 0.29 0.22 0.19 0.15 0.10 0.07 0.06 0.04 0.01 0.00 | 0.182 | 0.177 | 0.556 | 0.539 | 0.912 | 1.096 | free |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | 3 | 0 | 14737.63 10739.51 806.60 42.86 32.66 24.46 21.66 16.74 13.35 11.26 4.48 3.94 3.28 2.30 2.11 1.36 1.32 0.97 0.86 0.69 0.61 0.50 0.32 0.27 0.22 0.16 0.12 0.11 0.03 0.03 0.01 0.00 | 0.182 | 0.177 | 0.556 | 0.539 | 1.312 | 0.762 | free |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | 3 | 0 | 15127.64 12442.20 892.33 45.65 34.99 31.98 25.72 21.73 17.18 9.20 9.19 5.00 3.50 2.51 2.23 2.10 1.62 1.26 0.95 0.72 0.50 0.48 0.38 0.34 0.24 0.23 0.22 0.11 0.09 0.04 0.01 0.00 | 0.182 | 0.177 | 0.556 | 0.539 | 1.198 | 0.835 | free |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | 5 | 0 | 20503.79 14282.49 3546.59 1817.97 159.59 46.48 8.46 5.50 3.01 1.85 0.93 0.69 0.57 0.54 0.37 0.25 0.17 0.13 0.07 0.07 0.04 0.04 0.03 0.02 0.02 0.01 0.01 0.01 0.00 0.00 0.00 0.00 | 0.422 | 0.424 | 0.560 | 0.542 | 1.005 | 0.995 | free |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | 6 | 0 | 16237.15 12718.73 5359.52 1888.03 593.41 30.31 16.53 9.28 3.75 2.67 1.84 1.52 0.92 0.62 0.45 0.29 0.22 0.19 0.12 0.10 0.07 0.05 0.05 0.04 0.02 0.02 0.02 0.01 0.01 0.01 0.01 0.00 | 0.422 | 0.424 | 0.560 | 0.542 | 0.915 | 1.093 | free |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | 5 | 0 | 12445.96 10377.94 7056.24 2759.46 106.88 15.43 8.10 4.58 2.66 1.39 0.92 0.78 0.65 0.48 0.29 0.21 0.20 0.14 0.12 0.07 0.06 0.05 0.04 0.03 0.02 0.02 0.02 0.01 0.00 0.00 0.00 0.00 | 0.422 | 0.424 | 0.560 | 0.542 | 1.167 | 0.857 | free |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | 6 | 0 | 24319.17 22364.32 3756.87 2528.98 1606.71 677.64 41.22 26.53 17.87 10.65 8.30 6.79 4.38 3.27 2.06 1.54 0.85 0.75 0.66 0.51 0.45 0.21 0.20 0.14 0.13 0.09 0.06 0.05 0.03 0.01 0.00 0.00 | 0.402 | 0.405 | 0.537 | 0.566 | 1.093 | 0.915 | free |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | 6 | 0 | 23548.01 21342.40 3503.87 2771.81 1985.90 764.58 70.87 39.44 24.63 13.97 11.86 8.25 5.48 2.99 2.45 1.22 0.85 0.64 0.57 0.36 0.26 0.22 0.21 0.16 0.13 0.09 0.08 0.05 0.04 0.02 0.01 0.00 | 0.402 | 0.405 | 0.537 | 0.566 | 0.899 | 1.112 | free |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | 6 | 0 | 23012.57 19071.85 3014.34 2933.45 1540.27 641.14 44.93 37.53 15.84 12.50 8.46 6.16 2.67 2.54 1.68 0.99 0.84 0.63 0.56 0.41 0.21 0.20 0.15 0.13 0.10 0.07 0.04 0.04 0.02 0.00 0.00 0.00 | 0.402 | 0.405 | 0.537 | 0.566 | 0.982 | 1.018 | free |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | 8 | 0 | 26602.48 13416.29 7942.10 1446.32 448.82 26.39 8.61 4.50 1.19 0.76 0.23 0.18 0.16 0.10 0.08 0.06 0.04 0.04 0.03 0.02 0.02 0.01 0.01 0.01 0.01 0.00 0.00 0.00 0.00 0.00 0.00 0.00 | 0.182 | 0.177 | 0.556 | 0.539 | 0.994 | 1.006 | free |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | 7 | 0 | 40003.27 8432.83 6228.94 2238.70 57.74 12.52 8.51 2.81 1.00 0.47 0.39 0.18 0.15 0.10 0.08 0.05 0.04 0.03 0.03 0.02 0.01 0.01 0.01 0.01 0.01 0.01 0.00 0.00 0.00 0.00 0.00 0.00 | 0.182 | 0.177 | 0.556 | 0.539 | 1.147 | 0.872 | free |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | 7 | 0 | 33545.71 9193.96 8972.54 1673.60 39.16 10.62 6.63 2.11 0.97 0.52 0.25 0.21 0.11 0.08 0.07 0.05 0.04 0.04 0.03 0.02 0.02 0.01 0.01 0.01 0.01 0.00 0.00 0.00 0.00 0.00 0.00 0.00 | 0.182 | 0.177 | 0.556 | 0.539 | 1.140 | 0.877 | free |

Choice of the whitened map on the selection scenes (no labels):

| Arm | A | B | Direction | Whitened dims | k | First correlation | Second correlation |
|---|---|---|---|---|---|---|---|
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | a_to_b | 31 | 8 | 0.994 | 0.993 |
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | b_to_a | 31 | 16 | 0.994 | 0.993 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | a_to_b | 31 | 8 | 0.994 | 0.994 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | b_to_a | 31 | 16 | 0.994 | 0.994 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | a_to_b | 31 | 16 | 0.995 | 0.994 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | b_to_a | 31 | 31 | 0.995 | 0.994 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | a_to_b | 31 | 16 | 0.993 | 0.992 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | b_to_a | 31 | 16 | 0.993 | 0.992 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | a_to_b | 31 | 16 | 0.993 | 0.992 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | b_to_a | 31 | 16 | 0.993 | 0.992 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | a_to_b | 31 | 16 | 0.994 | 0.992 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | b_to_a | 31 | 16 | 0.994 | 0.992 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | a_to_b | 31 | 16 | 0.998 | 0.997 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | b_to_a | 31 | 16 | 0.998 | 0.997 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | a_to_b | 31 | 16 | 0.997 | 0.997 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | b_to_a | 31 | 16 | 0.997 | 0.997 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | a_to_b | 31 | 16 | 0.997 | 0.997 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | b_to_a | 31 | 16 | 0.997 | 0.997 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | a_to_b | 31 | 16 | 0.993 | 0.991 |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | b_to_a | 31 | 16 | 0.993 | 0.991 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | a_to_b | 31 | 6 | 0.993 | 0.992 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | b_to_a | 31 | 16 | 0.993 | 0.992 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | a_to_b | 31 | 8 | 0.992 | 0.992 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | b_to_a | 31 | 16 | 0.992 | 0.992 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | a_to_b | 31 | 16 | 0.991 | 0.990 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | b_to_a | 31 | 31 | 0.991 | 0.990 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | a_to_b | 31 | 16 | 0.990 | 0.989 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | b_to_a | 31 | 31 | 0.990 | 0.989 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | a_to_b | 31 | 16 | 0.991 | 0.989 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | b_to_a | 31 | 31 | 0.991 | 0.989 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | a_to_b | 31 | 16 | 0.997 | 0.996 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | b_to_a | 31 | 8 | 0.997 | 0.996 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | a_to_b | 31 | 8 | 0.997 | 0.996 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | b_to_a | 31 | 8 | 0.997 | 0.996 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | a_to_b | 31 | 16 | 0.997 | 0.996 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | b_to_a | 31 | 8 | 0.997 | 0.996 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | a_to_b | 31 | 31 | 0.998 | 0.997 |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | b_to_a | 31 | 31 | 0.998 | 0.997 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | a_to_b | 31 | 31 | 0.997 | 0.997 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | b_to_a | 31 | 31 | 0.997 | 0.997 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | a_to_b | 31 | 16 | 0.997 | 0.997 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | b_to_a | 31 | 31 | 0.997 | 0.997 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | a_to_b | 31 | 31 | 0.998 | 0.998 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | b_to_a | 31 | 31 | 0.998 | 0.998 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | a_to_b | 31 | 31 | 0.998 | 0.998 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | b_to_a | 31 | 31 | 0.998 | 0.998 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | a_to_b | 31 | 31 | 0.998 | 0.998 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | b_to_a | 31 | 31 | 0.998 | 0.998 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | a_to_b | 31 | 31 | 0.998 | 0.998 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | b_to_a | 31 | 31 | 0.998 | 0.998 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | a_to_b | 31 | 16 | 0.998 | 0.998 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | b_to_a | 31 | 31 | 0.998 | 0.998 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | a_to_b | 31 | 31 | 0.998 | 0.997 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | b_to_a | 31 | 31 | 0.998 | 0.997 |

### 10. Same-form pairs (success [95 percent interval])

| Arm | Donor | Recipient | Map | Search | Mean action | Retention, search | Retention, mean action | Chosen k | Scale s |
|---|---|---|---|---|---|---|---|---|---|
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | rotation_k | 0.646 [0.622, 0.669] | 0.597 [0.572, 0.621] | 0.631 [0.603, 0.660] | 0.728 [0.689, 0.768] | 8 | 1.279 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | rotation | 0.594 [0.571, 0.619] | 0.552 [0.527, 0.577] | 0.571 [0.543, 0.601] | 0.656 [0.616, 0.694] | 8 | 1.279 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | ridge | 0.941 [0.928, 0.952] | 0.750 [0.729, 0.771] | 0.976 [0.961, 0.990] | 0.975 [0.941, 1.010] | 8 | 1.279 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | whitened | 0.943 [0.931, 0.954] | 0.746 [0.725, 0.767] | 0.978 [0.963, 0.992] | 0.969 [0.934, 1.003] | 8 | 1.279 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | identity | 0.051 [0.040, 0.062] | 0.020 [0.014, 0.027] | -0.063 [-0.087, -0.040] | -0.201 [-0.239, -0.166] | 8 | 1.279 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | random | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map random (swap.py --maps)) | 8 | 1.279 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | shuffled | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map shuffled (swap.py --maps)) | 8 | 1.279 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | mean | 0.105 [0.089, 0.120] | 0.145 [0.128, 0.163] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 8 | 1.279 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | oracle | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.pt ran without map oracle (swap.py --maps)) | 8 | 1.279 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | native | 0.962 [0.952, 0.971] | 0.766 [0.745, 0.786] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 8 | 1.279 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | rotation_k | 0.710 [0.688, 0.732] | 0.588 [0.562, 0.612] | 0.694 [0.667, 0.720] | 0.740 [0.698, 0.783] | 3 | 0.835 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | rotation | 0.648 [0.624, 0.672] | 0.529 [0.505, 0.554] | 0.622 [0.594, 0.651] | 0.638 [0.595, 0.682] | 3 | 0.835 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | ridge | 0.980 [0.973, 0.987] | 0.724 [0.701, 0.745] | 1.006 [0.996, 1.017] | 0.978 [0.938, 1.020] | 3 | 0.835 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | whitened | 0.977 [0.969, 0.984] | 0.720 [0.698, 0.742] | 1.002 [0.992, 1.013] | 0.972 [0.933, 1.012] | 3 | 0.835 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | identity | 0.040 [0.031, 0.050] | 0.038 [0.029, 0.048] | -0.080 [-0.102, -0.058] | -0.222 [-0.266, -0.182] | 3 | 0.835 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | random | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map random (swap.py --maps)) | 3 | 0.835 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | shuffled | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map shuffled (swap.py --maps)) | 3 | 0.835 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | mean | 0.109 [0.094, 0.125] | 0.165 [0.146, 0.184] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3 | 0.835 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | oracle | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.pt ran without map oracle (swap.py --maps)) | 3 | 0.835 |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | native | 0.975 [0.967, 0.982] | 0.736 [0.714, 0.758] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 0.835 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | rotation_k | 0.638 [0.614, 0.662] | 0.574 [0.549, 0.598] | 0.611 [0.582, 0.640] | 0.716 [0.674, 0.759] | 4 | 1.069 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | rotation | 0.570 [0.546, 0.595] | 0.508 [0.482, 0.533] | 0.532 [0.502, 0.562] | 0.600 [0.558, 0.646] | 4 | 1.069 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | ridge | 0.979 [0.971, 0.986] | 0.759 [0.738, 0.780] | 1.004 [0.993, 1.014] | 1.040 [1.001, 1.081] | 4 | 1.069 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | whitened | 0.979 [0.971, 0.986] | 0.733 [0.711, 0.755] | 1.004 [0.993, 1.015] | 0.994 [0.955, 1.035] | 4 | 1.069 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | identity | 0.047 [0.036, 0.058] | 0.043 [0.033, 0.053] | -0.072 [-0.093, -0.052] | -0.213 [-0.257, -0.173] | 4 | 1.069 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | random | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map random (swap.py --maps)) | 4 | 1.069 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | shuffled | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map shuffled (swap.py --maps)) | 4 | 1.069 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | mean | 0.109 [0.094, 0.125] | 0.165 [0.146, 0.184] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4 | 1.069 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | oracle | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.pt ran without map oracle (swap.py --maps)) | 4 | 1.069 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | native | 0.975 [0.967, 0.982] | 0.736 [0.714, 0.758] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4 | 1.069 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | rotation_k | 0.997 [0.993, 0.999] | 0.993 [0.990, 0.997] | 0.997 [0.993, 0.999] | 0.993 [0.989, 0.997] | 3 | 1.266 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | rotation | 0.970 [0.961, 0.979] | 0.964 [0.954, 0.973] | 0.968 [0.958, 0.977] | 0.962 [0.951, 0.971] | 3 | 1.266 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | ridge | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 1.266 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | whitened | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 1.266 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | identity | 0.020 [0.013, 0.027] | 0.010 [0.006, 0.016] | -0.052 [-0.069, -0.037] | -0.063 [-0.079, -0.048] | 3 | 1.266 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | random | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map random (swap.py --maps)) | 3 | 1.266 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | shuffled | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map shuffled (swap.py --maps)) | 3 | 1.266 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | mean | 0.069 [0.057, 0.082] | 0.069 [0.057, 0.082] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3 | 1.266 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | oracle | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.pt ran without map oracle (swap.py --maps)) | 3 | 1.266 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | native | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 1.266 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | rotation_k | 0.845 [0.827, 0.863] | 0.962 [0.952, 0.971] | 0.965 [0.948, 0.981] | 0.959 [0.948, 0.969] | 4 | 0.958 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | rotation | 0.682 [0.659, 0.704] | 0.771 [0.750, 0.792] | 0.765 [0.738, 0.791] | 0.755 [0.732, 0.777] | 4 | 0.958 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | ridge | 0.865 [0.848, 0.882] | 1.000 [1.000, 1.000] | 0.990 [0.976, 1.003] | 1.000 [1.000, 1.000] | 4 | 0.958 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | whitened | 0.869 [0.852, 0.885] | 0.999 [0.998, 1.000] | 0.994 [0.981, 1.008] | 0.999 [0.998, 1.000] | 4 | 0.958 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | identity | 0.007 [0.003, 0.011] | 0.003 [0.001, 0.007] | -0.066 [-0.082, -0.050] | -0.067 [-0.081, -0.053] | 4 | 0.958 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | random | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map random (swap.py --maps)) | 4 | 0.958 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | shuffled | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map shuffled (swap.py --maps)) | 4 | 0.958 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | mean | 0.060 [0.049, 0.072] | 0.066 [0.054, 0.078] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4 | 0.958 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | oracle | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.pt ran without map oracle (swap.py --maps)) | 4 | 0.958 |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | native | 0.874 [0.857, 0.890] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4 | 0.958 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | rotation_k | 0.866 [0.849, 0.883] | 0.993 [0.990, 0.997] | 0.990 [0.976, 1.005] | 0.993 [0.989, 0.997] | 3 | 1.213 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | rotation | 0.796 [0.776, 0.816] | 0.905 [0.890, 0.919] | 0.905 [0.882, 0.927] | 0.898 [0.883, 0.913] | 3 | 1.213 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | ridge | 0.870 [0.853, 0.886] | 1.000 [1.000, 1.000] | 0.995 [0.982, 1.008] | 1.000 [1.000, 1.000] | 3 | 1.213 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | whitened | 0.875 [0.858, 0.891] | 1.000 [1.000, 1.000] | 1.002 [0.989, 1.015] | 1.000 [1.000, 1.000] | 3 | 1.213 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | identity | 0.008 [0.004, 0.012] | 0.005 [0.001, 0.008] | -0.064 [-0.080, -0.049] | -0.066 [-0.080, -0.052] | 3 | 1.213 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | random | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map random (swap.py --maps)) | 3 | 1.213 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | shuffled | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map shuffled (swap.py --maps)) | 3 | 1.213 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | mean | 0.060 [0.049, 0.072] | 0.066 [0.054, 0.078] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3 | 1.213 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | oracle | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.pt ran without map oracle (swap.py --maps)) | 3 | 1.213 |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | native | 0.874 [0.857, 0.890] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 1.213 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | rotation_k | 0.505 [0.480, 0.530] | 0.468 [0.444, 0.493] | 0.450 [0.420, 0.480] | 0.663 [0.609, 0.720] | 16 | 0.829 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | rotation | 0.497 [0.473, 0.523] | 0.449 [0.424, 0.473] | 0.441 [0.410, 0.471] | 0.620 [0.567, 0.674] | 16 | 0.829 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | ridge | 0.956 [0.945, 0.965] | 0.588 [0.563, 0.613] | 0.984 [0.970, 0.998] | 0.927 [0.875, 0.981] | 16 | 0.829 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | whitened | 0.959 [0.949, 0.969] | 0.593 [0.569, 0.617] | 0.988 [0.975, 1.001] | 0.938 [0.887, 0.991] | 16 | 0.829 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | identity | 0.054 [0.043, 0.066] | 0.029 [0.021, 0.038] | -0.085 [-0.109, -0.062] | -0.302 [-0.360, -0.249] | 16 | 0.829 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | random | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map random (swap.py --maps)) | 16 | 0.829 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | shuffled | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map shuffled (swap.py --maps)) | 16 | 0.829 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | mean | 0.126 [0.109, 0.142] | 0.167 [0.148, 0.186] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 16 | 0.829 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | oracle | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.pt ran without map oracle (swap.py --maps)) | 16 | 0.829 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | native | 0.969 [0.961, 0.977] | 0.621 [0.597, 0.645] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 16 | 0.829 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | rotation_k | 0.661 [0.638, 0.685] | 0.481 [0.456, 0.506] | 0.661 [0.630, 0.690] | 0.795 [0.733, 0.858] | 2 | 1.076 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | rotation | 0.428 [0.403, 0.452] | 0.403 [0.379, 0.428] | 0.375 [0.343, 0.408] | 0.586 [0.523, 0.653] | 2 | 1.076 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | ridge | 0.938 [0.926, 0.950] | 0.535 [0.510, 0.561] | 0.998 [0.980, 1.016] | 0.939 [0.875, 1.007] | 2 | 1.076 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | whitened | 0.934 [0.922, 0.946] | 0.546 [0.521, 0.571] | 0.994 [0.976, 1.011] | 0.967 [0.903, 1.036] | 2 | 1.076 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | identity | 0.128 [0.112, 0.145] | 0.092 [0.078, 0.107] | 0.010 [-0.015, 0.034] | -0.243 [-0.315, -0.180] | 2 | 1.076 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | random | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map random (swap.py --maps)) | 2 | 1.076 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | shuffled | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map shuffled (swap.py --maps)) | 2 | 1.076 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | mean | 0.120 [0.105, 0.137] | 0.184 [0.165, 0.203] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 2 | 1.076 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | oracle | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.pt ran without map oracle (swap.py --maps)) | 2 | 1.076 |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | native | 0.939 [0.928, 0.951] | 0.558 [0.533, 0.582] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2 | 1.076 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | rotation_k | 0.556 [0.531, 0.581] | 0.473 [0.447, 0.497] | 0.532 [0.500, 0.563] | 0.772 [0.706, 0.841] | 6 | 0.890 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | rotation | 0.429 [0.404, 0.454] | 0.405 [0.380, 0.430] | 0.377 [0.344, 0.409] | 0.591 [0.527, 0.657] | 6 | 0.890 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | ridge | 0.941 [0.929, 0.952] | 0.536 [0.510, 0.562] | 1.002 [0.984, 1.019] | 0.943 [0.880, 1.009] | 6 | 0.890 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | whitened | 0.938 [0.925, 0.949] | 0.537 [0.512, 0.562] | 0.998 [0.980, 1.015] | 0.944 [0.883, 1.009] | 6 | 0.890 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | identity | 0.043 [0.033, 0.053] | 0.049 [0.038, 0.059] | -0.095 [-0.119, -0.071] | -0.360 [-0.439, -0.292] | 6 | 0.890 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | random | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map random (swap.py --maps)) | 6 | 0.890 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | shuffled | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map shuffled (swap.py --maps)) | 6 | 0.890 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | mean | 0.120 [0.105, 0.137] | 0.184 [0.165, 0.203] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 6 | 0.890 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | oracle | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.pt ran without map oracle (swap.py --maps)) | 6 | 0.890 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | native | 0.939 [0.928, 0.951] | 0.558 [0.533, 0.582] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 6 | 0.890 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | rotation_k | 0.865 [0.848, 0.882] | 0.851 [0.833, 0.868] | 0.856 [0.837, 0.874] | 0.841 [0.821, 0.860] | 4 | 0.912 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | rotation | 0.776 [0.755, 0.797] | 0.758 [0.737, 0.780] | 0.759 [0.735, 0.782] | 0.741 [0.717, 0.764] | 4 | 0.912 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | ridge | 1.000 [1.000, 1.000] | 0.999 [0.998, 1.000] | 1.002 [1.000, 1.005] | 1.001 [0.999, 1.003] | 4 | 0.912 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | whitened | 1.000 [1.000, 1.000] | 0.999 [0.998, 1.000] | 1.002 [1.000, 1.005] | 1.001 [0.999, 1.003] | 4 | 0.912 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | identity | 0.078 [0.065, 0.092] | 0.045 [0.035, 0.055] | 0.000 [-0.021, 0.020] | -0.029 [-0.047, -0.011] | 4 | 0.912 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | random | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map random (swap.py --maps)) | 4 | 0.912 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | shuffled | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map shuffled (swap.py --maps)) | 4 | 0.912 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | mean | 0.078 [0.065, 0.092] | 0.072 [0.059, 0.085] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4 | 0.912 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | oracle | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.pt ran without map oracle (swap.py --maps)) | 4 | 0.912 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | native | 0.998 [0.995, 1.000] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4 | 0.912 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | rotation_k | 0.973 [0.965, 0.981] | 0.968 [0.959, 0.977] | 0.974 [0.965, 0.983] | 0.967 [0.957, 0.976] | 3 | 1.312 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | rotation | 0.748 [0.727, 0.770] | 0.714 [0.691, 0.737] | 0.728 [0.704, 0.752] | 0.693 [0.668, 0.718] | 3 | 1.312 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | ridge | 0.997 [0.995, 0.999] | 0.999 [0.998, 1.000] | 1.001 [0.999, 1.004] | 1.001 [0.999, 1.003] | 3 | 1.312 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | whitened | 0.997 [0.993, 0.999] | 1.000 [1.000, 1.000] | 1.000 [0.997, 1.003] | 1.001 [1.000, 1.004] | 3 | 1.312 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | identity | 0.017 [0.010, 0.024] | 0.012 [0.007, 0.018] | -0.071 [-0.089, -0.054] | -0.065 [-0.081, -0.049] | 3 | 1.312 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | random | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map random (swap.py --maps)) | 3 | 1.312 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | shuffled | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map shuffled (swap.py --maps)) | 3 | 1.312 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | mean | 0.082 [0.069, 0.096] | 0.072 [0.060, 0.085] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3 | 1.312 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | oracle | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.pt ran without map oracle (swap.py --maps)) | 3 | 1.312 |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | native | 0.997 [0.993, 0.999] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 1.312 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | rotation_k | 0.883 [0.867, 0.899] | 0.847 [0.828, 0.865] | 0.876 [0.858, 0.894] | 0.836 [0.815, 0.856] | 3 | 1.198 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | rotation | 0.633 [0.609, 0.658] | 0.602 [0.577, 0.626] | 0.603 [0.575, 0.630] | 0.572 [0.544, 0.599] | 3 | 1.198 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | ridge | 0.996 [0.993, 0.999] | 0.997 [0.995, 0.999] | 0.999 [0.996, 1.002] | 0.999 [0.995, 1.002] | 3 | 1.198 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | whitened | 0.995 [0.991, 0.998] | 0.997 [0.993, 0.999] | 0.998 [0.994, 1.001] | 0.998 [0.994, 1.001] | 3 | 1.198 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | identity | 0.050 [0.040, 0.061] | 0.046 [0.035, 0.056] | -0.035 [-0.055, -0.015] | -0.029 [-0.048, -0.010] | 3 | 1.198 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | random | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map random (swap.py --maps)) | 3 | 1.198 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | shuffled | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map shuffled (swap.py --maps)) | 3 | 1.198 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | mean | 0.082 [0.069, 0.096] | 0.072 [0.060, 0.085] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3 | 1.198 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | oracle | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.pt ran without map oracle (swap.py --maps)) | 3 | 1.198 |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | native | 0.997 [0.993, 0.999] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3 | 1.198 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | rotation_k | 0.926 [0.913, 0.939] | 0.793 [0.773, 0.812] | 0.970 [0.953, 0.986] | 0.898 [0.873, 0.924] | 16 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | rotation | 0.921 [0.908, 0.934] | 0.791 [0.771, 0.811] | 0.964 [0.947, 0.981] | 0.896 [0.870, 0.921] | 16 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | ridge | 0.954 [0.943, 0.964] | 0.868 [0.851, 0.884] | 1.004 [0.991, 1.017] | 0.998 [0.980, 1.017] | 16 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | whitened | 0.950 [0.939, 0.961] | 0.868 [0.852, 0.885] | 0.999 [0.986, 1.013] | 0.999 [0.981, 1.018] | 16 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | identity | 0.068 [0.055, 0.081] | 0.081 [0.068, 0.095] | -0.083 [-0.110, -0.058] | -0.050 [-0.079, -0.023] | 16 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | random | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map random (swap.py --maps)) | 16 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | shuffled | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map shuffled (swap.py --maps)) | 16 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | mean | 0.135 [0.119, 0.153] | 0.119 [0.103, 0.135] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 16 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | oracle | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.pt ran without map oracle (swap.py --maps)) | 16 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | native | 0.951 [0.939, 0.961] | 0.869 [0.852, 0.885] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 16 | 1.093 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | rotation_k | 0.932 [0.920, 0.945] | 0.689 [0.666, 0.712] | 0.966 [0.951, 0.981] | 0.857 [0.827, 0.888] | 8 | 0.899 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | rotation | 0.918 [0.904, 0.932] | 0.691 [0.669, 0.714] | 0.949 [0.933, 0.964] | 0.861 [0.832, 0.891] | 8 | 0.899 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | ridge | 0.951 [0.939, 0.961] | 0.788 [0.768, 0.809] | 0.988 [0.976, 0.999] | 1.006 [0.983, 1.031] | 8 | 0.899 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | whitened | 0.954 [0.943, 0.964] | 0.789 [0.768, 0.809] | 0.991 [0.980, 1.003] | 1.007 [0.984, 1.031] | 8 | 0.899 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | identity | 0.055 [0.044, 0.067] | 0.079 [0.065, 0.092] | -0.083 [-0.109, -0.059] | -0.051 [-0.080, -0.023] | 8 | 0.899 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | random | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map random (swap.py --maps)) | 8 | 0.899 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | shuffled | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | 8 | 0.899 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | mean | 0.125 [0.109, 0.141] | 0.113 [0.098, 0.130] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 8 | 0.899 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | oracle | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.pt ran without map oracle (swap.py --maps)) | 8 | 0.899 |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | native | 0.961 [0.951, 0.970] | 0.785 [0.764, 0.805] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 8 | 0.899 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | rotation_k | 0.945 [0.934, 0.956] | 0.762 [0.741, 0.783] | 0.981 [0.969, 0.994] | 0.967 [0.941, 0.992] | 8 | 0.982 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | rotation | 0.946 [0.934, 0.957] | 0.758 [0.736, 0.779] | 0.982 [0.970, 0.994] | 0.960 [0.935, 0.986] | 8 | 0.982 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | ridge | 0.956 [0.946, 0.966] | 0.786 [0.766, 0.807] | 0.995 [0.984, 1.005] | 1.003 [0.980, 1.026] | 8 | 0.982 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | whitened | 0.956 [0.945, 0.965] | 0.788 [0.768, 0.809] | 0.994 [0.983, 1.005] | 1.006 [0.983, 1.029] | 8 | 0.982 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | identity | 0.152 [0.134, 0.170] | 0.080 [0.067, 0.094] | 0.032 [0.006, 0.059] | -0.049 [-0.080, -0.020] | 8 | 0.982 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | random | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map random (swap.py --maps)) | 8 | 0.982 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | shuffled | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | 8 | 0.982 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | mean | 0.125 [0.109, 0.141] | 0.113 [0.098, 0.130] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 8 | 0.982 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | oracle | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.pt ran without map oracle (swap.py --maps)) | 8 | 0.982 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | native | 0.961 [0.951, 0.970] | 0.785 [0.764, 0.805] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 8 | 0.982 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | rotation_k | 0.732 [0.710, 0.754] | 0.717 [0.694, 0.740] | 0.711 [0.687, 0.735] | 0.696 [0.672, 0.721] | 16 | 0.994 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | rotation | 0.732 [0.710, 0.754] | 0.717 [0.694, 0.740] | 0.711 [0.687, 0.735] | 0.696 [0.672, 0.721] | 16 | 0.994 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | ridge | 0.998 [0.995, 1.000] | 0.998 [0.995, 1.000] | 0.998 [0.995, 1.000] | 0.998 [0.995, 1.000] | 16 | 0.994 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | whitened | 0.997 [0.995, 0.999] | 0.997 [0.995, 0.999] | 0.997 [0.994, 0.999] | 0.997 [0.994, 0.999] | 16 | 0.994 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | identity | 0.033 [0.025, 0.042] | 0.042 [0.033, 0.053] | -0.043 [-0.060, -0.026] | -0.027 [-0.042, -0.011] | 16 | 0.994 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | random | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map random (swap.py --maps)) | 16 | 0.994 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | shuffled | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map shuffled (swap.py --maps)) | 16 | 0.994 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | mean | 0.073 [0.060, 0.087] | 0.067 [0.055, 0.080] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 16 | 0.994 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | oracle | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.pt ran without map oracle (swap.py --maps)) | 16 | 0.994 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | native | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 16 | 0.994 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | rotation_k | 0.613 [0.589, 0.637] | 0.602 [0.577, 0.626] | 0.581 [0.555, 0.606] | 0.570 [0.544, 0.596] | 31 | 1.147 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | rotation | 0.613 [0.589, 0.637] | 0.602 [0.577, 0.626] | 0.581 [0.555, 0.606] | 0.570 [0.544, 0.596] | 31 | 1.147 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | ridge | 0.999 [0.997, 1.000] | 0.997 [0.995, 0.999] | 0.999 [0.996, 1.000] | 0.997 [0.994, 0.999] | 31 | 1.147 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | whitened | 0.999 [0.998, 1.000] | 0.998 [0.995, 1.000] | 0.999 [0.998, 1.000] | 0.998 [0.995, 1.000] | 31 | 1.147 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | identity | 0.077 [0.064, 0.090] | 0.070 [0.058, 0.084] | -0.001 [-0.021, 0.019] | -0.004 [-0.023, 0.016] | 31 | 1.147 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | random | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map random (swap.py --maps)) | 31 | 1.147 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | shuffled | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | 31 | 1.147 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | mean | 0.078 [0.065, 0.092] | 0.074 [0.061, 0.087] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 31 | 1.147 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | oracle | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.pt ran without map oracle (swap.py --maps)) | 31 | 1.147 |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | native | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 31 | 1.147 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | rotation_k | 0.495 [0.471, 0.520] | 0.456 [0.432, 0.481] | 0.453 [0.425, 0.480] | 0.413 [0.385, 0.441] | 31 | 1.140 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | rotation | 0.495 [0.471, 0.520] | 0.456 [0.432, 0.481] | 0.453 [0.425, 0.480] | 0.413 [0.385, 0.441] | 31 | 1.140 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | ridge | 1.000 [1.000, 1.000] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.999 [0.996, 1.000] | 31 | 1.140 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | whitened | 0.999 [0.998, 1.000] | 0.999 [0.998, 1.000] | 0.999 [0.998, 1.000] | 0.999 [0.998, 1.000] | 31 | 1.140 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | identity | 0.100 [0.085, 0.115] | 0.097 [0.083, 0.112] | 0.024 [0.003, 0.045] | 0.025 [0.005, 0.045] | 31 | 1.140 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | random | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map random (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map random (swap.py --maps)) | 31 | 1.140 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | shuffled | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map shuffled (swap.py --maps)) | 31 | 1.140 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | mean | 0.078 [0.065, 0.092] | 0.074 [0.061, 0.087] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 31 | 1.140 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | oracle | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map oracle (swap.py --maps)) | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.pt ran without map oracle (swap.py --maps)) | 31 | 1.140 |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | native | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 31 | 1.140 |

### 11. Second variant (goals from completed donor episodes)

| Arm | Donor | Recipient | Donor succeeds | Left out | Variant success, search | Variant success, mean | Native, search (kept) | Native, mean (kept) | Retention, search |
|---|---|---|---|---|---|---|---|---|---|
| on | pusher_dinov2_on_s0 | gripper_siglip_on_s0 | 1426 of 1536 | 110 | 0.189 | 0.182 | 0.999 | 0.999 | 0.120 |
| on | gripper_siglip_on_s0 | pusher_dinov2_on_s0 | 1536 of 1536 | 0 | 0.402 | 0.517 | 0.939 | 0.672 | 0.366 |
| on | pusher_dinov2_on_s1 | gripper_siglip_on_s1 | 1470 of 1536 | 66 | 0.278 | 0.259 | 1.000 | 1.000 | 0.225 |
| on | gripper_siglip_on_s1 | pusher_dinov2_on_s1 | 1536 of 1536 | 0 | 0.441 | 0.555 | 0.962 | 0.766 | 0.392 |
| on | pusher_dinov2_on_s2 | gripper_siglip_on_s2 | 1516 of 1536 | 20 | 0.282 | 0.310 | 0.874 | 1.000 | 0.272 |
| on | gripper_siglip_on_s2 | pusher_dinov2_on_s2 | 1355 of 1536 | 181 | 0.418 | 0.483 | 0.977 | 0.735 | 0.358 |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s1 | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s1.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on | pusher_dinov2_on_s1 | pusher_dinov2_on_s2 | not measured (runs/swap/pusher_dinov2_on_s1__to__pusher_dinov2_on_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on | pusher_dinov2_on_s0 | pusher_dinov2_on_s2 | not measured (runs/swap/pusher_dinov2_on_s0__to__pusher_dinov2_on_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s1 | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s1.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on | gripper_siglip_on_s1 | gripper_siglip_on_s2 | not measured (runs/swap/gripper_siglip_on_s1__to__gripper_siglip_on_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on | gripper_siglip_on_s0 | gripper_siglip_on_s2 | not measured (runs/swap/gripper_siglip_on_s0__to__gripper_siglip_on_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| off | pusher_dinov2_off_s0 | gripper_siglip_off_s0 | 1451 of 1536 | 85 | 0.154 | 0.147 | 0.998 | 0.999 | 0.087 |
| off | gripper_siglip_off_s0 | pusher_dinov2_off_s0 | 1530 of 1536 | 6 | 0.461 | 0.507 | 0.933 | 0.665 | 0.421 |
| off | pusher_dinov2_off_s1 | gripper_siglip_off_s1 | 1483 of 1536 | 53 | 0.210 | 0.203 | 0.998 | 0.999 | 0.141 |
| off | gripper_siglip_off_s1 | pusher_dinov2_off_s1 | 1536 of 1536 | 0 | 0.561 | 0.497 | 0.969 | 0.621 | 0.519 |
| off | pusher_dinov2_off_s2 | gripper_siglip_off_s2 | 1438 of 1536 | 98 | 0.184 | 0.179 | 0.997 | 0.999 | 0.109 |
| off | gripper_siglip_off_s2 | pusher_dinov2_off_s2 | 1530 of 1536 | 6 | 0.397 | 0.480 | 0.939 | 0.558 | 0.345 |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s1 | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s1.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| off | pusher_dinov2_off_s1 | pusher_dinov2_off_s2 | not measured (runs/swap/pusher_dinov2_off_s1__to__pusher_dinov2_off_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| off | pusher_dinov2_off_s0 | pusher_dinov2_off_s2 | not measured (runs/swap/pusher_dinov2_off_s0__to__pusher_dinov2_off_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s1 | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s1.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| off | gripper_siglip_off_s1 | gripper_siglip_off_s2 | not measured (runs/swap/gripper_siglip_off_s1__to__gripper_siglip_off_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| off | gripper_siglip_off_s0 | gripper_siglip_off_s2 | not measured (runs/swap/gripper_siglip_off_s0__to__gripper_siglip_off_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on_nc | pusher_dinov2_on_nc_s0 | gripper_siglip_on_nc_s0 | 1503 of 1536 | 33 | 0.575 | 0.544 | 1.000 | 1.000 | 0.540 |
| on_nc | gripper_siglip_on_nc_s0 | pusher_dinov2_on_nc_s0 | 1536 of 1536 | 0 | 0.449 | 0.219 | 0.977 | 0.785 | 0.382 |
| on_nc | pusher_dinov2_on_nc_s1 | gripper_siglip_on_nc_s1 | 1457 of 1536 | 79 | 0.353 | 0.344 | 1.000 | 1.000 | 0.301 |
| on_nc | gripper_siglip_on_nc_s1 | pusher_dinov2_on_nc_s1 | 1536 of 1536 | 0 | 0.441 | 0.394 | 0.951 | 0.869 | 0.382 |
| on_nc | pusher_dinov2_on_nc_s2 | gripper_siglip_on_nc_s2 | 1474 of 1536 | 62 | 0.277 | 0.254 | 1.000 | 1.000 | 0.214 |
| on_nc | gripper_siglip_on_nc_s2 | pusher_dinov2_on_nc_s2 | 1536 of 1536 | 0 | 0.339 | 0.289 | 0.961 | 0.785 | 0.252 |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s1 | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s1.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on_nc | pusher_dinov2_on_nc_s1 | pusher_dinov2_on_nc_s2 | not measured (runs/swap/pusher_dinov2_on_nc_s1__to__pusher_dinov2_on_nc_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on_nc | pusher_dinov2_on_nc_s0 | pusher_dinov2_on_nc_s2 | not measured (runs/swap/pusher_dinov2_on_nc_s0__to__pusher_dinov2_on_nc_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s1 | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s1.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on_nc | gripper_siglip_on_nc_s1 | gripper_siglip_on_nc_s2 | not measured (runs/swap/gripper_siglip_on_nc_s1__to__gripper_siglip_on_nc_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |
| on_nc | gripper_siglip_on_nc_s0 | gripper_siglip_on_nc_s2 | not measured (runs/swap/gripper_siglip_on_nc_s0__to__gripper_siglip_on_nc_s2.json has variant = null; swap.py ran with --skip-variant) |  |  |  |  |  |  |

### 12. Failed runs and repairs

| Unit or run | Log | Cause |
|---|---|---|
| train_gripper_on_nc_s2 | runs/gate/logs/train_gripper_on_nc_s2.log | participation ratio 1.58 at the saved checkpoint, below 2 |

Repairs: each repair is a line under Deviations.

## 11.4 What a failure tells us

The signs of cases D to H have no number in PLAN.md. Each reading is in the numbers column.

| Case | Signs hold | Numbers |
|---|---|---|
| A. Features | false | P0 pass; pusher dinov2 G=4: box 0.0468 m; gripper siglip G=4: box 0.059 m |
| B. Collapse | false | runs with participation ratio below 2 at the best checkpoint: {'on': 0, 'off': 0, 'on_nc': 1} of 18 measured |
| C. Own task | false | search success below 0.70: none (18 of 18 runs measured) |
| D. Map fails offline, arm on | false | median position read over native: rotation_k 5.557, ridge 1.509 (reading: above 2) |
| E. Rotation fails, ridge works, arm on | true | H1 rule with rotation_k: weak; with ridge: strong pass |
| F. Offline works, closed loop fails, arm on | false | median position read over native 5.557 (reading: <= 2); median retention 0.527 (reading: below 0.5); median final distance of failures 0.569 m (reading: <= 0.6) |
| G. Body leak, arm on | false | median recipient z_w to robot R2 0.967 (reading: >= 0.5); median shared directions in the reverse check 0.000 (reading: >= 1); median rise of retention from k=31 to the best k <= 8: 0.062 (reading: >= 0.2) |
| H. Only same-form works, arm on | false | median retention same-form 0.829 (reading: >= 0.5), cross-form 0.527 (reading: below 0.25) |
| D. Map fails offline, arm off | false | median position read over native: rotation_k 4.936, ridge 1.384 (reading: above 2) |
| E. Rotation fails, ridge works, arm off | true | H1 rule with rotation_k: weak; with ridge: strong pass |
| F. Offline works, closed loop fails, arm off | false | median position read over native 4.936 (reading: <= 2); median retention 0.463 (reading: below 0.5); median final distance of failures 0.608 m (reading: <= 0.6) |
| G. Body leak, arm off | false | median recipient z_w to robot R2 0.939 (reading: >= 0.5); median shared directions in the reverse check 0.000 (reading: >= 1); median rise of retention from k=31 to the best k <= 8: 0.096 (reading: >= 0.2) |
| H. Only same-form works, arm off | false | median retention same-form 0.758 (reading: >= 0.5), cross-form 0.463 (reading: below 0.25) |
| D. Map fails offline, arm on_nc | false | median position read over native: rotation_k 8.952, ridge 1.454 (reading: above 2) |
| E. Rotation fails, ridge works, arm on_nc | not measured (H1 has no verdict) | H1 rule with rotation_k: no verdict; with ridge: strong pass |
| F. Offline works, closed loop fails, arm on_nc | false | median position read over native 8.952 (reading: <= 2); median retention 0.508 (reading: below 0.5); median final distance of failures 0.692 m (reading: <= 0.6) |
| G. Body leak, arm on_nc | false | median recipient z_w to robot R2 0.468 (reading: >= 0.5); median shared directions in the reverse check 0.000 (reading: >= 1); median rise of retention from k=31 to the best k <= 8: 0.077 (reading: >= 0.2) |
| H. Only same-form works, arm on_nc | false | median retention same-form 0.839 (reading: >= 0.5), cross-form 0.508 (reading: below 0.25) |
| I. Both arms pass | false | H1 arm on weak, arm off weak |
