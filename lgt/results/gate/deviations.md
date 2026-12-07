The gate ran on the RTX 5090 of Munish, not on the machine of Logan. Claude Code wrote the code of `src/lgt/` and `scripts/` on 2026-12-07; the code was not committed when the runs started, so each run record holds a hash of every code file.
Step 2 runs two training jobs at the same time, one for each form. The short run measured 2.7 GiB of GPU memory for one job before this choice.
A run that fails the participation ratio rule (P2) does not stop the gate. The failure is recorded under `runs/gate/rule_failed/` and the other runs continue. PLAN.md prompt 0, rule 8 says stop.
The PCA output is divided by one number, the standard deviation of the projected fit set, so that the stored float16 features have unit size. PLAN.md 5.3 does not state this.
On a GPU the frozen backbone runs in half precision. Step 0 fits the PCA and the probes on the same path.
Step 0 scenes show the robot in touch with the box in half of the cases and at a free pose in the other half. PLAN.md step 0 does not state the robot pose.
The offline data of seed s uses env seed 100 + s, so that it differs from the online episodes of the run with seed s.
The action generator of an evaluation has the seed env seed + 9,000,000. A reviewer found that with equal seeds the first policy noise repeats the random numbers that drew the start and the goal.
A map named `whitened` (a rotation between whitened latents, chosen without labels on the selection scenes) is reported next to `ridge`. It is in no rule of section 10. Reason: on the selection scenes of an early pair file the plain rotation read the box position at 0.5 m and a ridge map at 0.15 m, which is case E of section 11.4, and that case names whitening as the next test.
Before any swap ran, the position read of several map variants was inspected on the 1,000 selection scenes of one pair file made from unfinished checkpoints (pusher step 4,000, gripper step 5,000, arm on, seed 0). No report scene and no report seed was used. No rule and no primary map changed after this look.
The same-form pairs run in one direction only: seeds (0,1), (1,2), (0,2) with the lower seed as the donor.
Rule G1 uses the report seeds 3000 to 3005, as PLAN.md step 3 states. So the runs that enter the swap test are judged on the same episodes that give the `native` success. This makes retention conservative.
The body model has an error floor near 0.35 for the pusher, because the touch flag flips in 45 percent of the scripted transitions and proprioception cannot predict it.
The P2 threshold is 2, not 4 (PLAN.md section 15, decision 3; decided by Munish on 2026-12-07 before any swap ran).
The world model target is the live encoder with a stop-gradient, not the Polyak copy (PLAN.md section 15, decision 4; decided by Munish on 2026-12-07). All 18 runs started again after this change; two finished runs and one unfinished run of the first version are in `runs/ema_*` and are in no table.
The own task of `ema_pusher_dinov2_on_s0` ran on the report seeds 3000 to 3005 before the restart (search success 0.971). The decision to restart did not use this number.
The same-form pairs leave out the maps random, shuffled, and oracle and the second variant, to save GPU time. Rule Q3 needs rotation_k, mean, and native only.
The code was committed and pushed on 2026-12-07 near 15:20, while the gate ran. No code file changed in that commit. The runs before it record commit 98504ae with a dirty tree, and the runs after it record a later commit. The file hashes in each record show that the code is the same.
