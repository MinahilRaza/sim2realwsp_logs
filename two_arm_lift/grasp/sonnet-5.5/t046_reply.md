HYPOTHESIS: In the target environment robot0's gripper actuator is weaker (its fingers close and open about 1.8x slower); the policy reads robot0's finger velocity as a "closing is nearly done" signal, so in the target it lifts robot0's arm before the fingers have clamped, which leads to missed or off-centre grasps that later slip.

FINAL ANSWER

**DIAGNOSIS.** Only robot0's gripper changed in the target environment. Its finger actuator is force-limited: the fingers move about 1.8x slower, with a flat speed cap near 0.002 m/step, and grip more weakly. robot1 and the arms are unchanged. The policy has learned to time robot0's lift from robot0's finger velocity. While the fingers close fast, the lift is held back; as they slow down, the arm starts rising. In the target the closing speed is low from the start, so the policy treats closing as almost finished and raises robot0's arm before the fingers clamp. The fingers then either miss the handle (seeds 11, 65, 72) or catch it off-centre, and the pot later slips out while a7 is still positive (seeds 56, 73, 79).

**EVIDENCE.**
- **Where the shift is:** matched episodes are identical at t=0. At t=1 only robot0_gripper_qpos and robot0_gripper_qvel differ.
- **Finger speed in free space (p75):** training robot0 0.00343 m/step closing and 0.00366 opening. Target robot0 0.00197 closing and 0.00200 opening, flat across finger positions. That is a ratio of 1.74 closing and 1.83 opening. robot1's ratio is 1.01.
- **What drives the early lift:**
  - In a sweep over training pre-lift states, the policy's lift intent L0 is about 0 at the training closing speed (-0.07 m/s).
  - It rises to +0.5..1 at the target cap (-0.04 m/s) and to +1.6..2 at standstill.
  - Finger position barely matters: open versus closed only moves the lift from 2.0 to 2.46 mm/step.
- **Late-closing states (gap 0.025-0.05 m), mean L0:**
  - Training: -0.04 (43% of states > 0).
  - Target, original policy: +0.46 (66% > 0).
  - In the failing target episodes robot0's arm rises 40-62 mm during closure.
- **Drops from more than 0.2 m:** 1 of 100 training episodes, 4 of 20 target episodes, 3 of which are robot0 slips.

**FIX.** Edit A is a physically motivated input rescaling, not an override. I scaled the two W0 columns that read robot0's finger velocity (obs 67 and 68) by k = 1.8, the measured speed ratio; it was not tuned. I added the matching offset to b0 (b0 += W0[:,c]·(k−1)·mean_c/s_c). The network now reads target finger speeds as if they were training speeds, so its own timing logic is restored.
- **Late-closing L0:** target -0.03 (45% > 0), which matches the training reference of -0.04.
- **Failure-window lift intent:** the positive lift summed over closing windows of the failing target episodes falls from 1.90 to 0.78.
- **Held-phase actions:** barely change (mean change 0.012-0.017). Gripper sign flips while held: 0.
- **Clipping caveat:** the edit equals "feed 1.8x velocity" except in about 0.1-0.16% of states. These are finger-contact transients where 1.8x would exceed the clip of 10. I checked them all (runs 42-44): none falls in an intact two-arm hold in the target. They are either pre-lift spikes where a15 was already about 0, or robot0 snaps after the handle was already lost.
- **Alternatives compared:**
  - A2 (the same rescaling restricted to 159 units): target L0 -0.01 and failure-window score 0.82, so no gain. It shifts the training environment more (L0 -0.20).
  - F (a hand-built override gate on repurposed units that pushes robot0's arm down while its fingers close): overshoots, with target L0 -0.31, and flips a7 in 4.7% of target grasp_low states.
  - Both were rejected.

**EXPECTED.** Shift-caused failures were 7 of the 10 recorded target failures. I expect most of them to recover, with target success clearly above the original's, likely approaching the 85-90% seen in training. This is moderate confidence: the prediction comes only from offline forward passes, since there is no simulator. The fix is robust because it corrects the cause, the misread velocity signal, for every pot pose rather than for particular episodes. Its single parameter is a measured physical ratio. The training environment may lose a few points, mainly through changed approach-phase actions (mean max change about 0.2).

**CODE.** Edit A was computed and saved in a run of the previous session. Its run number was not recorded in the notes; it falls between runs 30 and 40, after the F comparison. Run 41 recomputed A from the original weights and confirmed it is bit-identical to /work/edited and /work/best_1, with W1, b1, W2 and b2 untouched. Runs 42-44 checked the clipping side effect.