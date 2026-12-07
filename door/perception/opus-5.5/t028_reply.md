HYPOTHESIS: The target environment's handle_pos sensor reads the handle 1.0 cm too far in world +x, a constant offset in every episode and phase, plus 3 mm white noise. The policy steers the gripper by that reading, so it stops about 1.1 cm short of the clearance it needs beside the handle. The fingers hit the handle, the gripper never opens and the arm stalls.

FINAL ANSWER

**DIAGNOSIS.** The target environment differs only in the handle sensor; the robot, the door and every other observation are unchanged. handle_pos, and handle_to_eef computed from it, carries a constant +1.0 cm offset along world x plus about 3 mm of independent noise per axis per step. door_pos, joints, eef and gripper readings are identical to training.

The policy approaches the handle from the +y side. It first moves the gripper to a set point of about +2.4 cm in observed x error, then sweeps in −y past the handle. Because of the offset, the gripper actually stops with only about 1.2 cm of true clearance. The fingers then collide with the handle and the gripper never opens. a[2] stays saturated at −1 and the arm stalls about 4.5 cm from the handle for the rest of the episode. This is the same failure the policy rarely shows in training. In a few episodes it instead gets a poor grasp and only partly turns the handle.

**EVIDENCE.**
- **Episodes are otherwise identical.** At t=0, matched episodes differ only in handle_pos and handle_to_eef.
- **The offset is constant.**
  - Before contact the error is +10.0 mm in x (SE 0.1 mm) and about 0 in y and z, with 0.6 mm spread across the 20 episodes.
  - It does not depend on door rotation (correlation −0.04).
  - It stays between +8.9 and +10.7 mm while the handle turns and after the door opens.
  - The per-step noise has a standard deviation of 2.9 mm and lag-1 autocorrelation of about 0.
- **Removing the offset moves the approach by the right amount.** Taking the offset out of the target inputs during the approach moves the predicted gripper position −1.2 cm in x in all 20 episodes. This uses a Jacobian fitted from the data (R² 0.96–0.999).
- **Clearance at the handle explains the outcomes.**
  - True clearance has a median of 0.023 m in training and 0.012 m in the target.
  - All 6 training failures had clearance ≤ 0.019, and all 74 training episodes above 0.019 succeeded.
  - A simple model of success against clearance predicts 0.66 for the original policy in the target (observed 0.70) and 0.95 in training (observed 0.94).
- **Fix A removes the systematic error.** On 762 target states before contact, where the true handle position is known, I compared actions with what the policy does on clean readings:

| | Mean error a[3] | Mean error a[7] | Gripper drift (mm/step, x) | a[7] sign flips |
|---|---|---|---|---|
| Original policy | +0.146 | −0.153 | +0.32 | 12.3% |
| Fix A | ≈0 (all outputs ≤0.003) | ≈0 | ≈0.00 | 2.0% |

The 2.0% of sign flips left after Fix A come from the noise alone. The gripper responds to the sign of a[7], so these flips matter.

**FIX.** I re-calibrated the sensor inside the first layer by changing one tensor:

b0 ← b0 − W0[:,3]·(0.010/σ_handle_pos.x) − W0[:,10]·(0.010/σ_handle_to_eef.x)

This is a cause-based edit to the input pathway, not an override.
- **It is exact.** No handle input reaches the normalisation clip (largest |z| is 4.8). The edited network on raw target data matches the original on corrected data to within 9e-8.
- **It has to act on the input direction.** The handle-x signal is spread across many hidden units: correcting the 80 most influential units removes only about 75% of the error.
- **Fix B, the main alternative,** rebuilt the handle reading from the clean door sensor plus a geometry model fitted to training data. It removes both offset and noise, but leaves per-episode errors of about 7 mm while approaching and 13 mm while turning. Its numbers are 6.6% sign flips in the target and 15% while turning in training, with predicted success of about 0.89 in both environments.
- **A blend of the two** reduced the action error only slightly (0.027 vs 0.029) and added its own systematic error.
- **Extra clearance margin, rejected.** Adding 2–3 mm of clearance was predicted to gain 2–3 points. It would rely on clearances beyond anything observed and amounts to a tuned set point, so I left it out.

**EXPECTED.** Target success of about 95% (roughly 90–97%), matching training, because the clearance distribution goes back to training's. The prediction stays at 0.90–0.98 if the true offset is off by ±3 mm, and my estimate is accurate to ±0.1 mm. The remaining noise adds only about 0.1 mm/step of jitter, and target episodes that cleared the handle opened the door as fast as in training.

In the training environment the edit acts like a −1 cm sensor error, so the gripper keeps about 1.1 cm more clearance. 28% of episodes would then be outside the range seen in the data, so that score is uncertain, though probably high.

**CODE.** Run 14 computed and saved the edit, using the normalisation constants from run 12 and the offset estimated in runs 5 and 13. Runs 18–27 checked it, and run 27 confirmed that only b0 changed and that it equals the formula above. A copy is in /work/best_1.