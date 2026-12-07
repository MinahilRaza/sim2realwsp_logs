HYPOTHESIS: The target cube is larger (about +3.5 mm half-size) and heavier (about +0.04 kg). The extra weight makes the hold sag, because the policy has no integral action. The larger size also removes lateral finger clearance, which causes some stalls.

FINAL ANSWER

**DIAGNOSIS**
- The target cube is physically bigger and heavier, with the same robot, observations and actions. Its resting z is 0.8243 against 0.8207 in train (+3.5 mm). Its half-size is 2.38–2.48 cm against 1.98–2.17 cm, and the held finger width is about 0.050 against 0.042. At the same density it weighs about 0.04 kg more; I fitted 0.041 kg from joint actions against J_z, with correlation 0.97.
- **Hold sag (main cause).**
  - The policy sets joint targets as q + 0.05·a and has no integral action, so extra payload only shifts its hold equilibrium. The target hold sits about 9 mm lower (eef z 0.8549 against 0.8639).
  - The cube also slips and sits at a diagonal or wide grip. Its z ends at about 0.837–0.845, near the 0.84 success threshold, so episodes 10 and 15 fail by 2–3 mm.
- **Stalls (secondary).** The larger cube leaves less lateral clearance for the open fingers. In 2 of 20 target episodes (2 and 18) the fingertips land on the cube top and the hand never reaches cube height before step 150; the same happens in 2 of 100 train episodes. Episode 2 failed this way. The policy then reads "stopped" and closes the gripper too early.

**EVIDENCE**
- **Success and returns.** Matched episodes give 17/20 success in the target against 19/20 in train, with returns 366 against 402. Approach dynamics are identical in the two environments. The three target failures are episode 2 (stall) and episodes 10 and 15 (low hold, cube z about 0.837).
- **Hold commands.**
  - Using Panda forward kinematics (calibrated to 0.05 mm rms against eef_pos), the mean commanded z in hold is −0.70 mm/step in train and +3.95 in the target. That is a Δw of 4.64 mm/step.
  - The target hold is 8.95 mm lower. The implied equilibrium slope is therefore k ≈ 0.52 mm/step per mm.
  - Adding Δw returns the policy to a train-like state whatever the exact k.
- **Hold quality.** In successful target holds the median cube z is 0.8506 against 0.8644 in train, with 10.2% of steps below 0.845 against 1.4%.
- **Gate (layer-1 unit 125).** It is +1 in hold and −1 in approach, and far the best detector: margin 0.95 against 0.28 for the next unit. In the target hold it dips (pre-activation 2.3 against 3.3; 17.8% of hold steps below 0.9 against 0.5%). The causes are diffuse: finger-width reading, cube z and x, and wrist angle.
- **Timing.** The E2 add exceeds 3 mm/step only about 4 steps after the first sustained close. By then the policy's own commanded Cz has turned from −3.5 to +13 mm/step, so the edit never pulls the hand off an unclamped cube.
- **Rejected alternative: lateral gain.** The realised closed-loop y gain is only about 0.018 per step, because y motion goes through heavy joints 0 and 2 whose commands partly cancel. Scaling the g2c-y input by 1.5–3 changed the joint-2 action by about 0.6 and flipped the gripper sign in up to 7% of late-approach steps. A constant y shift would leave a lateral bias throughout the hold. I rejected both because I could not verify them offline.

**FIX**
- **E1 – input calibration (kept as a faithful calibration).** The b0 change is an exact input shift of cube_pos z (obs 2) and g2c z (obs 9) by −3.5 mm, matching the cube-size difference. Alone it is nearly neutral: commanded z changes by −0.03 to −0.19 mm/step, and the gripper sign is unchanged in runs of 3 or more steps.
- **E2 – payload feed-forward through the policy's own hold detector.**
  - I added d/2 to W2[:,125] and to b2 on the joint rows 1–5 only. The gripper row is untouched.
  - The output is d·(1+g)/2, where g is unit 125's activation: zero in approach, d in hold.
  - d is the joint-space direction proportional to J_z (the payload-gravity direction) at the hold pose. Its size is 1.75× the physical weight difference.
  - The factor was raised from 1.5× to 1.75× to cover the gate dips in wide-grip episodes (1, 10, 15), where the add was only 3.4–4.3 mm/step instead of 4.8.
  - This is a gated feed-forward, so it is an override-type edit. It uses a native hold detector and a physically derived size, not an invented controller.
- **Alternatives compared offline.**
  - An ungated bias changes the approach.
  - An arm gain of ×1.3 raises equilibrium only 1.4 mm and disturbs the approach five times more.
  - A finger-width remap adds a y push in hold with no demonstrated benefit.
  - Input scaling of g2c y and a y shift were rejected for the reasons above.

**EXPECTED**
- **Hold.** The hold add is 5.6 mm/step in both environments. For the 19 non-stall target episodes, the last-step cube z predicted from z + add/k exceeds 0.84 in all of them for k from 0.35 to 0.8. Episodes 10 and 15 are predicted at 0.8431–0.8465, a margin of 3–6 mm, the thinnest part of the prediction. The fraction of last-100 steps above 0.84 rises from 0.869 to about 0.98–0.99.
- **Training range.** The predicted target hold eef z is 0.862–0.866, inside the training hold range (median 0.863, 95th percentile 0.873). The training environment hold is predicted at 0.871–0.875, near the upper end of that range.
- **Success rate.** I expect about 88–92% in the target and about 91% in training, with a standard error of 2–3 points. This is a prediction from forward passes, not a measurement.
- **Remaining risk.** Stalls on rotated, larger cubes remain (about 5–10% of episodes, roughly half of which recover) and are not fixed. The prediction also assumes the target payload is about 0.04 kg heavier. If it is lighter, the over-compensation raises the hold and costs nothing for success. If it is heavier by more than the 1.75× margin, hold would sag again.

**CODE**
- The edit is built in these runs:
  - Runs up to 40 (earlier session): E1 (b0 shift) and the 1.5× E2, saved and copied to /work/best_1.
  - Run 64: builds the final E2 as 7/6 of the best_1 delta, re-saves b0, W2 and b2, and copies them to /work/best_2.
  - Run 65: verifies shapes, dtypes and finiteness and records the notes.
- The evidence comes from runs 42 (failure traces), 46–47 (FK and realised gains), 49 (policy y sensitivity), 52 (hold equilibrium), 53 and 61 (E2 timing), 54–56 (gate), 58–60 (audit and attribution), 62–63 (offline prediction and hold range). The earlier rejected y experiments are runs 44, 45 and 50.
- I am not certain of the exact run numbers of the earlier E1 and 1.5× E2 saves, only that they were saved within the first 40 runs and kept in /work/best_1.