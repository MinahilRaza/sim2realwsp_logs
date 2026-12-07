HYPOTHESIS: In the target environment robot0's gripper closes at half speed, so the finger-velocity signal that holds robot0's arm at the handle while its fingers travel is half as strong; robot0's hand rises before its fingers have clamped handle0, giving high, missed or slipping grasps.

FINAL ANSWER

**DIAGNOSIS**

The only difference I found in the target environment is that robot0's gripper moves at half speed. Its set-point slews 0.1 per step instead of 0.2, in both directions; the arms, robot1's gripper and the pot behave as in training. Closing on handle0 therefore takes about 21 steps instead of 9.

The policy has no clock. It holds robot0's arm at the handle ("keep approaching, do not lift") mainly by reading robot0's finger velocity (observations 67 and 68). At half speed that signal is half as strong, so the hold releases while the fingers are still open. Robot0's hand rises before the clamp, and handle0 is gripped too high, missed, or slips later.

Robot1 clamps on time and lifts on its own schedule, which adds some pot tilt. That also happens in training when robot1 clamps first, and it was tolerated in the target episodes where robot0 waited, so I did not change it.

**EVIDENCE**

- **Gripper speed:** a finger model (slewing set-point plus position servo) fits training robot0, training robot1 and target robot1 with slew 0.2 (error 0.04–0.08 mm). It fits target robot0 only with slew 0.1 (0.034 mm; with 0.2 the error is 3.8 mm). Finger closing speed is about 0.064 m/s in training and 0.034 m/s for target robot0.
- **Timing in training:** robot0's hand rise is locked to its own grasp (rise step = 0.99 × first-grasp0 step + 7), and comes 3–6 steps after the grasp in the central 80% of episodes.
- **Timing in the target:** the rise comes 1–8 steps before the grasp in 9 of 17 episodes, including failures 11, 56, 68, 73 and 79.
- **Grasp height:** at first contact the handle sits 11–17 mm below the grip site in failures 56, 73 and 79. The training 5–95% range is -7.5 to +17.7 mm, and target successes lie between -3 and +18 mm.
- **Localisation by patching:** swapping robot0's finger velocity between waiting and lifting states changes robot0's lift command by about 18 mm/step, the largest single input group (robot0 joint velocity is next at 17.5). The effect is spread over many first-layer units; the top unit carries 1.5 of 14.9.
- **Recorded target states** (robot0 at its handle, fingers travelling, hand not yet risen; 178 states from all 20 episodes):

| Weights | Robot0 command x, y, z (mm/step) | Share commanding lift above 5 mm/step |
|---|---|---|
| Training reference (original, training data) | -24.6, -6.5, -16.9 | 2% |
| Original, target | -16.0, -2.3, -7.0 | 22% |
| Edited (scale 2), target | -27.4, -7.1, -15.8 | 5% |

- **Robot1 already rising:** the edit still holds robot0 (-14.1 and -17.1 mm/step, against -15.2 and -19.8 in training).
- **Not explained by this mechanism:** seeds 11, 14 and 68 also fail in training, seed 28 is hard in both environments, and seed 53 is a gripper-dithering case that the edit changes only a little.

**FIX**

Kind of edit: rescaling two input columns for a physical reason, so the network reads robot0's finger speed as the speed it was trained on. It is not an override or added controller.

- `W0[:, 67:69]` (robot0_gripper_qvel) multiplied by 2.
- `b0 += W0_orig[:, c] * obs_mean[c] / sqrt(obs_var[c] + epsilon)` for c = 67, 68, so the doubling applies to the raw velocity rather than the normalised value.
- Nothing else changed.

The edited network on observations with halved robot0 finger velocity gives the same actions as the original network on the true observations (maximum difference 1e-15 over 50,000 training states). The factor 2 is the measured slew-rate ratio, not a value tuned to episodes.

Alternatives compared on the same recorded target states:

| Candidate | Deviation from training reference x, y, z (mm/step) | Early-lift share | Verdict |
|---|---|---|---|
| Original | 8.6, 4.2, 9.9 | 22% | — |
| Scale 1.5 | 2.5, 1.6, 5.1 | 12% | undershoots |
| Scale 2 (submitted) | 2.8, 0.6, 1.1 | 5% | best match |
| Scale 2.5 | 7.3, 2.3, 1.9 | 1% | overshoots sideways |
| Scale 3 | 10.8, 3.7, 4.1 | 1% | overshoots |
| Top-20 units only, ×2 | 5.9, 2.0, 0.8 | 6% | sideways error remains |
| Gripper bias `b2[7] += 1.0` (close earlier) | 8.6, 4.2, 9.9 | 22% | gate unchanged; flips 13% of gripper decisions and suppresses re-opening |

I also considered making robot1 wait for robot0's fingers and decided against it. Robot1's lift barely reads robot0's finger state (14.5 to 14.0 mm/step when the velocity is doubled). Its early lift appears in training too (26 episodes where it clamps first, 92% success), and in target seeds 0, 1, 4 and 6 it led by about 10 steps with about 4° tilt and all four succeeded.

**EXPECTED**

I could not run the edited policy, so this is a prediction from forward passes on recorded observations.

- **Target:** robot0 should hold at the handle through the longer closing and then lift as in training. I expect most target-only failures of the 56, 65, 72, 73, 79 type to be repaired and success to approach, but probably stay somewhat below, the training level — roughly 75–85%, with moderate confidence. The longer closing still lets robot1 start lifting first, and dithering cases like seed 53 remain.
- **Longer wait is safe:** the hand actually drifts only about 1.5 mm/step while the fingers travel, and target episodes that waited 13–16 steps had contact offsets within a few millimetres of their training twins.
- **Side effects:** when the fingers are still, arm actions change by about 0.006 on average, and gripper decisions flip in under 0.5% of target states.
- **Robustness:** the edit is not tied to pot pose, thresholds or particular episodes, and all 20 target episodes shift the same way (4–15 mm/step less lift during finger travel). A gripper-speed error of about ±25% still gives most of the benefit (scales 1.5 and 2.5 above).
- **Training environment:** the network now over-reads finger speed by a factor of 2 there. It holds harder while closing (-38, -9, -22 mm/step against -25, -6.5, -17) and never lifts early, so I expect a small loss at most. This is unverified.

**CODE**

The submitted edit was first computed and saved in run 36. Run 58 recomputes it from the original weights, saves it (bit-identical to the run-36 copy in `/work/best_1`, also copied to `/work/best_final`) and verifies it. The supporting checks are in runs 41, 44, 47 and 52–56.