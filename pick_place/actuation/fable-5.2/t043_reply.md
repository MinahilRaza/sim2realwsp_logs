HYPOTHESIS: The target environment has a slower, softer arm (about 0.71x joint speed, fitted kp about 22 vs 48) plus a 2-step action dead time; the policy reads the lower joint velocities as "approach finished", so it commands the gripper closed mid-approach, the fingers flap, and the carton is knocked over or badly grasped.

FINAL ANSWER

**DIAGNOSIS**

The observations in the target environment are consistent with training; what changed is actuation, in two ways:

- **Dead time:** every one of the 8 action channels takes effect exactly 2 control steps late.
- **Slower arm:** the arm tracks its joint targets more softly, so every joint moves at about 0.71 times its training speed. The arm behaves like the training arm slowed down in time.

The policy keeps its gripper open during the approach using joint velocity as the cue. Joints 1, 3, 5 and 6 push the gripper command negative while they move, and joint 4 pushes it positive. With the arm 0.71 times as fast, that "still moving, stay open" signal is too weak, so the gripper command turns positive while the hand is still far from the carton. The fingers then flap, the hand arrives half-closed, and the carton is knocked over or badly grasped. The dead time is a secondary effect, and I found no single-observation edit that compensates for it.

**EVIDENCE**

- **Outcome:** target success is 11/20, against 18/20 on the matched training episodes and 86/100 overall. Every phase starts later (median grasp step about 140 vs 80).
- **Dead time:** the action-to-motion impulse response is zero at lags 0 and 1 on all channels, and finger motion is shifted by 2 steps at unchanged finger speed.
- **Arm speed:** the saturated joint speed is 0.0057 rad/step in the target vs 0.0080 in training. The ratio is 0.70-0.72 on all seven joints (mean 0.709). A one-step model fit gives kp 21.7, kd 9.65 in the target vs kp 48, kd 14.7 in training.
- **Failures:** six of the nine target failures (episodes 1, 2, 9, 10, 16, 18) show the finger flapping (finger travel 0.02-0.038 m during the approach). Episodes 5 and 19 also fail in training, and episode 13 is a carry edge case.
- **Causal test:** on 505 matched approach states, swapping training joint velocities into target observations moved the median gripper command from -0.31 to -1.01 and the close share from 28% to 0%. Swapping positions or poses did nothing. Dividing target velocities by 0.71 gave a 3% close share (training 10%).
- **Premature closing:** on first-approach states with the hand more than 12 cm from the carton, the close-command share is 0.246 in the target vs 0.080 in training with the original weights.
- **Emulation on training data:** scaling velocities by 0.71 on all 100 training approaches raised the original net's close share from 0.18 to 0.62, in every episode and every carton region.

**FIX**

This is an input-reading rescale, not an override: the network's own computation is kept and only its reading of joint velocity is matched to the slower arm.

- `W0[:, 35:42]` (the joint-velocity columns) is divided by 0.71.
- `b0` gets the matching mean correction, `b0 += W0_orig[:, 35:42] @ (mean_v/std_v * (1/0.71 - 1))`.
- No other tensor is changed.

The edited net on a target observation computes exactly what the original net computes on the same observation with velocities divided by 0.71 (max difference 4e-7).

Alternatives compared by forward passes on recorded states:

| Candidate | Result |
|---|---|
| Velocity rescale (submitted) | Start-of-episode gripper shift 0.44 → 0.06; arm action mismatch 0.334 → 0.211 |
| Gripper bias of -0.45 / -0.9 | Fixes only the sign; cuts the hold-phase close share to 0.067 / 0.237 and releases 3-5.5 steps early |
| 2-step anticipation through the velocity columns | No effect (approach close share 0.305 → 0.337) |
| Arm output gain x1.41 | No effect on the gripper cue; arm action mismatch worse (1.06) |

**EXPECTED**

I expect roughly 75-85% success in the target environment; there is no simulator, so this is a prediction from forward passes, not a measurement.

- **Premature closing:** on far-approach target states the close share drops from 0.246 to 0.025, and it falls to 0.12 or below in each of the 20 episodes.
- **Holding:** commands while holding the carton are preserved (close share 0.874 → 0.919), and release comes about 1 step later.
- **Robustness to the scale factor:** the effect is smooth, not tuned. For scale 0.60 / 0.65 / 0.71 / 0.78 / 0.85 the coarse pre-grasp close share is 0.256 / 0.261 / 0.271 / 0.289 / 0.314, against 0.380 unedited.
- **Ceiling:** if all six flapping failures are fixed the result would be about 17/20; the two episodes that also fail in training and the carry edge case are not addressed.
- **Residual risk:** the dead time is not compensated, so gradual finger closings may still bounce. Recorded target re-openings of 0.009-0.019 m still ended in success.
- **Training environment:** success there will probably fall somewhat below 86%, because the edited net over-reads velocity and closes slightly later (far-approach close share 0.080 → 0.003; actions change by 0.06-0.09 on average).

**CODE**

The submitted edit was computed and saved in run 33 (per my notes, since the earlier conversation was closed). Runs 39 and 41 verified that `/work/edited` equals `/work/best_1` and the recomputed edit, with only W0 columns 35-41 and b0 changed. Runs 40-42 supplied the final speed-ratio and close-share numbers.