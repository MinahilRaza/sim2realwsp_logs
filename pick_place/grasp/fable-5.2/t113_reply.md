HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2.4 mm/step instead of ~7), so the pre-closing fingers do not catch the carton during the descent; the hand is not braked at grasp height, runs on until the palm bumps the carton top, and that stop triggers firm close and lift together with the fingers still too wide; the release also completes ~13 steps late.

FINAL ANSWER

**DIAGNOSIS**

The only thing that differs in the target environment is the gripper: it responds about 3.1x slower to the same command. The arm, the observations and the task are unchanged.

- **What the policy does in training.** During the descent it pre-closes the fingers through a width regulator. The fingers catch the carton, which stands on the bin floor, and that grip physically stops the hand. The policy reads "hand stopped" from its joint-velocity inputs and issues firm close and lift together.
- **Why the grasp fails in the target.** The slow fingers lag the pre-close schedule and do not catch the carton. The hand keeps descending until the palm bumps the carton top and tilts it. That stop triggers lift and firm close at once, with the fingers still far too wide (14 mm in the replay, 15-34 mm in the worst recorded failures), so the carton is missed or squeezed over. Most recorded failures are of this kind (seeds 0, 3, 9, 10, 14, 18, 21, 22).
- **Why the release is late.** The training policy releases "on the fly". In the target the fingers let go about 20 steps after the open command instead of 7, so the carton travels further in -x. Seeds 4 and 17 were carried past the compartment edge, after a poor, tilted grasp.

**EVIDENCE**

- **Gripper speed.** Matched episodes first diverge in the finger position and velocity at step 1. An integrator model of the gripper fits a step of 0.183 in training and 0.059 in the target (position error 0.9 mm). Free closing is about 2.4 mm/step against about 7. The lag from open command to release is 7 steps (6-8) in training and 20 (18-22) in the target.
- **Lift trigger (counterfactual forward passes, 84 training reversals).** Substituting only the joint velocities from six steps earlier turns the lift back into descent: a1 goes from -2.08 to +2.27, a3 from -0.88 to +1.64, and the firm close a7 from +4.74 to -0.07. Substituting an open, still gripper, zero finger velocity, the earlier arm pose or the earlier carton-relative position leaves the lift in place.
- **Seed 22 traces.** In training the fingers reach 49 mm at step 73 and joint 1 velocity falls from 0.16 to 0. In the target the fingers are at 64 mm at the same height, the hand goes 16 mm lower, the carton tilts 5 degrees, and the reversal comes 5 steps late with the fingers at 53 mm.
- **Late reversals.** Five of the 6 target episodes whose reversal came 4 or more steps later than in training failed, against 5 of the other 14.
- **Replay of the original policy with the slow-gripper model.** The replay reproduces the recorded target opening at reversal to 2.1 mm. On training arm states the gap to the grasp opening at reversal is 13.8 mm with the slow gripper (13% within 5 mm), against no gap with the fast gripper (83% within 5 mm).
- **Release.** In training the carton is inside the compartment (2 cm margin) only about 5 steps before the release point. In the target the hand hovers on at about 5 mm/step and releases at x of -0.01 to -0.05 in well-grasped episodes (edge at -0.095).

**FIX**

I changed only the gripper row of the output layer (W2 row 7 and b2[7]); arm actions are bit-identical on all 60,000 recorded observations. This is a readout edit that shifts the timing of the policy's own gripper decisions, gated by existing phase-coding units. It is not an added controller.

1. **Earlier pre-closing in the approach (+0.9).** Seven saturated h1 units code the approach phase cleanly: 139, 130, 19, 58, 70, 25, 102. They read +1.00 throughout the approach, flip within about 3 steps of the reversal and stay flipped afterwards. I changed W2[7, u] by ±0.0643 on these units and added +0.45 to b2[7]. This lowers the pre-close set point by about 18 mm, so the slow fingers start roughly 10 steps earlier and catch the carton at the training grasp height. It is zero after the reversal.
2. **Earlier open command near the compartment (-2.0).** Units 2 and 76 read -0.99 in the approach and about +0.95 in the last 10 steps before the open command, and already feed the gripper with the opening sign. I changed W2[7, u] by -0.5 on each and added -1.0 to b2[7]. This advances the open command by a median 9 steps (p10 5, p90 13), deliberately less than the 13-step lag difference so the release is at worst 4 steps earlier than the training release point (5% of episodes 2 or more steps early).

Net change to b2[7] is -0.55.

Alternatives compared, on the slow-gripper replay over training arm states:

| Candidate | Result | Verdict |
|---|---|---|
| Plain gripper bias +0.7 | Same approach effect as the gated offset, but 13 close commands inside the release window | Rejected |
| Finger-velocity input x3.1 | Gap at reversal 14.1 mm (no change from 13.8) | Rejected |
| Release advance through the phase units | Spurious open commands just after the grasp in 8% of episodes | Rejected |
| Release advance through units 74 and 180 as well | These leak into the approach and cancel the offset | Dropped; kept 2 and 76 |
| Perceived finger-closing gain 1.5-2.5 with a larger offset | Good arrival window 51-73% | Rejected |
| Arm slow-down | Joints 1 and 3 saturated in 94% / 74% of approach steps; 3.1x slower puts 16% of episodes past 500 steps | Rejected |
| Constant approach offset 0.6-1.2 | 0.9 best and most even across gripper speeds: 81% / 89% / 85% at 15% slower / fitted / 20% faster | Chosen |

No h1 unit tracks descent progress consistently, so the offset is constant, not shaped along the descent.

**EXPECTED**

These are predictions from the gripper model and forward passes on recorded states; there was no simulator, so nothing was run in either environment.

| Slow-gripper model | Original | Edited | Training reference (fast gripper) |
|---|---|---|---|
| Gap to grasp opening at reversal | 13.8 mm | -1.5 mm | no gap |
| Within 5 mm at reversal | 13% | 82% | 83% |
| In the good arrival window | 26% | 89% | 94% |
| Predicted landing beyond the far edge | 7.5% | 0% | — |
| Predicted landing x (median) | -0.041 | -0.011 | -0.004 |

- **Recorded target episodes.** Finger arrival moves from a median 6 steps after the reversal to 3.5 steps before it, and 19 of 20 arrive within 4 steps. Seed 0 is still 7 steps late: it has a narrow grasp and a late closing drive.
- **Target success.** I expect roughly 70-80% over unseen episodes, with real uncertainty, because the contact tolerance is inferred and not measured. Remaining failures should be far or late-drive cartons whose fingers still arrive late, and a few near cartons whose fingers are too narrow at the carton top.
- **Robustness.** The edit is gated on phase units, not thresholds tuned to episodes, and stays above about 80% in the arrival window for gripper speeds from 15% slower to 20% faster than fitted.
- **Training environment.** I expect a clear loss, to perhaps 30-50%. With the fast gripper the fingers close about 10 steps early (arrival window 51%) and the release comes 9 steps early, at the entry edge of the compartment. A fixed anticipation cannot suit both finger speeds.

**CODE**

The submitted edit was computed and saved in run 105 (explicit construction from the original W2 and b2, then save_edit); a copy is in /work/best_1 and it was verified in runs 111 and 112. The supporting analysis is in run 84 (approach alternatives), run 89 (unit screen for 2 and 76), runs 99, 103 and 104 (offset size), run 107 (lift-trigger counterfactual), run 109 (input-gain alternative) and run 110 (release prediction).