HYPOTHESIS: The target gripper's command ramp is about 3x slower (2.6–3.1x) in both directions. The policy reads the slow finger closing as fingers that have almost stopped, so its lift starts before the fingers reach the carton.

FINAL ANSWER

**DIAGNOSIS**
- **The only difference is the gripper speed.** Matched train and target episodes are identical at step 0. The first divergence, at step 1, is only in gripper_qvel. Arm kinematics and dynamics match: my forward-kinematics model fits both environments to under 1 mm.
- **The gripper ramp is slower.** Free finger speed is 0.041 m/s (width) in the target versus 0.107–0.127 m/s in training. The slow-down is the same for opening and closing, and the response does not depend on |a7|. Opening after an open command starts 19–23 steps later instead of 7.
- **The policy times its grasp for the fast gripper.** It descends to grasp height while closing, then switches into a lift. The switch is a group of hidden units (h1 units 58 and 19, with 130 and 3 flipping the other way). It is driven mainly by arm joint velocity and acceleration, and only weakly held back by finger closing.
- **Why the grasp fails in the target.** In training the switch fires at finger contact (width 0.053–0.057). In the target the slow closing velocity reads as almost stopped, which weakens the descend drive. The switch then fires at width 0.063–0.073, the arm rises, and the fingers close on nothing.
- **Grasp failure is the main mode.** 8 of the 10 target failures had no two-pad grasp. Four of those (seeds 3, 10, 14, 21) also show the gripper command briefly turning negative during closing. That is harmless with the fast training ramp but stops the slow fingers part-way.
- **Two drops come after disturbed lifts.** Seeds 4 and 17 were still lifting over the compartment. The policy waits for the shoulder joint (joint 1) to stop moving before releasing, so it opened 22–28 steps late, and the long opening delay put the carton at x ≈ -0.17, outside the compartment.
- **Normal releases still land inside.** Target cartons land at x -0.005 to -0.056 and end at x -0.068 to 0.008.

**EVIDENCE**
- **Finger speed ratio** (train/target, plateau): 2.63 at the training median and 3.08 at its 75th percentile, identical for opening and closing.
- **At the steps where lifts began too early** (finger width over 5.5 cm): the original policy keeps descending in 1 of 10 cases; with the fix it keeps descending in 5 of 10. Holding units 58 and 19 in their pre-lift state also turns these lifts into holds.
- **Per-step descent while closing:** -22.3 mm/step in training, -15.9 for the original in the target, -22.4 with the fix. The fix restores training-like behaviour per step.
- **Release timing is essentially unchanged by the fix.** In the target, 6 of 8 releases start on the same step and 2 start one step earlier. In training, 68 of 75 are unchanged.
- **Lift and carry are barely affected.** In target successes the intended hand motion during lift changes by about 2 mm/step out of about 50, and the gripper command never changes sign there.

**FIX**
- **What I changed:** a sensor recalibration of what the network reads from its inputs. The W0 columns for gripper_qvel (inputs 62 and 63) are multiplied by k = 3.05. b0 gets a matching correction (+W0col·mean·(k−1)/sd), so the network sees the same thing as if the finger velocity itself were multiplied by 3.05.
- **Why:** the target fingers move about 3x slower, so this restores the policy's own "fingers still closing, keep descending" reading. It is symmetric, so opening is recalibrated the same way.
- **Clipping does not interfere:** normalised target values stay below the clip of 10 (maximum 8.2).
- **Alternatives I compared and rejected:**
  - Shifting the gripper-command bias (b2[7] ± 0.5) to close or release earlier: no arm benefit (1 of 10 holds), and it flips the gripper sign in 7–8% of target carry states and 20–34% of training carry states.
  - Strengthening finger-closing inhibition directly into the lift units: clean for unit 19, but unit 58's pathway has mixed signs, so it would mean hand-picking connections. It could also make the hand press down on the carton.
  - Reducing the policy's sensitivity to joint acceleration: it does not remove the brief negative gripper commands and it delays both close onset and release.
- **Choice of k:** k = 2, 3.05 and 4 give similar results (5, 5 and 6 of 10 holds), so k = 3.05 (the plateau ratio) is not a tuned threshold.

**EXPECTED**
- **Target:** the fix should mainly cut the early-lift no-grasp failures. My guess is a gain of roughly +10 to +20 points over the original target success rate, with low confidence. There is no simulator, and the single-step tests are on states produced by the original policy, not by the edited one.
- **Not addressed:** the brief negative gripper commands that stall the slow fingers (about 4 of 10 target failures), and late releases after a disturbed lift.
- **Training environment** (reported only): actions change when the fingers are moving (mean |Δa_arm| about 0.44 before the grasp). Training-environment success may drop somewhat.
- **Robustness:** the fix does not depend on particular episodes or set points. It should keep working if the gripper slow-down were anywhere in about 2.5–3.5x.

**CODE**
- **Edit computed and saved:** runs 38–39.
- **Edit verified:** run 67 (saved edit equals make_qvel_scaled(3.05), plus the comparison metrics) and run 76 (clipping check, and backup in /work/best_1 matches).
- **Supporting analysis:** runs 41–75.