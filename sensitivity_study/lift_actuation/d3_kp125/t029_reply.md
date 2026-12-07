HYPOTHESIS: The target delays all 8 action channels by 3 control steps (150 ms) and makes the arm respond about 1.22 times more strongly. The delay destabilises the lateral/yaw feedback (joints 0, 2, 4, 6), and the resulting limit cycle also lengthens the negative runs of the sign-integrating gripper command, so grasps are missed or lost.

FINAL ANSWER

**DIAGNOSIS.** Two things differ in the target. Both are visible in the recorded dynamics.
- **Delay:** every action, arm and gripper, takes effect 3 control steps late.
- **Gain:** the arm moves about 1.22 times further per unit of action. The lower velocity decay (about 0.40 against 0.44 per step) suggests a stiffer joint controller, but I did not establish the cause.

The policy's position gains are too high for a 150 ms delay. The lateral/yaw joints fall into a limit cycle at about 1.3 to 1.4 Hz. The gripper behaves as an integrator of sign(a7) at 0.2 per step, so longer runs of negative a7 drain the closing command. How cubes are lost is only partly explained. Seed 6 slipped before the gripper opened, and most threshold crossings in seeds 36 and 40 look like height dips with the cube still held.

**EVIDENCE.**
- **Delay:** initial observations are identical in matched episodes. The first arm motion is at step 4 in 20/20 target episodes and step 1 in training. The first displacement is 1.219 to 1.229 times training on all 7 joints. The lag-3 model fits best on every joint tested, and the gripper profile is identical but 3 steps late.
- **Oscillation:** joint-velocity power at 0.5 to 2.5 Hz, target over training, is 26.7, 0.9, 34.6, 1.8, 33.4, 4.4, 30.8 for joints 0 to 6. The linear loop predicts 1.4 to 2.0 Hz and the measured peak is 1.33 to 1.4 Hz.
- **Stability:** the critical gain of the lateral rows on the target plant is 0.42 to 0.70 (median by set), 10th percentile 0.35. For the vertical rows it is 1.0, 10th percentile 0.85.
- **Gripper:** the integrated sign(a7) model has R2 0.99 in both environments. While grasped, negative a7 runs of 4 or more occur 0 of 6202 times in training and in 33% of 222 in the target.

**FIX.** Rows 0, 2, 4, 6 of W2 and b2 are multiplied by 0.175. Nothing else changes; rows 1, 3, 5 and the gripper row 7 are the original. This is a gain edit to the policy's own output ("how strongly it acts"), with no gated controller and no input or hidden-layer change. The scale is half the lateral group's 10th-percentile critical gain. I fixed that 6 dB rule before seeing critical gains, and began applying it per group after seeing the joint-group split.

**Alternatives compared.**
- Uniform arm scaling at several strengths (0.82 down to 0.175). The 0.175 version failed the 350-step time bar, with an estimate that I later found unreliable.
- A W0 velocity predictor. At T = 0.1 to 0.2 it worsened stability at the same output scale. The version derived from the plant gave about the same as plain scaling.
- Attenuating velocity and acceleration inputs. The critical gain fell (0.20 to 0.25 against 0.35) and the held action changed.
- B (lateral 0.175, vertical 0.425). I saved it in run 22 and found it wrong in run 23. Joint 1's raw output exceeds 1 in 99% of far training states, so scaling row 1 left its command near 1 and the hand would come down without closing x. I dropped it in run 26.
- C (vertical 0.82), D (0.6) and G (row 1 at 0.352).

**How the final choice was made.** No candidate passed all the bars in run 25. Some bars I added after B failed, and I redefined one after seeing its values. My last rule was written before its result: leftover x error within 1 cm of the original and at most 5% delay-only failures. None qualified, and F was the pre-declared fallback. F has the weakest linear stability of the final candidates C, F and G: 51 of 480 states fail only with the delay, against 12 for C and 2 for G. Held states are stable at delay 3 in 0.68 (training held) and 0.89 (target held). I kept F because it preserves the vertical-plane path (predicted leftover x 0.035 m against 0.031; C 0.049, G 0.009). A reader who weighs stability above path fidelity could reasonably prefer G.

**Errors found on the way.**
- The run 7 claim that a7 acts like a saturating integrator was inferred from confounded bins. Run 17 tested it properly, and the integrator of sign(a7) is the model that survived.
- The hold rows of runs 9 to 16 and 19 used a wrong perturbation while the cube was grasped. I corrected this in run 20.
- The hold-shift estimate in run 16 was invalid.
- I looked at many variants, and my reported numbers are surrogate numbers.

**EXPECTED.** I could not run either environment. The main prediction is that the lateral oscillation largely disappears, so a7 spends far less time negative while grasping and the cube is not dropped or missed as often. Vertical-plane oscillation is the main remaining risk. If the fix works, target success should rise above the original's rate, which is unknown because the 10 + 10 episodes were selected. I cannot give a trustworthy success rate. My confidence is moderate that the edit helps and low that it reaches the 91% seen in training. In training, only lateral speed changes, and lateral alignment should still complete before descent (slowest lateral constant about 27 steps against a descent of about 100 steps). The edit does not depend on the recorded episodes' particular states, but it does depend on the fitted plant and on a linear model that ignores saturation and contact. I have not shown that it holds at other delays or gains.

**CODE.** The submitted edit was computed and saved in run 27 (rows 0, 2, 4, 6 of W2 and b2 scaled by 0.175), using the helper `vecscale` and `sv` defined in run 24. The earlier edit of run 22 (B) was dropped in run 26 and is not part of the submission. Supporting analyses are runs 2 to 26.