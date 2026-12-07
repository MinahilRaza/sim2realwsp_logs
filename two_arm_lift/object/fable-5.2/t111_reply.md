HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.070 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's saturated, fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned and it stalls there; its absolute hold height also leaves the taller pot's bottom close to the 10 cm threshold.

FINAL ANSWER

Nothing here is a measured success rate: there is no simulator, so every figure for the edit comes from a contact-free predictor I fitted to the recorded data, or from forward passes on recorded observations.

**DIAGNOSIS**

- **What changed.** The target pot body is 20% larger while the handle loops keep their size. Body half-size is 0.084 m (training 0.070), the pot centre rests at z = 0.884 (0.870), and the handle sites sit at (0, ±0.169, 0.074) in the pot frame (training (0, ±0.155, 0.060)). The handles are therefore 2.8 cm higher and 1.4 cm further out, and the rim/bar top is at z = 0.968 instead of 0.940.
- **Failure 1, the stall (9 of 10 recorded failures).** The descent is carried by the shoulder joint, whose command is saturated at +1 in 95-100% of approach steps, so it runs open-loop in time while the other joints steer horizontally. With the handle 2.8 cm higher, the gripper reaches bar-top height at step ~15 instead of ~25, while it still has more radial distance to cover than in training. The open fingers land on the bar and rim, about 2 cm above and 5 cm inside the handle, and the shoulder keeps pressing (pre-clip ~3.3 for robot0, ~2.4 for robot1).
- **Failure 2, hold height.** The hold height is absolute (handle z ≈ 1.08-1.09 in both environments). The taller pot's bottom therefore ends near 11.5-12 cm instead of 13.9-14.3 cm; seed 11 ended at 9.7 cm.
- **Residual weak case, not fixed.** At yaw ≥ +40° robot1 straddles a side bar with its outer finger hanging beside the 14 cm body (tips at about (23, 116) and (80, 65) mm in the pot frame). On the wider body that finger lands on top of it.

**EVIDENCE**

- **Stall under the original weights.** From recorded stall states the original keeps pressing in 98% (robot0) and 100% (robot1) of cases in the predictor, matching the recordings.
- **Predictor score, original.** The score is the share of "clean" touchdowns: fingertips reach bar-top height with more than 4 mm horizontal clearance. On 600 freshly drawn starts the original scores 0.223 (robot0), 0.477 (robot1) and 0.127 (both) on the target pot, against 0.733, 0.893 and 0.673 on the training pot.
- **How far to trust that score.** On recorded target episodes a predicted-clean touchdown was followed by a grasp within 100 steps in 14 of 17 cases, an unclean one in 7 of 23. It discriminates but is imperfect.
- **Hold.** Robot1 is the height regulator. In recorded target hold states its intended vertical motion crosses zero about 0.3 cm above the recorded height (pot bottom 11.5 cm); in training the pot bottom sits at 13.9 cm.
- **Lift is not a separate fault.** In the first five steps after both grasps form, the intended lift in the target is +27.7 / +12.4 mm per step (training +27.6 / +14.4). The recorded "grasped but not lifting" states come almost entirely from seeds 2 and 21, where robot0 only got a late grasp after landing on the bar.
- **Weak case.** In the two recorded target episodes at yaw ≥ +40°, robot1 grasped only at steps 269 and 151, so this is a slow recovery rather than a hard stall.

**FIX**

Two components; W1 and b1 are untouched.

- **B, input re-reading (W0 columns 2, 9, 12 and b0).** The first layer now reads x' = x + s(x)·S, with s(x) = (mean handle z − pot z − 0.06) / 0.014. That signal is 0 for the training pot and 1 for the target pot, so B is an identity in training and scales with pot size. S lowers the perceived pot z by 1.4 cm, handle and gripper z by 2.8 cm, and shifts the joint angles to match. Implemented as W0' = W0 + (W0·S_n)·aᵀ and b0' = b0 + (W0·S_n)·s0. This makes the policy's own height computation account for the pot; it matches an exact virtual coordinate shift (lone-grasp lift intent +12.3 vs +13.0 mm per step).
- **A, shoulder strength along one hidden direction (W2 rows 1 and 9, b2[1], b2[9]).** shoulder' = shoulder − γ·d·(h1 − m_ref).
  - d is the difference between the mean second-layer activation in early approach (steps 3-12, training and target) and in closing (steps 33-41), orthogonalised against the grasp, lift and hold classes and against hold-height displacement. Its projection is about 1 early and has median 0 in the grasped phases.
  - γ is 3.03 for robot0 and 1.97 for robot1: each robot's median early shoulder drive under B, averaged over training and target.
  - The effect is a delay: the gripper first rises about 3 cm (robot0) or 1.6 cm (robot1), aligns, then descends. Touchdown moves to step 37 / 27.
  - A is not size-gated, so it also acts in training.
- **Why not an override.** Neither component is a hand-built gated controller; I searched for clean gate units or a stall detector in h1 and found none.

Alternatives compared (clean-touchdown share; first four rows on the 100 seed-matched starts, last three on the 600 fresh starts):

| Candidate | Target r0 / r1 / both | Training both | Note |
|---|---|---|---|
| Original | 0.24 / 0.46 / 0.12 | 0.66 | |
| B only | 0.23 / 0.43 / 0.09 | 0.66 | fixes hold height, not the approach |
| A only | 0.64 / 0.66 / 0.46 | 0.65 | |
| B + uniform shoulder ×0.5 / ×0.3 | both 0.15 / 0.19 | 0.70 / 0.67 | cuts lift intent by 25-70% |
| Original (fresh starts) | 0.223 / 0.477 / 0.127 | 0.673 | |
| A+B, robot1 γ = 1.41 | 0.817 / 0.727 / 0.577 | 0.657 | |
| **A+B, γ = 3.03 / 1.97 (submitted)** | 0.830 / 0.772 / 0.620 | 0.682 | |

Also rejected:

- **Exact coordinate shift:** 0.22 / 0.44 on the target, so it does not help the approach.
- **Size-gated horizontal shift of robot1's perceived handle:** the weak yaw bin only moved from 0.06 to 0.12-0.19 and other bins dropped.
- **Idealised drive-matched delay for robot1:** no gain (0.775), and training fell to 0.723.

**EXPECTED**

- **Approach.** Clean touchdowns for both robots on the target pot rise from about 0.13 to about 0.62 in the predictor, with training unchanged (0.67 → 0.68). On the 20 recorded target starts it is 0.10 → 0.45, and 4 of the 10 recorded failures become clean for both robots.
- **Hold.** Robot1's zero crossing in the target moves from +0.3 to +2.2 cm, so the pot should be held near 13.7 cm. Training's crossing is unchanged.
- **Sequence preserved.** Fingers are open at touchdown (median 78 mm) and 98-100% of touchdowns straddle a bar. No grasping robot is ever switched from close to open, and lift intent after both grasps is +21.6 / +13.1 mm per step.
- **Partial retry for robot0.** From recorded stall states it now backs off and re-touches cleanly in 32% of cases (original 2%). Robot1 gains nothing here.
- **Robustness.**
  - Pot growth of 0 / 7 / 14 / 21 mm: both-clean 0.66 / 0.69 / 0.59 / 0.45 (original 0.66 / 0.41 / 0.12 / 0.01).
  - Wider start ranges (pot ±4.5 cm, yaw ±75°, arm noise ×1.5): 0.47 (original 0.13).
  - Strength sensitivity: robot0 is good between about 2.8 and 3.3 (0.80-0.845); at 3.5 it drops to 0.645 because 7.5% of grippers never descend, so over-delay is the dangerous side. Robot1 is flat from 1.4 to 3.0 on the target (0.71-0.79), but training degrades above 2.3.
- **What stays weak.** Robot1 at yaw > +20° is clean in 0.64 of cases at 20-40° and 0.13 above 40°, and robot0 in 0.65-0.75 at yaw 0-40°.
- **My estimate.** Target success of roughly 50-70%, against an estimated 15-30% for the original; the true original rate is unknown because the 20 recorded episodes were selected. Confidence is moderate: the predictor was validated to 1-5 mm only on the original policy's first 25 steps and is extrapolated to the delayed approach. Training should stay near its current level, with touchdown about 10-20 steps later.
- **Remembered values used.** Panda kinematic parameters for forward kinematics (checked to 0.08 mm against recorded gripper positions) and the default home pose (consistent with the recorded means).

**CODE**

- Run 106 rebuilt the submitted weights from their components and saved W0, b0, W2 and b2 to `/work/edited` (copy in `/work/best_3`); run 108 confirmed the saved tensors reproduce the candidate exactly.
- The components come from earlier runs recorded in my notes: the B builder, verified in run 54; the direction, reference point and strengths in runs 56-58; the same weights first saved in run 64.
- Runs 84-110 are the comparisons and checks reported above.