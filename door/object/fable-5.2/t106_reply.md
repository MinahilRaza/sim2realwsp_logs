HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

FINAL ANSWER

The submitted edit is in `/work/edited` (W0 and b0 only). It could not be run in either environment, so every effect below is a prediction from forward passes and kinematics on recorded states, not a measured success rate.

## DIAGNOSIS

The target environment has a shorter handle lever, about 0.105 m instead of 0.15 m. Its tip ends about 20 mm before the handle site (uncertainty -18 to -22 mm), whereas in training it extends 25 mm beyond it. The lever top is probably also a few millimetres lower.

Everything else I could test is unchanged:
- **Arm, controller, sensors:** matched episodes are bit-identical until the first hand-handle contact.
- **Door and handle kinematics:** the handle site is still 0.125 m from the latch axis.
- **Latch:** the door releases at the same handle angle (about 1.13 rad).

The handle_pos observation still reports the site, which in the target lies beyond the end of the lever. The policy's learned manoeuvre is tip-relative: the door-side finger passes around the lever tip, then moves in behind the lever and hooks it while the palm presses the lever down. Aimed at the site, the finger ends up 48-63 mm beyond the short tip, so nothing is hooked. The palm only presses the lever tip, slides off at 0.75-1.08 rad, and the handle springs back before the latch releases.

## EVIDENCE

- **Outcomes:** training 94/100 successes; target 2/20. In target failures the handle peaks at 0.75-1.08 rad and the hinge stays below 0.04 rad.
- **Contact at first touch:** in all 20 matched episodes, training shows a hand-handle contact at the step where the trajectories diverge (t = 17-61). The target shows none at the same pose.
- **Swept volume:** in the target, the hand passes through 100% of the nominal lever cross-section beyond -15 mm from the site, with the transition at -18 to -21 mm. In training the hand sweeps under 15% of it.
- **Hook depth (finger overlap behind the lever):** training successes have a median of 34-36 mm and a minimum of 14 mm. In the target it is negative in all 20 episodes at every handle angle (median -11 to -31 mm).
- **Dose-response in the target:** the maximum handle angle correlates with the hand's along-lever position (r = -0.77). The one episode where the hand happened to sit 22 mm inward with fingers astride (episode 1) succeeds.
- **Force is not the limit:** training turn rate is faster at smaller radius, and joint loads change by at most 0.03 action units when spring torque rises 80%.
- **Training failures:** five of six never turn the handle because the fingertip arrives 17-20 mm below the lever centreline at the crossing (all successes are above -16.4 mm). The sixth has only 1 mm of hook depth and loses the handle at 0.78 rad. So hook depth and arrival height are the critical margins, not clearance around the tip.

## FIX

**Kind of edit:** input-side re-referencing. It is a rank-3 change to W0 plus b0, confined to the eight input columns for door_pos, handle_pos, hinge_qpos and handle_qpos. W1, b1, W2, b2 and every column for joints, velocities and hand pose are untouched. It is not a gated controller or an override: the edited network computes exactly the original policy on a virtual observation (identity checked to 3e-14).

**What it does:** the virtual observation moves the handle site 45 mm toward the latch axis along the lever, so the policy performs its learned tip-relative manoeuvre on the short lever.

- **Shift estimate:** Delta = 0.36 × [(door_pos - handle_pos) + c_est(yaw, hinge, handle angle)]. This is -45 mm along the lever; the vertical part is exact and the horizontal part uses a linearised yaw estimate (along-lever error at most 1.7 mm in approach and turn).
- **Where it is injected:** handle_to_eef and door_to_eef get +Delta and eef_pos gets -Delta. Joint angles get -(A·Delta + g·bump), with cos/sin linearised to match. The joint part is needed because the network uses joint angles as its main position code; relabelling only the handle leaves a 15-20 mm per step command mismatch.
- **A (7×3):** an average of exact orientation-preserving inverse Jacobians over near-handle training configurations.
- **Bump term (the change from my earlier candidate, V4):** bump = sin q + cos q - 1 is affine in Delta, so the rank stays 3. It corrects the constant A for the rotating lever direction during the turn, and is about zero in approach, pull and hold.
- **Stability of the constants:** recomputing A and g from half the episodes changes them by under 1% and the held-out shift by at most 0.14 mm.

**Alternatives compared** at truly displaced states (command mismatch, gripper error, along-lever attractor; turn-phase figures for the two joint-injection variants):

| Fix | Command mismatch (mm/step) | Gripper error | Attractor (mm) |
|---|---|---|---|
| Handle-only relabel (T1) | 15-20 | 0.4-0.8 | -32 to -72 |
| Hidden-layer steering bias (S1) | 10-18 | 0.4-1.4 | -33 to -75 |
| Output bias (B2) | 8-17 | 0.3-1.5 | -24 to -66, or none |
| Joint injection without bump (V4) | 10-11.5 | 0.33-0.51 | -35 to -39 |
| **Submitted (V10)** | 3.8-4.0 | 0.09-0.14 | -36 to -44 |

V4's resting point in the turn is 7-8 mm short of the intended 45 mm; V10's is within about 3.5 mm (-41.7 to -48.3 mm). Phase-reweighted averages for A (V8, V9) gave no improvement. Every one of these fixes moves the hand about 45 mm inward at the crossing, so all share the same training-environment cost described below.

## EXPECTED

- **Target, predicted geometry (training trajectories mapped through the edit, tip at -20 mm):**
  - Crossing clearance around the tip: 1.5 / 2.5 / 7.0 mm (min / 5% / median), against 1.0 / 1.8 / 6.0 in training.
  - Hook depth in the turn: median 30-39 mm, 5th percentile 19-30 mm (training 34-36 and 23-26). It is thinnest at turn onset (q 0.1-0.3: 5th percentile about 5 mm against 7 in training, with an occasional transient near zero) and stays positive in the same pattern for tip positions of -18 and -22 mm.
  - Hook depth in the pull: median 40 mm.
  - Arrival height: 0 of 100 start states fall below the too-low threshold (5 of 100 for the original policy in training).
  - Fingers threading the lever: outer finger keeps at least 10.6 mm.
- **Target, recorded failure states:** the edited policy commands motion toward the latch axis in 97-100% of near-handle states (-21 to -34 mm per step; original -17 to +2).
- **Target success rate:** I expect it to rise from 10% to roughly the training level; my estimate is 70-90%, with real uncertainty because no rollout was possible.
- **Robustness:** the realised shift is -43.9 ± 0.4 mm in approach and -44.0 ± 0.8 mm in the turn across all recorded door placements, with no yaw trend. The fix does depend on the lever being about 45 mm shorter; that length is not observable before contact.
- **Known risks:**
  - In the pull the shift overshoots (-49.7 ± 2.8 mm, up to -55.9 mm at low yaw). With an assumed 25 mm-radius handle base (remembered robosuite geometry, not verified from data), a box model of the palm grazes it by 0-5 mm. I judged this harmless because the base sits on the handle axis, but could not confirm it.
  - The early turn rests about 3 mm short of the intended shift.
- **Training environment:** success should drop strongly. The finger would now land on the long lever (crossing clearance about -38 to -44 mm) instead of passing around its tip. One set of weights cannot serve both lever lengths with this approach.

## CODE

- Runs 41-68: shift estimate (L4, c4), joint matrix A_v4 and injection G_V4; V4 saved in run 68 (kept as fallback in `/work/best_1`).
- Run 88: bump read-out w_b.
- Run 89: bump vector g and its reference configuration.
- Run 91: builder and the V10 weights in memory.
- Run 100: offline check passed and V10 saved to `/work/edited` (copy in `/work/best_2`).
- Runs 102-105: verification only, no further changes.