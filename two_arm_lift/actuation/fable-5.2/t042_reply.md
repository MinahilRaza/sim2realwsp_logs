HYPOTHESIS: In the target environment robot0's joint controller has roughly half the damping (kd about 7.7 instead of 14.8, kp unchanged; robot1, grippers and pot unchanged), so the policy's often-saturated commands drive robot0 about 1.8x too fast, it hits and rotates the pot before the grasp, and lifts ahead of robot1 with more tilt and a near-unstable velocity loop.

FINAL ANSWER

I could not run the edited policy in either environment, so the success rate of this fix is a prediction from forward passes on recorded observations, not a measurement.

**DIAGNOSIS**

- **What differs:** robot0's joint impedance controller has about half the damping in the target environment. The stiffness is unchanged, and robot1, the grippers and the pot behave as in training.
- **Why that breaks the policy:** the policy commands robot0 beyond the action clip on 28% of joint-steps, with joint 1 at a raw command of about 3.3 through the reach. In training the controller's damping capped the arm speed, so the policy never had to brake itself. With half the damping the same commands move robot0 about 1.8x faster.
- **Consequences seen in the target rollouts:**
  - Robot0's grip site reaches handle height at about step 18 instead of 28, still moving at 6-11 cm/s. The pot is pushed and rotated by step 20; in training it is untouched until about step 34.
  - Robot0 lifts ahead of robot1, so the pot tilts more.
  - The policy's own velocity feedback combined with the weaker damping is close to unstable, so joint speeds in the hold are doubled.
- **Arm coordination:** robot0's descent command is held back mainly by robot1's state, so the arms are timed on each other. When robot0 runs ahead, that timing is lost.

**EVIDENCE**

| Quantity | Training | Target (unedited) |
|---|---|---|
| Controller fit, robot0 (kp / kd) | 50 / 14.8 | 50.4 / 7.65 |
| Free-motion step response (r² ≥ 0.99, all 7 joints) | v⁺ = 0.440 v + 0.0871 a | v⁺ = 0.636 v + 0.1017 a |
| Steady speed per unit command (rad/s) | 0.155 | 0.279 |
| Coast distance per unit speed (s) | 0.061 | 0.111 |
| Handle0 lead over handle1 in the lift (cm) | 1.1 | 2.0 |
| Pot tilt in the lift (deg) | 6.4 | 14.5 |
| Velocity-loop spectral radius, median / 95th pct | 0.58 / 0.76 | 0.79 / 0.99 |
| Share of states with radius > 1.0 | 0% | 4-5% |

- Swapping robot1's state into robot0's observations shifts robot0's joint-1 command by -1.0 / +1.5. In target states near contact that command is 1.6-1.8, against 1.2-1.4 in training.
- The policy's own velocity sensitivity on robot0 is -3.9, -0.1, -1.6, -4.2, -3.9, -2.2, -1.6 command per rad/s. Joint 1, the descent joint, has almost none.

**FIX**

The edit puts the missing damping back into the policy as its own velocity feedback on robot0. It has three parts:

1. **Velocity feedback (the main part).** Seven low-attribution layer-0 units (7, 124, 171, 88, 20, 41, 13) now each read one robot0 joint velocity. Seven layer-1 units (150, 155, 71, 203, 224, 70, 197) carry it through, and W2 subtracts 2.86 command per rad/s from the matching robot0 joint row. The former mean contribution of the freed units is folded into b1 and b2.
2. **Row rescale.** Rows 0-6 of W2 and b2 are multiplied by 0.856, which is the ratio of training to target command response (0.0871 / 0.1017).
3. **Joint-1 compression.** Two layer-1 units (254, 74) read an analytic linearisation of the joint-1 command and subtract a smooth two-step ramp above 1.15. This is needed because the clip swallows the velocity term when the raw command is around 3.

**Kind of edit.** Part 2 is a physically motivated row rescale. Parts 1 and 3 are hand-built pathways written into repurposed units, which is closer to your fallback category than to re-tuning existing computation. They are a linear damping term and a smooth saturation, not a gated controller, and the constants come from the fitted response, not from individual episodes. I used them because the two native alternatives scored worse.

**Alternatives compared** (one-step mismatch of next joint speed in rad/s on unsaturated steps, train states / target states):

| Candidate | Mismatch | Note |
|---|---|---|
| No edit | 0.0109 / 0.0161 | |
| A: gain 0.556 on robot0 rows | 0.0163 / 0.0193 | worse; halves the static holding force |
| B: velocity input columns × 1.82 | 0.0180 / 0.0246 | worse; changes robot1 commands by 0.2 rms |
| C: damping path, exact constant 1.93 | 0.0001 / 0.0005 (law) | robot0 still 1.23-1.32x too fast, because of saturation |
| C: damping path, constant 2.86 (submitted) | 0.0081 / 0.0103 (actual network) | pace 1.08 / 1.08 / 1.16 / 0.97 |

I also rejected a variant with static gain 1.0 on joints 2 and 3 (0.8% of states had loop radius above 1) and a decoder of velocity from existing units (residual 0.012-0.026 rad/s).

**Audit of the saved files (run 41):**

- The added velocity slope is -2.7 to -3.0 per rad/s on every robot0 joint (design -2.86), the same at perturbations of 0.05, 0.1 and 0.2 rad/s and in both train and target states.
- At zero velocity the static command is 0.77-0.855 × the original; the shortfall from 0.856 is the cost of the freed units.
- Joint-1 commands above 1.5 (original median 2.6-2.8) become a median of 1.0, with a 10-90% range of 0.78-1.30.
- Gripper0 and robot1 actions change by 0.07-0.08 rms executed. Gripper sign differs on 0.5-3.5% of steps, below the natural flip rate, and the first close command moves by a median of 0 steps.

**EXPECTED**

- **Target environment:**
  - Pace: robot0's pace relative to training should drop from 1.79 to about 1.08 / 1.08 / 1.16 / 0.97 (reach / approach / lift / hold).
  - Stability: the velocity loop should be stable, with median radius 0.48-0.49, 95th percentile 0.64-0.67 and no states above 1.0.
  - Saturated overspeed: on target states it falls from +0.0176 to +0.0068 rad/s.
  - Contact: robot0 should therefore arrive at the handle at about the trained time and speed and lift in step with robot1.
  - Success rate: I expect it to move towards the training level, roughly 70-90%, with low confidence.
- **Remaining risks:**
  - The 0.856 gain leaves a 7-9% torque deficit in the hold, about 1 cm at handle0, against a 3.1 cm margin at the 10th percentile of training successes.
  - The freed units cost 0.03-0.09 rms on other actions.
  - Joint-1 compression has about ±25% spread.
- **Robustness:** the fix depends only on robot0's joint velocities and the fitted response constants, not on pot pose, episode timing or thresholds. It was checked on all 100 training and 20 target rollouts in every phase.
- **Training environment:** success there will probably drop. With full damping plus the added term, robot0 would run at roughly 0.6-0.7x its original pace. I did not measure this.

**CODE**

- The joint-1 linearisation comes from runs 22-25, and the phase-balanced choice of freed units from runs 29-33.
- The submitted edit (best_4) was built in run 37 and saved in run 38.
- Runs 39-41 verified it; `/work/edited` is identical to `/work/best_4`.