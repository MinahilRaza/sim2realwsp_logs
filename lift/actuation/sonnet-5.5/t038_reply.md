HYPOTHESIS: The target environment applies every action 2 control steps late and the arm tracks more softly (effective kp about 25 instead of 50), and under that delay the policy's own joint-level feedback loop becomes oscillatory in the wrist and redundant joints, which corrupts the grasp.

FINAL ANSWER

**DIAGNOSIS**
- **Delay:** the target applies all 8 action dimensions 2 control steps late. The arm does not move at t=0 and t=1, and the finger starts moving at t=4 instead of t=2.
- **Softer arm:** the first-step response to an action is about 0.53× the training response. A critically damped plant model fits with delay 2 and kp about 25 (joint-0 one-step rmse 0.38e-4; overall 1.1e-4 against 1.0e-4 in training).
- **Why the policy fails:** its feedback was tuned for an immediate, stiffer plant, with gains of about 11–14 action units per rad plus velocity and acceleration terms. With the delay, the closed loop becomes unstable or marginal in the wrist and redundant joints. The oscillation periods are 13.7 steps (approach, dominated by joints 6, 4, 5) and 7.8–17.6 steps (hold, dominated by joints 2, 0, 5, 6).
- **Consequence:** those joints' velocities and the hand orientation take values the network never saw. It reads them as "grasp in progress" and starts closing about 9 mm too early. The grasp lands higher on the cube, and success requires a cube-to-eef offset above about −2.4 cm. In the worst cases the gripper closes in the air.

**EVIDENCE**
- **Outcomes:** success is 80% in the target against 91% in training (95% on the matched 20 episodes). The first lift comes about 40 steps later.
- **Oscillation spectra:** training hold-phase actions are dominated by a harmless period-2 dither. The target shows slow oscillations at periods 7.5 (joint 2) and 14.3 (joints 0, 4, 5, 6).
- **Oscillation amplitude:** the slow-oscillation index is 0.346 in the target against 0.130 in training, and no training episode reaches the target median.
- **Loop eigenvalues** (linear model: policy Jacobians by finite-difference forward passes, kinematic maps from data, fitted plant):

| Case | Approach | Hold |
|---|---|---|
| Target loop | 1.026 (period 13.7) | 0.986 (period 7.8) |
| Training loop | 0.997 (the slow position-tracking pole, not an oscillation) | 0.937 |
| kp 50 with delay 2 | 1.15 | 1.17 |

- **Premature closing:**
  - The trigger distance is 0.031 m against 0.022 m for matched training episodes.
  - Swapping the joint-velocity group alone to the matched training state lowers a7 by 0.215 on average.
  - Joint 2 accounts for most of it (−0.155).
  - The wrist and redundant joint velocities contribute +0.263 to a7 at the trigger, against +0.125 in training.
  - That contribution correlates about 0.4 with each episode's trigger-distance excess.
- **Failure geometry:** the lift plateau is the same in both environments (eef z about 0.864). Failing episodes have offsets of −3.5 to −5.6 cm or miss the cube entirely.
- **Limits of the model:** the loop model reproduces the oscillation periods and modes but not the recorded velocity-amplitude ratios (predicted wrist ratios 0.6–0.8 against observed 1.7–1.9). I treat it as support for the mechanism, not as a quantitative predictor. The per-episode link between oscillation and failure is weak (n=20).

**FIX**
- **Edit (the only one saved):** rows 0 to 6 of W2 and of b2 are scaled by [0.6, 1, 0.6, 1, 0.6, 0.8, 0.6]. The gripper row and joints 1 and 3 are untouched, so a zero-crossing of any command is preserved.
- **Edit type:** a gain rescale of selected output rows for a physical reason, namely a delayed loop needs lower gain. It is not a gated controller or an override.
- **Why those joints:** joints 1 and 3 carry the saturated descent and lift and barely take part in the unstable modes. Joint 5 takes part less, so it gets a milder cut and keeps its closing-phase role.
- **Loop result with the edited network's own Jacobians** (kp 20 to 40, oscillatory modes only; the table shows kp 25 and kp 35):

| Phase | Original (kp 25 / 35) | Edited (kp 25 / 35) |
|---|---|---|
| Approach | 1.026 / 1.081 | 0.899 / 0.945 |
| Grasp | 0.954 / 0.993 | 0.945 / 0.945 |
| Hold | 0.99 / 1.08 | 0.956 / 0.961 |

- **Where it is weak:** the hold mode reaches 0.993 at kp 40. The training-environment loop stays stable (0.997 approach, 0.947 hold).
- **Alternatives compared** (the same loop metric at kp 25, approach | grasp | hold; none stabilises reliably):

| Alternative | Approach | Grasp | Hold |
|---|---|---|---|
| Acc columns set to zero | 0.984 | 0.942 | 1.02 |
| Acc magnitude restored (×2.4) | 1.107 | 0.985 | 1.001 |
| Velocity columns ×0.5 | 1.042 | 0.983 | 1.015 |
| Anticipation q + τv (τ 0.05 to 0.10) | 1.056 to 1.088 | 0.964 to 0.985 | 1.037 to 1.052 |

- **Offline checks on all 70,000 recorded observations:**
  - Joints 1 and 3 and the gripper are exactly unchanged (max difference 0.0).
  - No sign flips in the edited joints.
  - The correlation with the original actions is 0.98 to 0.999.
  - Mean change is 0.06 to 0.17 per edited joint.

**EXPECTED**
- **Prediction:** I expect the edit to reduce the slow wrist and joint-2 oscillation, bring the closing trigger and grasp height closer to training, and raise target success from about 80% toward the 90% seen in training.
- **Uncertainty:** the effect is not measured, because there is no simulator. The link from oscillation to failure is supported but not proven, and the model's amplitude predictions did not match. I would guess 85–92%. The standard error on 200 episodes is about 2.5 points.
- **Remaining failure sources:**
  - Yaw error at grasp is the main one. It averages 33° in failing training episodes against 19.5° in successes, and this edit does not address it.
  - Grasps that land high are not fixed directly.
  - Missed grasps are not fixed directly.
- **Robustness:** the edit is not tuned to specific episodes. The loop was checked for kp from 20 to 40 and in three phases.
- **Not covered:** a different delay length or a much stiffer arm would change the picture.

**CODE**
- Runs 1–6 and 8–10 measure the delay and fit the plant model. Runs 12–23 are the localisation analyses: group ablation, the joint-acc relation to past actions, and the swap tests. Run 17 failed on a signature slip.
- Runs 24–26 and 28 define the kinematic maps, the policy Jacobians and the loop model, and run the gain, anticipation and per-joint analyses.
- Run 33 is the alternatives comparison. Runs 35–36 cover the trigger-contribution check and the joint-5 choice.
- Run 37 computes and saves the submitted edit (`W2`, `b2` with row gains [0.6, 1, 0.6, 1, 0.6, 0.8, 0.6]). Run 34 saved an earlier version (joint 5 at 0.6), which run 37 overwrites. Copies are in /work/best_1 and /work/best_2, and notes are in /work/notes.md.