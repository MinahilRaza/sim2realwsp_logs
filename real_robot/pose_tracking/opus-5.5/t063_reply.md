HYPOTHESIS: The robot sends arm commands differently from training: a 0.2 s extrapolated reference sent only every ~0.11 s through SDK trajectories, with no acceleration-limited smoothing. The policy's high-gain velocity feedback, including the velocity of the rattling gripper, then turns its near-goal correction into a 4–5 Hz oscillation. A smaller second cause, present in both environments, leaves goals 2–3 marginal: about 20% of the policy's error correction was meant to come from body motion that never happens with the body held fixed.

FINAL ANSWER

I expect the edited policy to stop oscillating at goals 1–3 and to hold them, but this is a prediction from models, not a measurement. Goal 0 will still fail. The edit changes only `W0`: velocity inputs ×0.3, gripper-velocity inputs set to 0, error inputs ×1.35.

**DIAGNOSIS**
- **How commands reach the arm.**
  - In training, the arm target passes a filter, a 0.04 s delay and a reference generator that updates 500 times a second, which a stiff joint controller then follows.
  - On the robot, the control loop sends a command only every 5th step (about every 0.109 s). Each command is an SDK joint trajectory of 0.2 s to `arm_ref_predict(0.2)`, the reference extrapolated 0.2 s toward the current filtered target.
  - That extrapolation passes about 86% of the target straight to the arm. It bypasses the 8 rad/s² acceleration limit that, in training, filtered the policy's own small 5 Hz dither down to about ±0.01 rad.
  - The arm adds 0.04–0.06 s of dead time, and the 9.2 Hz send rate puts its Nyquist frequency right at that dither.
- **What happens near the goal.** The policy's response from arm motion to arm command grows steeply with frequency through its velocity inputs (joint velocities and fingertip velocity). For the wrist roll it is about 13 rad per rad at 5 Hz.
  - With the robot plant this loop is unstable. The loop eigenvalue at phase 0 is 1.13 with a plant fitted to the logs, and 1.62–1.71 with a plant built from the robot code and the step test.
  - In training the same loop is held to a harmless dither by the acceleration limit.
- **The gripper.** The real gripper joint rattles (5–12 mrad jumps, velocity spikes up to ±1 rad/s; training noise is only 0.03 rad/s). The policy reads that velocity strongly into the wrist-roll command (0.24 per rad/s).
- **Hold accuracy.** The policy holds about 3.2 cm from the goal in both environments, which leaves goals 2–3 just inside the 5 cm limit. About 20% of its intended correction was delegated to body commands that are never applied.
- **Goal 0.** It fails identically in training, because the body is fixed. This is not caused by the robot environment.

**EVIDENCE**
- **Failure is in the hold, not the approach.** Goals 1–3 come within 0.05 m on the robot at the same step as in training (steps 37–61).
  - After that, fingertip speed averages 0.21–0.36 m/s on the robot versus 0.04 m/s in training. The position differences confirm the arm really moves (correlation 0.76–0.92 with the measured speed).
  - 65–76% of the action oscillation is in the wrist roll at about 4.9 Hz.
  - The commands actually sent for the wrist roll alternate 2.11 ↔ 2.44 rad, while the reference moves only ±0.02 rad.
- **The oscillation needs the arm in the loop.** With the arm frozen, the action-history feedback alone settles.
- **What drives it.** At robot hold states, joint velocities (0.086), fingertip velocity (0.072) and gripper velocity (0.032) dominate the wrist-roll action fluctuation. Position and error inputs contribute less than 0.012.
- **Plant comparison at 3–5 Hz.** Plant models fitted to the logs give the robot more gain and more lag than training (elbow 0.54 vs 0.21 at 3 Hz).
  - The loop model predicts instability at 4.6–4.9 Hz on the robot, matching the observed frequency, and a stable but lightly damped loop (0.86) in training.
- **Body share and hold point.** For a goal shift, the commanded body change would add 18–23% of the one-step correction.
  - A static-equilibrium model (perfect tracking at rest, solved through the policy and the arm kinematics) predicts the training hold distances well: median 3.24 vs observed 3.32 cm, correlation 0.83.
- **Gripper position.** The robot's gripper-position offset changes arm targets by at most 2.5 mrad, so it was left alone.

**FIX** (edits to what the policy reads from its inputs; no repurposed units)
1. **Velocity inputs ×0.3.** The `W0` columns for the six arm-joint velocities and the fingertip velocity, in all 6 history frames, are scaled by 0.3.
   - I chose 0.3 by a rule fixed beforehand: the smallest change for which both plant models stay below 0.9 in every frequency band, over gain ×0.7–1.4 and up to 2 extra steps of delay. 0.4 reached 1.11 and 0.35 reached 0.99; 0.3 gives 0.86 for the code-based model and 0.64 for the fitted one.
   - Velocities are zero at rest, so the hold point does not move: the time-averaged commanded fingertip shifts by 0.03 cm.
   - The velocity information is spread over about half the first-layer units. Removing it from the top 128 units only lowers the 5 Hz wrist-roll gain from 12.2 to 9.5, so scaling input columns is the right level for the edit.
2. **Gripper-velocity columns set to 0.** The gripper is not controlled; in training its velocity was only noise.
3. **Error (err5) columns ×1.35.** At this factor the arm alone delivers the one-step correction that arm plus body delivered originally (0.78 vs 0.787 cm per cm).
- **Alternatives compared** (loop margin on robot / training):
  - Output low-pass, which would need repurposed units: at β = 0.5 the robot's 2–4 Hz margin worsens to 0.30, and β = 0.7 adds about 0.06 s of lag. Rejected.
  - Velocity scaling 0.5 (edits A and C): stable, but 1.23 under a 1.4× stronger plant in the code-based model.
  - Body-history counterfactual: setting the body entries to the fixed pose made the hold error worse (3.19 → 3.90 cm). Refuted.
  - Unit-level ablation: too diffuse to work (see the 128-unit result above).

**EXPECTED**
- **Stability.** The robot loop becomes stable with margin: 0.52–0.56 nominal, at most 0.86 over the gain/delay range above. The wrist roll's reaction to motion on the recorded robot data falls to 0.29× the original.
- **Hold accuracy.** Predicted hold distances shrink: training median 3.22 → 2.74 cm, p90 4.70 → 3.96, maximum 5.09 → 4.40 cm; robot goals 1/2/3 to 2.6/3.7/4.4 cm.
- **Success.** I expect goals 1–2 to succeed. Goal 3 should succeed but has the least margin. Goal 0 will still fail (about 6.8 cm short).
  - On other goals I expect a success rate near training's 94%, probably somewhat lower on the real robot.
  - Confidence is moderate. All of this rests on linear loop models and forward passes on recorded data. The main residual risks are real-arm effects that are not linear, and the approach being slightly more aggressive (about 1 cm further toward the goal; about 10° change in command direction when far).

**CODE**
- Helper definitions used by the saved edit: run 28 (`W_orig`, velocity and fingertip-velocity columns), run 30 (input groups, including err5 and gripper velocity), run 31 (`make_edit`).
- Run 45 defines the err5 columns, run 59 the `build` function, and run 61 computes `WD = build(0.3)`.
- Run 62 saves the submitted `W0` and verifies the column factors and that all other tensors are unchanged.
- Earlier candidates: A (run 38, in `/work/best_1`) and C (run 52, in `/work/best_2`). The submitted edit D is also copied to `/work/best_3`, and `/work/notes.md` is up to date.