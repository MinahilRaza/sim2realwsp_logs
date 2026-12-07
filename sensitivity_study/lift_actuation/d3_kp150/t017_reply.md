HYPOTHESIS: A constant 3-step (150 ms) action delay is the main cause: it turns the near bang-bang policy's one-step chatter into a 13-18-step limit cycle that shakes the arm and, through the velocity inputs, makes the delayed gripper command open; a stiffer joint controller (kp about 75 instead of 50) is secondary, and a cube friction change is neither shown nor excluded.

FINAL ANSWER

DIAGNOSIS
- **Delay (strong evidence).** In the target, each action acts exactly 3 steps late, on the arm and on the gripper.
- **Stiffness (strong evidence).** The joint controller is stiffer, about kp 75 and critically damped, so one action moves a joint about 1.4 times more in the first step (B = 0.121 against 0.088) and about 1.2 times more at steady state.
- **Why the policy fails.** Its feedback gain in joint space is very high (mean-gain eigenvalues about -5 to -115 per rad). In training the delay is 0 and it lives on a period-2 chatter. In the target, the same gains with a 3-step delay give a limit cycle of several centimetres at the gripper. The arm shakes, and the delayed gripper command opens while the cube is held.
- **What is not established.** The share of failures due to shaking, gripper opening, or something else in the target (for example friction). The held-slip evidence below is ambiguous.

EVIDENCE
- Step-0 observations are identical for the 20 matched seeds (run 1). In the target nothing moves until t = 4, then the motion repeats training's t = 1 response, for arm and fingers (run 2).
- Lag-3 regression fits with R² of 0.98-1.00 and is the best lag in all 20 episodes; A = 0.27-0.36 and B = 0.116-0.122 (run 3). A matches kp 75 on four joints (joints 5 and 7 fit less well, at 0.31 and 0.27), and it rules out a pure action-scale change. The kp value comes from a remembered critically damped model.
- **A prediction of mine failed.** I expected a spectral radius below 1 in training and above 1 in the target. It was 1.44 (training) and 1.27 (target), so the linear radius does not separate the two environments, and the limit-cycle account came afterwards.
- **That account then passed a test I had not fitted to:** relay theory with a 3-step delay predicts a period of 12.9-18.8 steps; the target shows 15.8 in five of seven joints, and training shows 2. Predicted speed amplitude with both changes is 0.22 rad/s; observed 0.11-0.18. Delay alone predicts 0.18-0.19, so this test does not need the stiffness change.
- **Gripper route (observational).** Drops in the target follow opening commands at 0.46 against a base rate of 0.26 (n = 29), and in training they do not (0.09 against 0.19). Zeroing velocity inputs lowers the opening fraction in the target from 0.27 to 0.13; zeroing acceleration does not (0.29). In training it is the reverse, acceleration (0.19 to 0.02).
- Oscillation size does not separate failed from successful target episodes (0.105 against 0.110), so it gives no support for shaking as the cause in an individual episode.
- **Friction unresolved.** With the closed command held throughout, 1 s slip is 0.98 mm in the target against 0.33 mm in training, but from 4 target episodes. Finger closing speed is the same in both.

FIX
- **What changed (edit kind: output gain, per row).** Rows 0-6 of W2 and b2 are multiplied by 0.199, 0.300, 0.113, 0.300, 0.250, 0.300 and 0.164 (joints 1 to 7). The rule is min(0.30, 10 / |K_ii|), where K_ii is the pooled joint-to-own-action gain measured on recorded training states. Row 7 (gripper) and all other tensors are unchanged. This lowers the loop gain that the 3-step delay and the stiffer plant make unstable, in proportion to each joint's gain, and scales pre-clip outputs, so the zero-action equilibria stay put.
- **The cap of 0.30 is a judgement,** made by hand between 0.25 and 0.35. The data did not pick it. The k* = 10 rule was also my choice, after the scalar analysis.
- **Alternatives compared with numbers (target plant: 3-step delay, kp 75):**
  - Input predictor (velocity lead 0.1 and 0.2 s), alone: spectral radius 1.38-1.57, worse.
  - Uniform scaling at 0.15 and 0.25: stable, but time stretch on the recorded path is about 3-5 times (0.15) and 1.9-3 times (0.25).
  - Modal scaling (4 variants): stable only near the edge in lifted states.
  - Row scaling (6 variants): as stable and simpler. Predictor added to low gain (2 variants) gave no benefit.
  - I tried 12 output-gain and 4 predictor variants in total; this is hand selection from tables, with no loop that scores and keeps a best one.
- **No simulator.** All checks are forward passes and eigenvalues of the linearised loop on recorded states.

EXPECTED
- **Offline results for the submitted edit:** worst sampled oscillatory mode 0.98-0.995 (target 'lifted' states, run 16), with slow real modes at about 1.00 in the approach states. At kp 100 the full radius reaches 1.03 in some states, so the margin is not large there. On recorded states arm saturation falls from 7-44% per joint to 0, and the step-to-step action change drops by about 3-5 times (run 13).
- **Success rates are not known.** I cannot measure them. I expect the target success rate to rise above the unedited policy's, with moderate to low confidence: the linear check passes, but slip, grasp offset and the position-dependent opening commands (0-27% of static lifted states still ask to open) could limit it. I expect the training success to fall slightly because motion is slower (speed ratio about 0.45-0.6 from the neighbouring variants; not computed for the exact row gains). Drops that depend on the static gripper output will not be fixed by this edit.
- **Robustness:** the gains are derived from pooled gains over training states (seed-fixed sampling, 3 phases, 80 states each), not from the 20 target episodes; they were checked on the recorded target states afterwards and not tuned to them. Cap 0.30 was never compared against other values in closed loop.

CODE
- Saved by run 13. The gains depend on the pooled Jacobian K: runs 5 (kinematics), 6 (gains, plant and eigenvalue functions), 7 (per-phase K, sampling seed 1), 9 (Kpool) and 10 (Kd = diagonal of Kpool), and run 13 (the row gains and save_edit). Run 16 checks the saved tensors (W2 and b2 changed, row 7 identical). The printed W2 ratio in run 16 shows one weight, not a ratio, so the W2 scaling is verified by run 13's construction and the b2 ratio check only.