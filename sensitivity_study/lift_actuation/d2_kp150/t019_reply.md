HYPOTHESIS: The target environment delays every action by 2 control steps (0.1 s, arm and gripper) and has a stiffer arm response (about 1.42x on the first step, 1.21x steady). Under that dead time, the policy's high-gain joint-velocity and position feedback becomes a limit cycle of about 7 steps.

FINAL ANSWER

**DIAGNOSIS**
- **Delay:** the target applies each action 2 steps late, on the arm and the gripper. The policy has no memory and reads a state 0.1 s older than the one its action meets.
- **Stiffer arm:** the response is about 1.42x on the first step and 1.21x steady. "kp 1.5x at unchanged damping ratio" fits. Lower action scale plus damping also fits, so I don't claim a unique parameter.
- **Failure mechanism:** the policy damps the arm through high-gain velocity feedback (strongest in joints 2 and 4). It is stable enough in training, but with the delay it oscillates with a period of about 7 steps. At the 11 target drop events the hand moves 4-5 mm/step, against 0.1-2.5 mm/step at training drops. That is a correlation, not a causal test of the drops.
- **Untested or weak:** the cube load looks unchanged (joint-1 lifted bias 0.054 against 0.068 mrad/step). Friction was never tested.

**EVIDENCE**
- **Actions:** recorded actions equal the policy's forward pass to 3e-8, and initial observations are identical in matched episodes.
- **Plant:** FIR fits show no response at lags 0 and 1 for any joint. The finger opening sequence is the training one shifted by 2 steps, to within 0.1 mm.
- **Oscillation:** predicted period 7.1 steps (delay+gain), observed 7.5 in joints 0, 2 and 5 (12 in joints 4 and 6). The linear model puts 74% of reach states above radius 1 even in the healthy training loop, so I use it to compare edits, not as a pass/fail threshold.
- **Original policy, target plant:** on fresh states the median radius is 1.34 in train-recorded holds, with 100% above 1.
- **Final edit, same fresh states:**

| states | reach | grasp | lift | hold |
|---|---|---|---|---|
| train, median radius / fraction above 1 | 0.871 / 0.00 | 0.923 / 0.03 | 0.947 / 0.07 | 0.958 / 0.04 |
| target, median radius / fraction above 1 | 0.877 / 0.00 | 0.935 / 0.01 | 0.938 / 0.05 | 0.937 / 0.04 |

- **Corrections to my earlier statements:**
  - My first radii ignored positive-real modes, and "no state above 1" covered reach states only (t=12-60). The first saved edit had 41% of training hold states above 1 in run 15.
  - Several ratios I quoted in runs 3-5 were wrong. The corrected values are in the notes.
- **Limits of these checks:** "fresh" means new time samples from the same episodes. The late gains also come from train states at t=110-400, which overlap the hold samples. No closed-loop rollout exists. Every check is a forward pass on states the original policy visited, or the linear model.

**FIX**
- **Kind of edit:** the policy's own computation is changed to account for the dead time and stiffer response. It is not a gated controller, and no weight was fitted to data. The constants come from data models of the plant and kinematics (least squares on the recorded trajectories), plus averaged policy gains from finite differences.
- **W0/b0:** velocity inputs are scaled by phi^2 = 0.126 and acceleration inputs are set to 0, both re-centred on zero velocity/acceleration. The configuration inputs get a lead of 0.042 s.
- **W2/b2, rows 0-6:** multiplied by S = rho (I - (1-alpha)Kv G_tr - rho Kq pend)^-1 with late-phase gains, rho = 0.852, pend = 0.0108 rad/unit. Off-diagonal entries of column 1 are set to zero, because joint 1's clipped excess has no physical meaning as a coupling.
- **Unchanged:** W1, b1 and output row 7. The edit has no explicit gripper-delay compensation. Row 7 does see the changed inputs, but its closing onset on training observations is 87.84 steps against 87.94 for the original.
- **Alternatives:** I scored 19 weight sets offline, including the original:
  - velocity scaling without prediction, at several strengths
  - predictor without lead or without the pending-action term
  - diagonal S
  - average-phase S
  - gain-only scaling of rows 0-6
  Gain-only was the fundamentally different fix: unstable at rho, and at 0.25 rho stable but with reach error 0.272. The submitted set was the only one to meet the rule I set before run 17 (joint-3 reach error below 0.23 and hold fraction at or below about 5%). Its form was chosen after seeing scores, so the offline numbers are somewhat optimistic.

**EXPECTED**
- **Target:** I expect higher success, mostly from a calmer hand during the grasp and hold. Forward-pass checks point that way: held-phase step changes were cut substantially and reach t+2 error fell from 0.137 to 0.116. I did not measure success, and the original's target rate is unknown. My unmeasured guess is a clear gain, with moderate confidence, plus or minus 15 points or more. Contact events, friction and the gripper timing are the main risks.
- **Training environment:** predicted stable (the averaged version of this edit had no hold state above 1 with no delay), but I did not run the final edit there. A drop in training success is possible, because the edit assumes a 2-step delay.
- **Robustness:** calm at delay 1-2 and at 0.8x target gain. Not robust to a 3-step delay (58% of hold states above 1) or to 1.2x target gain (37%). The target-observation closing onset is uninformative, because those states came from the shaking policy.

**CODE**
Submitted edit: saved in run 18, from build4(drop1=True), built in run 17. It depends on runs 1, 2 and 3 (data, weights), 6 (std, mean), 7 (phase labels, actions), 8 (plant, kinematic Jacobian, finite-difference gains), 9 (G_tr, rho, sampler, velocity/acceleration slices), 10 (alpha, lead and pending constants), 15 (late kinematic Jacobian) and 16 (late-phase gains, build3). Run 12 saved an earlier version, overwritten in run 18. Copies are in /work/best_1 (old) and /work/best_2 (submitted).