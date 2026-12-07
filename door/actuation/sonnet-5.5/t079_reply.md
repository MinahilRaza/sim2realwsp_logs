HYPOTHESIS: In the target environment the joint actions take effect 2 control steps late and the joint controller is about 0.55× as stiff, so the policy's push torque is roughly halved. Doors that need the most force (low yaw) stall at the latch hump (handle ≈ 1.1 rad), and rescaling the joint-output rows by about 1.75 restores the push.

FINAL ANSWER

**DIAGNOSIS**
- The target differs from training in the arm controller. Joint commands take effect 2 control steps late, and the joint impedance controller is about 0.5–0.6× as stiff (kp about 25–29 instead of 50, still roughly critically damped). Observations are not delayed, and the actions have the same scale.
- Free-space motion is only about 15% slower. Static push torque is about 0.55×.
- Handle turning is force-limited. In the target it runs at 0.5–0.6× the training rate.
- Success depends on door yaw. The difference is whether the arm can push through the latch hump at handle angle h ≈ 1.0–1.15 rad.
  - Low-yaw doors have the smallest force margin and stall there with the hinge at about 0.04.
  - While the handle is slow, the arm's redundant joints creep. The posture then looks like the "pull" phase, and j1's push fades (j1 pre-clip about −10 per rad of q1).
- The policy barely reads the handle angle, hinge, door position or handle-to-eef offsets. Changing them moves its output by under 0.1. It phases its behaviour from arm posture, so the drift is not corrected.
- Five of the six training failures, and target ep 9, are a separate pre-existing mode: the gripper hovers 4 cm from the handle and never engages. The edit does not address them.

**EVIDENCE**
- **Success rates.** Train 94% (100 episodes); target 55% (20 episodes); matched train episodes 0–19: 90%.
- **Delay.** The target arm is exactly still for the first 2 steps. The R² of the joint-velocity fit peaks at delay 2.
- **Controller fits** (free-space steps):

| Quantity | Train | Target |
|---|---|---|
| kp, j0/j1/j4/j5 | 43–46 | 23–29 |
| kd | ≈ critical | 9.4–14 |

  Start-up velocity ratio target/train is 0.89, 0.84, 0.82, 0.76, 0.74 for j0–j4, so the change is uniform across joints.
- **Yaw separates outcomes in the target.** Yaw here is the xy angle of the handle-minus-door vector. All 8 failures that reach the handle have yaw 0.863–0.920, and all 11 successes have yaw ≥ 0.938. In training, turn rate correlates with yaw (r = 0.84).
- **Handle speed in the target.** About 0.0072 rad/step in the failures and 0.0089 in the successes, against 0.0144 in train.
- **Plateau timing.** In the failures the handle decelerates from 0.0056 to about 0 over h = 0.9–1.09 while j1 is still 0.8–1.07. It plateaus at 1.03–1.16 with j1 fading only afterwards. q1 is 0.10–0.20 above training at the same h.
- **Phase cue.** Swapping all posture groups to training-matched values moves the stalled j1 output from −0.22 to +0.99. The handle-angle inputs have almost no effect.
- **Critical frames** (failing episodes, h 0.95–1.15). The original policy saturates j1 in only 29% of frames. The data model of handle speed gives the j1 coefficient as 0.011 in the target and 0.013 in train.

**FIX**
- **Edit.** `W2[0:7,:]` and `b2[0:7]` are multiplied row-wise by [1.75, 1.75, 1.75, 1.75, 1.4, 1.75, 1.5]. The gripper row (row 7) is unchanged.
- **Kind of edit.** A physical-reason rescale of selected output rows ("how strongly it acts"), compensating the controller's stiffness loss. It is not a gated override. The gain is 1/0.55 ≈ 1.75, taken from the controller fits. j4 and j6 are lower because the policy's own velocity feedback is strongest there (K_vel −7.1 and −6.1) and the delayed loop is then marginal (pole 1.038 at 1.75).
- **Sensitivity table** (all joints scaled together, same proportions):

| G | Critical-frame speed (rad/step) | Approach \|Δa\| | j4 pole |
|---|---|---|---|
| 1.5 | 0.0067 | 0.081 | 0.949 |
| 1.75 | 0.0070 | 0.122 | 0.983 |
| 2.0 | 0.0072 | 0.160 | 1.015 |
| 2.5 | 0.0074 | 0.218 | 1.072 |

  The benefit flattens beyond 1.75 because j1 is nearly saturated, so 1.75 is the knee.
- **Alternatives compared.**
  - *Delay anticipation* (q + τ·dq): mean |Δa| 0.014, and j1 in the critical frames goes 0.77 → 0.76. It does not address the force limit, so I did not submit it.
  - *Handle-angle gate on the top-40 phase units* (W0 `handle_qpos` column and b0): j1 at the stall goes −0.22 → +1.0, but approach actions change by 0.28–0.30. This holds on both train and the successful target episodes. A linear layer-0 gate is not one-sided, so I rejected it as both disruptive and a hack on the phase logic.
  - *Scaling the `handle_qpos` column*: the dependence is in the wrong direction (j1 −0.40 → −0.16 as h goes 0 → 1.57), so I rejected it.

**EXPECTED**
- **Critical frames.** In the failing episodes, mean clipped actions go from j0 0.70, j1 0.77, j5 0.59 to 0.99, 0.95, 0.85. Predicted handle speed rises 34–51% in each of the 8 failing episodes, to 0.0067–0.0075 rad/step, matching the successes under the original policy (0.0075).
- **Robustness.** The response ratio (edited policy in the target dynamics against the original in training) rises from 0.61 to 0.68–0.76 in all four phases, and is the same across yaw bins (0.68 / 0.68 / 0.69). Direction fidelity is 0.98, and the gripper output is unchanged. Mean |Δa| is 0.09–0.14, spread across phases.
- **Why not closer to 1.** The policy is almost always saturated in some joint, so the ±1 clip caps what any weight edit can recover.
- **Predicted target success.** My estimate is about 70–90% against 55% now: most of the 8/20 low-yaw failures should convert and the high-yaw successes should hold. This is a prediction, not a measurement.
  - The standard error of a 200-episode success rate is about 3 points.
  - My uncertainty about the physics (the latch hump, the correlational handle-speed model, and the assumption that j2, j3 and j6 share the stiffness change) is larger than that.
  - About 5% of episodes (the hovering mode) will probably still fail.
- **Training environment.** The policy will be over-driven there (about 1.75× torque on unsaturated outputs), so its training success may fall. That is reported, not required.

**CODE**
- Run 56 computed and saved the submitted edit (`W2` and `b2`, with a backup in `/work/best_1`).
- Its parameters come from these runs:
  - Runs 43–44: the controller fits.
  - Run 45: the matched-episode timelines.
  - Run 46: the group-swap causal test.
  - Runs 47–48: the yaw separation.
  - Run 49: the handle-speed data model.
  - Runs 50–52: the unit ablation, plateau time course and h-bin tables.
  - Runs 53–55: the start-up velocity ratios, the delay-anticipation comparison and the loop-stability check.
  - Runs 57–60: the gated alternative, the robustness check, the other failure modes and the sensitivity table.
- Runs 1–40, before the restart, established the 2-step delay.