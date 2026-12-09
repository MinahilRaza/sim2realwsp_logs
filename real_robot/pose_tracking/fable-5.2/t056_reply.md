HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback, passed to the arm by the robot's 0.2 s look-ahead and held for five steps at a time, has a loop gain above 1 and produces a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

FINAL ANSWER

The edit is saved in `W0` only. It has not been run on the robot; every number below comes from the recorded data, forward passes, or two closed-loop models I fitted to the logs.

**DIAGNOSIS**

- **What differs on the robot.** The policy runs at 50 Hz, but the arm command is sent only every fifth step (about every 108 ms). Each command is a 0.2 s trajectory aimed at the reference generator's position predicted 0.2 s ahead, assuming the current goal stays fixed. In training the reference generator's 8 rad/s² limit absorbs fast action changes; the look-ahead undoes that smoothing, and the 10 Hz hold catches opposite phases on alternate sends.
- **Why the policy oscillates.** The policy reads joint and tip velocity as differences between its six history frames, with gains several times larger than its response to a steady velocity. On the robot this fast feedback becomes real arm motion, which feeds back and locks into a limit cycle with a period of 10 steps (two send intervals). The arm reaches goals 1-3 and then never holds still.
- **Why it also stops short.** The arm's hold point depends on the gap between the body pitch and roll the policy commands and the pitch and roll it measures. The arm aims where the goal would be once the body finishes moving. With the body frozen, that gap never closes, so the fingertip settles 0.03-0.07 m away. This is present in training too and is why goal 0 fails there.

**EVIDENCE**

Oscillation:
- Target goals 1-3 get within 0.012-0.04 m, then the fingertip moves at 0.2-0.4 m/s on average (peaks 0.3-1.0 m/s) with a period of 0.20-0.24 s. Training ends at 0.03-0.04 m/s.
- In one wrist roll trace the action swings ±0.3 (±0.86 rad of target) while the reference moves only ±0.02 rad, yet the sent command alternates between 2.11 and 2.44 rad.
- Freezing input groups on recorded observations shows velocity inputs carry the action swing (wrist roll std 0.10 of 0.145 with only joint velocity varying); positions, error and goal each leave under 0.006.
- Linearised at hold points, the position loop is a contraction (eigenvalue magnitude at most 0.76). The velocity gain reaches 0.45 rad of wrist roll target per rad/s, and the per-frame gains sum to -0.12 while their absolute values sum to 0.66.
- With the original policy in the robot-side model, removing only the look-ahead drops oscillating rollouts from 93-95 of 100 to 0.

Standing offset:
- A noise-free static fixed-point analysis reproduces the training hold errors (0.073, 0.038, 0.044, 0.048 m for goals 0-3).
- Setting the body pose inputs to the commanded pose cuts these to 0.034, 0.014, 0.013, 0.015 m. The effect is graded and peaks near the full commanded pose; reversing the sign of the routing makes it worse (median 0.064 m).
- On the robot, goal 0 is about 0.987 m from the shoulder and a straight arm reaches about 0.974 m, so that goal was roughly 1.3 cm out of reach.

**FIX**

Both changes are edits to what the first layer reads from its inputs. Neither is a gated controller, and neither repurposes units. Both pathways are spread over the layer (the top 10 units carry only 9-15%), so I edited input columns instead of individual units.

1. **Velocity reading.** For the six arm joint velocities and three tip velocity components, the six history-frame columns of `W0` are each replaced by 0.35 times their mean. This removes the frame-to-frame differencing and keeps a reduced response to steady velocity. The hold point is unchanged because velocities are zero at rest.
2. **Body routing.** The ten action-history columns of the pitch and roll outputs receive 0.8/10 of the body pitch reading (obs 9 + obs 6, times 0.18) and roll reading (obs 10 − obs 7, times 0.20). The arm pathway then treats the body as already where the policy commanded it.

The strengths 0.35 and 0.8 are margin choices, not fitted values. Averaging stays quiet up to about 1.5 times the original strength in the robot-side model. The routing result is flat between 0.65 and 1.0.

Alternatives compared (successes of 100; training-side model, then robot-side model with ideal shoulder / with shoulder play):

| Candidate | Training side | Robot side |
|---|---|---|
| Original | 94 | 5 / 6 |
| Velocity columns ×0.1 | 95 | 96 / 82 |
| Joint velocity only ×0.1 | 95 | 7 / 16 |
| Tip velocity only ×0.1 | 94 | 56 / 53 |
| Frame-average, full strength | 95 | 96 / 86 |
| Body routing alone | 99 | 10 / 13 |
| Submitted (average ×0.35 + routing 0.8) | 99 | 99 / 99 |

Scaling the error input ×3 was rejected on the static analysis: goal 0 stays at 0.051 m and one goal jumps to a hold point 0.9 m away.

**EXPECTED**

- **Oscillation.** I expect it to stop. On the recorded oscillation the edited policy's fast action swing is 5.7-5.9 times smaller on the wrist outputs and 3.4-3.6 times smaller on elbow and forearm. In the robot-side model no rollout oscillates under any of these: doubled dead time, sends every 3 or 8 steps, trajectory 0.1-0.35 s, look-ahead 0-0.35 s, a 30 ms loop, tripled noise, or the hold gate switched off.
- **Hold error.** Predicted from the recorded goal positions: about 0.015 m for goal 1, 0.008 m for goals 2 and 3, and 0.031-0.041 m for goal 0. Goal 0 has the thinnest margin, about 1-2 cm.
- **Breadth.** In the robot-side model the four goals settle as a chain, all 20 recorded initial states settle, shuffled start poses give 99 of 100, and goals shifted by 5 cm give 97.

Caveats:
- The robot-side model oscillates more readily than the real robot (it could not reproduce the quiet arm at goal 0), so its counts are evidence of stability, not a success forecast.
- The training-side model reproduces the recorded 94 of 100.
- Contact is not modelled. The reach stays as far from the body as the original, and the fingertip comes no lower than 0.17 m above the ground.
- An observed open gripper (0.3 rad) breaks both the original and the edited policy; the gripper was closed in all recordings.

**CODE**

- Run 55 computes and saves the submitted `W0`, written out from the original weights; a copy is in `/work/best_2`.
- Run 48 saved an earlier version (velocity strength 0.5, in `/work/best_1`), which run 55 overwrote.
- Runs 15 and 25 crashed (memory, timeout) and produced nothing.