HYPOTHESIS: The cube in the target environment is about 3x heavier. The policy's actions work like joint torques, and the controller's gravity compensation covers only the arm, so the policy must supply the cube's weight itself; it supplies roughly a third of what is now needed. Held cubes therefore sag and slip lower, and weak grasps stall with the cube pressed onto the table. Grasps made across the cube's diagonal also slip out more often, because the fingers already squeeze as hard as they can.

FINAL ANSWER

**DIAGNOSIS.** The target environment differs only in a physical property of the object: the cube is about 2.8x heavier. Joint dynamics, observations and actions are unchanged. Three failure routes follow from that:
- **Sag and slip in the grip.** While holding, the policy controls the gripper's height, not the cube's. It never notices the cube sliding down in the fingers, so held cubes end up lower.
- **Stalls at lift-off.** Some grasps are weak: the cube is tilted, or gripped above its centre. In training the light cube still wiggles upward in those grasps and the lift eventually happens. The heavy cube stays put, and the policy settles into a steady state where it presses the cube down for hundreds of steps. This never happens in training.
- **Slip-outs of diagonal grasps.** When the cube is turned 35-45° relative to the fingers, they pinch its edges. The grip is already at full force, so these grasps drop the heavy cube within 10-50 steps; in training they usually hold.

All three recorded target failures (episodes 6, 15 and 16) never lifted the cube.

**EVIDENCE.**
- **Success.** Target 17/20 against 20/20 for the matched training episodes, which start from the same states.
- **Cube weight.** The extra upward command the policy needs while holding is 0.91 mm/step-equivalent in training and 2.52 in the target, a ratio of 2.8. In 13 of the 14 matched pairs the gap is 1.3-2.05 mm/step, all in the three joints that tilt the arm up and down (joints 1, 3, 5).
- **Stalls.** Gripper closed on the cube with the cube on the table for 40 or more steps happens in 0 of 100 training episodes and in 3 of 20 target episodes (lasting 262-369 steps). In the matched training episodes the same grasps oscillate and the light cube creeps up 6-9 mm. In the target the command settles at a steady -4.5 to -8 mm/step, pressing down.
- **Diagonal grasps.** All target drops happened at 33-44° between cube and fingers, against a median of 14-19° for holds that did not drop. The rate of bad outcomes at 38-46° is 58% in training and 80% in the target. Grip relaxation and arm acceleration before the drops were ruled out as triggers.
- **Sag and slip.** The final cube height is 0.8578 m in the target against 0.8635 m in training. The cube slides down in the grip 3.6 mm per 400 steps against 1.6. Tested on recorded states, the policy pushes back strongly when the whole arm drops (+0.58 mm/step of upward command per mm), but not at all when only the cube slips (≈0).

**FIX.** I added a payload feed-forward: a fixed extra upward command, gated by an existing unit (hidden layer 2, unit 191) that is on whenever the gripper is closed. In weight terms, `W2[:,191] += dff/2` and `b2 += dff/2`, so the extra command equals dff × (h191+1)/2. Here dff = (0, -0.0464, 0, +0.0266, 0, +0.0220, 0, 0) on joints 1, 3 and 5, which is the measured held-command difference between the environments. This is a targeted edit of the output pathway, not a hand-built controller: it adds the weight support the policy did not anticipate, so the forces on the cube match training.

The gate is fully on in held, lift-off and stall states, off during reaching, and the gripper output is unchanged. I compared these alternatives with numbers on both environments' recorded states:

| Candidate | Upward command added (mm/step): lift-off / stall / held | Side effects | Verdict |
|---|---|---|---|
| Fix A (submitted) | +0.96 / +1.61 / +1.65 | Reach unchanged; gripper action unchanged | Chosen |
| Same, gated by the "holding" units | +0.92 / +0.71 / +1.65 | Weak exactly in stalls | Rejected |
| Joint 1/3/5 outputs ×1.5 | +2.41 / -1.11 / +0.06 (train) | Disturbs reach (≈0.015); makes stalls worse | Rejected |
| Fix A ×2 | ≈ double | Overshoots the measured weight | Rejected |
| Rotate wrist to face the cube | — | 10° of wrist rotation saturates that joint and changes other actions by about 0.6 | Too risky without a simulator |
| Open the gripper when closed on nothing | — | Policy keeps closing at any finger width | Would not work |

I did not build a dedicated "hold the cube height" unit: the sensitivity is spread over many units, and after the fix the remaining risk of ending too low is about 0.2%.

**EXPECTED.**
- **Margin.** The held cube should sit about 3 mm higher in both environments (target worst case predicted 0.8431 → 0.8465 m). No grasp-closing window loses upward command.
- **Stalls.** These now get the same force balance as in training, which should rescue some of them, though that cannot be verified without a simulator.
- **Not fixed.** Diagonal-grasp slip-outs are limited by friction and remain.
- **Prediction.** Target success a modest gain over 85% (roughly 85-92%); recorded success has a standard error of about 8 points over 20 episodes, and confidence in the size of the gain is low to moderate. Training success should stay about 91%.
- **Robustness.** The fix is one fixed force, so it does not depend on particular episodes. If the cube mass differs somewhat, the policy's own height control absorbs the remainder.

**CODE.** In the first session I computed dff from matched held-phase pairs, defined `make_fixA`, and checked it offline in run 31. In this session, run 68 confirmed dff is robust, runs 70-72 compared the alternatives and predicted the effects, and run 73 re-saved the submitted edit (identical to the earlier save) and verified it.