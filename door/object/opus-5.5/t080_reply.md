HYPOTHESIS: The target handle (latch) has a return spring with stiction that the training handle lacks. The lever therefore no longer lodges between the open fingers and props them open, the policy's own gripper loop closes them, and its turning and pulling drives, which depend on seeing wide-open fingers, collapse. The handle springs back and the door is never opened.

The fix does not depend on a few episodes. The only training episodes where gate unit 248 stays off during "turn/pull" are 4 of the 6 training failures (episodes 9, 34, 49, 78). In those the handle was only nudged to 0.05-0.09 rad and was never really engaged, so the edit leaves the original behaviour alone exactly where the policy itself judges the handle not engaged. In all 20 target episodes the gate is on (means 0.65-0.91).

FINAL ANSWER

**DIAGNOSIS.** In the target environment the door handle has a return spring with stiction. Released, it snaps back toward 0; pushed lightly, it does not move at first and then jumps. In training it stays wherever it is left. Everything else matches: arm, gripper, handle and door geometry, latch release angle (0.99 rad), and the hinge, which has no closer.

In training the policy turns and pulls with the lever lodged between its open fingers. The lever props one finger open, so the policy always sees a wide grip of about 0.06 m. The policy has learned to use "fingers wide open" as its cue to push hard.

In the target the spring-loaded lever does not lodge between the fingers. The fingers then drift to the policy's own gripper set point: width about 0.036 m while turning and about 0.004 m while pulling. The turning and pulling actions fade, the gripper slips at about 0.9-1.0 rad, and the handle springs back. When the latch does release, the policy does not keep pulling.

**EVIDENCE.**
- **Success:** 2/20 in the target vs 94/100 in training.
- **Divergence:** matched episodes are identical until first contact with the handle. In the target the handle then reaches only 0.75-1.08 rad, against 1.57 in training.
- **Spring:** the handle angle drops faster than 0.005 rad/step in 0 of 8738 latched training steps, but in 14% of target steps (down to -0.098 rad/step). A released target handle returns to 0.
- **Kinematics:** the handle path as a function of handle angle is identical in both environments.
- **Finger asymmetry:** a finger is deflected by the lever in 98% of training turning steps, and in 0% of target failure steps.
- **Turning drive** (projection of the arm action on the training turning direction): 0.40 in target states vs 1.46 in matched training states.
  - Putting in only the training finger width restores 0.92.
  - Asymmetry alone does nothing (0.36).
  - The eef offset explains the rest (1.13 with both).
- **Gripper loop:** the fingers settle where the gripper command changes sign. That set point is 0.019 m per finger in target turning states (drive 0.29), so an input-side correction would just be undone by the loop.

**FIX.** The edit is in the output pathway, using a phase unit the policy already has. It is not a hand-built controller.
- **What changed:** W2[7, 248] -= 0.6 and b2[7] -= 0.596. The bias term is 0.6 × the unit's mean approach activation (-0.994), so the change is exactly zero at approach-level activation. Nothing else is touched.
- **The unit:** second-layer unit 248 is the policy's own "handle engaged" signal. It is -0.99 during approach and switches on as soon as the handle moves (+0.6 at 0.01 rad), staying on through turning, pulling and holding.
- **Why it works:** the edit makes the policy hold its own fingers open during those phases, replacing what the lever did in training. The arm computation is untouched, so the policy's learned, state-dependent turning and pulling actions come back.
- **Alternatives compared** (closed-loop finger model, target turn / pull drive):

| Candidate | Target turn | Target pull | Problem |
|---|---|---|---|
| A, chosen gate | 0.93 | 1.25 | Changes training actions only in pull/hold (0.16 / 0.15 vs baseline 0.05 / 0.07) |
| B, arm feedforward through the same unit (κ 1.0) | 1.22 | 1.35 | Larger training changes (up to 0.375); pushes blindly when the gripper is off the lever |
| C, global gripper bias (-0.4) | 0.63 | 0.77 | Doubles the approach-phase change |
| Split gate (units 248 + 2) | 0.96 | 1.21 | Flips 6% of approach gripper commands, 20% in the worst episode |

**EXPECTED.**
- **Offline checks:** in every target episode, 95-100% of turning and pulling states now command the fingers open. Per-episode turning drive rises from 0.19-0.38 to 0.78-1.0, which is the level of the target episodes that did turn the handle fully. Actions match training better: cosine similarity 0.18 → 0.60 when turning and 0.23 → 0.57 when pulling. In late stalls (door stuck at 0.16 rad, or pushed back), the pull drive goes from about 0 or negative to 1.0-1.6. Training approach is essentially unchanged: 0.3% of gripper signs flip, at most 3.3% in any episode.
- **Robustness:** the fix does not depend on how stiff the spring is; it only restores the grasp state the policy was trained in.
- **Prediction:** a large improvement in the target, roughly 40-75% success. This is quite uncertain because the closed-loop physics could not be simulated, and the eef offset caused by the spring is only partly corrected. Training success should stay around 90-95%.

**CODE.** Runs 41 and 48 load the data and weights, 63 and 65 define the phase labels, 66 computes the unit activations whose approach mean sets the bias, 67 defines the edit, and 74 computes and saves it. A copy is in /work/best_1.