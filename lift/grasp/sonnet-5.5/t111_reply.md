HYPOTHESIS: In the target, finger-cube contact is stickier and less forgiving (fingers settle about 1 mm wider and cubes rotate less), which pushes more grasps into a state the policy cannot leave on its own: it keeps commanding "close" while the cube is more than 3 cm below the gripper.

FINAL ANSWER

**DIAGNOSIS**
- Matched target and training episodes are identical until the fingers first touch the cube (about step 80-100). After that, finger velocity and finger position diverge first, then joint_vel and joint_acc, then the actions. The arm dynamics, observations and action mapping are unchanged.
- Clean lifts and holds are practically identical in the two environments. Therefore, the target has no heavier cube and no general loss of friction. The difference shows only in marginal contacts. Finger opening and cube rotation differ, so the contact is stickier and less forgiving of off-centre or tilted grasps.
- The policy then ends in states with no learned exit. The main one is "closed on nothing": the fingers are fully closed, the cube is 3-6 cm below the gripper, the arm is frozen, and a7 stays positive for hundreds of steps. The other is the frozen tilted hold.
- I did not identify a single physical parameter.

**EVIDENCE**
- Success was 91/100 in training (19/20 matched) and 17/20 in the target. Mean return was 395 in training (402 matched) and 356 in the target.
- Contact-onset divergence (runs 83-85): in clean target holds the finger opening at +25 steps is about 1 mm wider (47.6 vs 48.6 mm over 17 episodes) and the cube xy shift is smaller (21.5 vs 20.1 mm).
- Not a heavier cube (run 86): eef rise after lift onset is 2.0 vs 2.2 cm, with the same joint speed.
- Not a gripper-command problem (run 87): the integrated command was at least 0.8 before every drop.
- Absorbing state (runs 94-98):
  - The condition gz < -3 cm with a7 > 0 touches all 9 training failures and target ep 15 (384 steps) and ep 16 (the premature close).
  - It never fires in a clean lift.
  - Threshold sweep (run 107): at -3.0 the gate covers 9/9 training failures; at -3.5, 8/9; at -2.5 it touches more successes (17 vs 9) without covering more failures.
- Re-approach (runs 96 and 108): with fingers read as open, the arm action grows from 0.03 to 0.87 along the approach direction. Nine recorded episodes recovered on their own by this route (median 115 steps from fingers open to the final lift).

**FIX**
- Edit type: a gated override, not a change to what the policy reads. The policy has no learned way out of the absorbing state, and a7 stays at +0.97 there even when the fingers read as open (run 96). So the gate depends on gz only and keeps a7 at -1 until the gripper is within 3 cm of the cube.
- Construction (runs 99-101):
  - L0 unit 44 computes tanh(5·(−gz_cm − 3)).
  - L1 unit 70 is a relay, tanh(3u).
  - W2[7,70] = −4 with b2[7] compensated, so the a7 shift is about −8 for gz < −3.2 cm and 0.00 for gz > −2.7 cm.
  - The two removed units are replaced by their mean activations through b1 and b2. They were the least influential by a first-order path-gain measure.
- Checks on all 60,000 recorded steps (runs 100 and 109): every step with a7 changed by more than 0.5 has gz < −2.9. The largest arm change is 0.077. On clean target lifts the mean |Δarm| is 0.007 and the mean |Δa7| is 0.015.
- Alternatives compared and rejected:
  - Shrinking joint_vel/joint_acc weights (run 91): at ×0.5 for joint_acc it cut the target-vs-train a7 difference from 0.213 to 0.163, while distorting training-state a7 by 0.128.
  - Delaying the close by onset gz (run 92): success is not monotonic in onset height (100% for −2 to −1.5 cm, 81% for −1.5 to −1 cm in training), and the arm keeps descending about 1 cm while closing.
  - Wrist-yaw alignment (run 93): the policy has no such behaviour, and I cannot test a new controller offline.
  - Finger-opening offset (run 103): a 1-5 mm shift changes the lift drive by under 0.03.
  - Release gate for frozen tilted holds (runs 105-106): it would use about five more units for a state seen in only 2 target episodes, and the effect of a release is speculative.

**EXPECTED**
- I cannot run episodes, so these are predictions.
- Training: 91% to about 94-96%.
- Target: 17/20 to about 18/20 (about 90%), with a standard error of about 7 points. I have low-to-moderate confidence. The gain comes mostly from ep 15-type failures. Whether a retry succeeds is inferred only from the self-recoveries in the data.
- Robustness: the gate is state-based and fires in no clean lift in 120 recorded episodes.
- Not covered:
  - Target ep 6: an early high close after a pre-grasp contact kick, then a chattering hold with no lift.
  - Frozen tilted holds, such as ep 16 in the target.
  - Failures that trigger late (training ep 8 and 38), which leave too few steps to retry.

**CODE**
- Runs 99 (unit ranking), 100 (gate construction and tests) and 101 (saving to /work/edited and copying to /work/best_1). Run 109 re-verified the saved weights.