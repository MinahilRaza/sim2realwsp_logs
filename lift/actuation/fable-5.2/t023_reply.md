HYPOTHESIS: The target environment applies every action 2 control steps late (and has a softer arm controller, about kp 25 instead of 50); the delay destabilises the lateral and yaw feedback loops on joints 0, 2, 4 and 6, and the resulting slow oscillation drives the gripper output to close too high on the cube and to open during the hold.

FINAL ANSWER

**DIAGNOSIS**

The target environment differs from training in two ways, both in the dynamics and not in the observations:

- **Action delay.** Every action, arm and gripper, takes effect 2 control steps (100 ms) late. Observations are current.
- **Softer arm controller.** The joint response matches kp of about 25 instead of 50, so the arm moves at about 71% of the training speed per unit action.

The delay is what breaks the policy. The softer controller on its own is harmless and even calming.

The policy holds the lateral position and yaw of the gripper with high-gain position feedback on the roll and yaw joints 0, 2, 4 and 6. With a 2-step delay those loops go unstable and settle into a slow limit cycle with a period of 8 to 15 steps. In training the same loops only produce a harmless step-to-step chatter.

The gripper output reads joint velocities, so it swings with the oscillation. That causes two failures:

- **Early close during descent.** The gripper command crosses zero on a crest of the oscillation, the fingers close 1 to 2 cm too high, and the cube is pinched near its top. It then slips, or hangs too low to clear 0.84 m.
- **Release during the hold.** The fingers respond only to the sign of the command. The oscillation produces 5 to 8 consecutive slightly negative commands, which open the hand enough to drop the cube.

**EVIDENCE**

*The environment change*
- In matched episodes the joints do not move for the first 2 steps. Joint displacement depends only on the action issued 2 steps earlier (R² above 0.99 on all seven joints).
- Reward recomputed from the next observation matches the recorded reward exactly in both environments, so observations are not delayed.
- The response coefficients match my remembered critically damped formula for kp 25 (training matches kp 50):

| | Training | Target |
|---|---|---|
| Displacement per unit action (rad) | 0.0025 | 0.0013 |
| Velocity gain per unit action | 0.085 | 0.045 |
| Velocity carry-over | 0.42 | 0.57 |
| Steady speed per unit action (rad/s) | 0.147 | 0.104 |

*The behaviour*
- Target success is 16/20 against 91/100 in training, with every phase about 40 steps later.
- Slow-band command amplitude on joints 0, 2, 4, 6 during the final descent is 0.39 to 0.94 in the target against 0.01 to 0.03 in training. In the hold it is 1.9 to 3.4 against 0.2 to 0.5.
- The fingers stop on the cube with the grip site 1.3 cm above the cube centre in the target, against 0.2 cm in training.
- The longest run of open commands while holding averages 8.6 steps in the target (up to 32) against 1.6 in training. The drops in episodes 1 and 13 follow six and eight consecutive negative commands.
- Episode 15 is a different failure: a poor initial grasp that slides out with the gripper command positive throughout.

*Causal checks by forward passes*
- At the early-trigger states the gripper command averages +0.118. The training state at the same height gives -0.106. Swapping in only the training joint velocities moves the target value to -0.017; swapping any other input group changes almost nothing.
- In the hold, freezing joint velocity cuts the open fraction from 0.24 to 0.04. Freezing the gripper's own inputs changes nothing, so the gripper loop is not the cause.

*Loop model*

I built a linearised closed-loop model from the fitted joint response, a kinematic fit, and finite-difference policy gains. It reproduces the recordings:

| Joint response | States with a growing oscillatory mode | Period |
|---|---|---|
| Training (kp 50, no delay) | chatter | 2 steps |
| Target (kp 25, delay 2) | 41% to 91% | about 11 steps |
| kp 25, no delay | essentially none | – |
| kp 50, delay 2 | 99% to 100% | about 8 steps |

- The measured oscillation in the target has a period of 9.6 steps and grows by 1.016 per step, against a model radius of 1.00 in the reach and 1.05 in the descent.
- Scaling the position pathway by 0.5 in the model drops the unstable fraction from 0.91 to 0.37; doubling position or velocity gain makes every state unstable.
- Per-joint margins shrink under the delay for joints 0, 2, 4 and 6 (joint 2 is at about 1.0, i.e. marginal). Joints 1, 3 and 5 keep margins of 2.6 or more.

**FIX**

I multiplied rows 0, 2, 4, 6 of W2 and entries 0, 2, 4, 6 of b2 by 0.5. Nothing else changed. This is a rescaling of selected output rows for a physical reason: it lowers how strongly the policy acts on exactly the loops that the delay destabilises. It is not an override controller; the learned computation is intact.

The factor comes from two independent arguments:
- Preserving loop gain times dead time (dead time rises from 0.083 s to 0.213 s, speed per unit action falls to 0.71) gives 0.55.
- In the loop model the largest stable factor has a median of 0.80 to 0.85 and a 5th percentile of 0.55 to 0.70. I chose 0.5 for margin.

Alternatives I compared and rejected:

| Alternative | Result | Verdict |
|---|---|---|
| Velocity lead in W0 (read positions extrapolated by the delay) | Model radius rises from 1.05 to 1.19, all states unstable; under the training response 1.02 to 1.76 | Worse |
| Scaling all joint velocity inputs up | Trigger moves earlier (offset -0.021 to -0.027 m at 1.4×) | Worse |
| Scaling arm outputs up for the softer controller | Equivalent to kp 50 with delay 2: 99% to 100% unstable | Worse |
| Joint 2 alone, any factor | 41% to 84% still unstable | Insufficient |
| Joints 2, 4, 6 at 0.55 | 3% to 14% unstable | Insufficient |
| Factor 0.7 on joints 0, 2, 4, 6 | 7% unstable | Insufficient |
| All seven arm joints at 0.55 | 0% unstable | Works in the model, but also changes the saturated descent and the lift on joints 1 and 3, which I cannot check offline |

**EXPECTED**

I could not run the edited policy, so everything here is a prediction from forward passes and the loop model, not a measurement.

- **Stability at the actual delay.** With the saved weights, a growing oscillatory mode remains in 0% to 1% of states across reach, descent, lift and hold, against 41% to 91% before. The result is unchanged across finite-difference steps from 0.005 to 0.2 input standard deviations.
- **Recorded oscillations.** On the recorded target limit cycles the slow component of the edited commands is 0.5 to 0.63 of the original (worst case 0.8), so the recorded oscillation cannot sustain itself.
- **What stays the same.** The gripper and joints 1, 3, 5 outputs are bit-identical on all recorded observations.
- **Trigger timing.** The slower descent alone moves the trigger about 3 mm higher, roughly what the arm travels during the gripper's own 2-step delay.
- **Target success.** Three of the four recorded failures (episodes 1, 2, 4) and four near-failures (11, 13, 17, 18) come from the oscillation. I expect success to move from 80% towards the training level, roughly 85% to 90%, with moderate confidence. Poor initial grasps like episode 15 are not addressed.
- **Training environment.** The model predicts calmer chatter, so I expect about the same success as before (around 90%).
- **Robustness.** The fix holds at a 1-step delay (0% unstable) and mostly at 3 steps (3.6% pooled, 13% in the worst state set). It would not be enough at 4 steps (about 30%). Lateral loop time constants become 4 to 8.5 steps, against the 6 steps the fingers take to close, which is why I did not go lower than 0.5.

**CODE**

Run 20 computed and saved the submitted edit (W2 and b2, built from `load_original` with factor 0.5 on joints 0, 2, 4, 6), verified it from the saved files, and copied it to `/work/best_1`. Runs 21 and 22 only re-checked it. The analysis behind the choice is in runs 2 to 19.