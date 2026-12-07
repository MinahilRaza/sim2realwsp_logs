HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in world x plus 3 mm white noise per axis; the bias enters the first layer through the cube_pos-x and gripper_to_cube-x columns and shifts the grasp about 0.6–0.8 cm off-centre, so a fifth of grasps sit on the edge of the finger pads and slip after lifting.

FINAL ANSWER

I repaired the policy with one edit to `b0` that cancels the sensor bias exactly at the input. I could not run the edited policy, so the outcome is a prediction: about 89% success in the target, up from 16 of 20 in the recorded rollouts.

**DIAGNOSIS**

- **What differs:** the cube position reading is wrong in the target; the arm, gripper and task are unchanged as far as the data can show. The reading carries a constant +10 mm error in world x and white Gaussian noise of 3 mm per axis. `cube_pos` and `gripper_to_cube_pos` carry the same error, because the second is still exactly the first minus `eef_pos`.
- **Why it fails:** the policy servoes on the reading, so its gripper stops too far in +x. It follows cube x with a gain of only about 0.57, so the grasp ends up 0.6–0.8 cm further off-centre than in training. Cubes nearest the robot are already grasped off-centre in training; the extra shift puts them on the edge of the finger pads, where the fingers only pinch an edge (gap about 2 cm instead of 4 cm). The cube is lifted, then slides out.
- **The noise is not the cause:** it produces no mean action shift and does not change the gripper command, and the wobble it adds is sub-millimetre and unrelated to the drops.

**EVIDENCE**

- **Sensor error, measured before contact** (true position known from the matched training episode, 1,273 samples):
  - mean error (+10.0, −0.1, +0.2) mm, standard deviation (3.0, 2.9, 3.0) mm;
  - the x bias is 8.9–10.7 mm in every episode, across cube yaws from 4° to 352°, so it is fixed in the world frame;
  - the noise is uncorrelated in time; `cube_quat` is clean.
- **It is the sensor, not a displaced cube:** the reward uses the true distance. Recovering that distance from the rewards gives a bias of (+9.9, −0.4, −0.4) mm in the target and 0 in training. Late in failed episodes the estimate is still 8–10 mm.
- **No dynamics change detected:**
  - the arm's action gain is 0.087 in both environments for joints 0, 2, 3 and 4 (the gains for joints 1 and 6 differ between environments and are less well determined);
  - the free-finger response is −4.0 vs −4.1 mm per step.
- **Failure mechanism:**

| True x offset of cube from grip point at lift | Training | Target |
|---|---|---|
| Mean | −6.6 mm | −14.5 mm |
| Share beyond −25 mm | 1% (1 of 1 dropped) | 20% (4 of 4 dropped) |
| Failures, offset beyond −15 mm | 5 of 23 | 4 of 9 |
| Failures, offset inside −15 mm | 4 of 77 | 0 of 11 |

- **Causal check in the network:** shifting the x reading from −20 to +20 mm on 5,490 near-cube observations moves the commanded gripper x motion monotonically from +0.1 to +9.9 mm per step. At +10 mm it also slows the descent (3.5 to 2.4 mm per step) and halves the closing command (0.19 to 0.09). About 70% of the effect comes through the `cube_pos` x column and 30% through the `gripper_to_cube_pos` x column.
- **Noise:**
  - mean action shift under 0.003;
  - open commands while lifted are 18.6% clean, 18.5% with 3 mm noise and 18.9% with 6 mm;
  - sideways end-effector wobble is 0.94 mm vs 0.71 mm in training;
  - target episodes with a drop wobble less (0.73 mm) than those without (0.97 mm).

**FIX**

- **The edit:** `b0 ← b0 − 0.010 · (W0[:,0]/σ₀ + W0[:,7]/σ₇)`, where σ is the normalisation standard deviation of each input. Only `b0` changes.
- **Kind of edit:** an input-pathway correction. It moves the first-layer biases along the direction through which the x reading enters, so the network computes on the true cube position. It is not an override and does not rescale anything.
- **Why it is exact:** no normalised input comes near the clip of 10, so the first layer is linear in the reading.
- **Checks passed:**
  - on all 10,000 recorded target observations the edited policy equals the original applied to de-biased observations (max difference 4e-8);
  - on training observations with synthetic bias and noise, the mean action shift falls from 0.05–0.09 to 0.001–0.003 in every phase;
  - at step 0 of the real target episodes, the first-layer gap to the matched training episodes (0.059, along the predicted direction with slope 1.00) falls to 0.0155, against a noise floor of 0.0138.
- **Alternatives compared** (residual against the intended action with bias only; uncorrected 0.059):

| Fix | Residual | Change on clean training observations |
|---|---|---|
| `b0` input-pathway shift (chosen) | 0.000 | 0.059 |
| `b1` linearised shift | 0.011 | 0.058 |
| `b2` constant output shift | 0.034 | 0.042 |
| `b0` shift plus halved cube-reading columns (noise damping) | 0.138 | 0.137 |

- **What I chose not to do:**
  - Over-correcting to centre the grasp would need about 12 mm of extra perceived shift, which moves the perceived cube outside the trained range, and held cubes creep outward on both sides.
  - Damping the noise would distort clean behaviour, cannot be tested in closed loop, and the noise is not causing failures.

**EXPECTED**

- **Target:** about 89% success, roughly 83–93%. With the bias cancelled, the policy should reproduce its training grasp distribution (grasps beyond −25 mm falling from 20% to 1%). The offset model that gives this figure predicts 0.74–0.79 for the recorded target rollouts, against the actual 0.80.
- **Remaining failures:** the trained policy's own weaknesses, which I left alone: off-centre grasps of the nearest cubes and occasional fingertip grasps.
- **Robustness:**
  - the correction does not depend on the state and acts uniformly over all 120 recorded episodes (per-episode action change 0.046–0.067);
  - in the target the corrected cube x (−25 to +30 mm) stays inside the trained range;
  - a 1 mm error in the bias estimate leaves a residual of 0.006, and the estimate is good to about 0.1 mm.
- **Training environment:** the edited policy will perceive the cube 10 mm nearer the robot than it is. I expect about 91%, because grasps should become slightly more centred. This is less certain: perceived x reaches −38 mm against −28 mm in training, and offsets reach +19 mm against +13 mm seen.

**CODE**

Run 9 defines the bias direction and the correction; run 13 saves `b0` to `/work/edited` and copies it to `/work/best_1`; run 17 re-verifies the saved tensor.