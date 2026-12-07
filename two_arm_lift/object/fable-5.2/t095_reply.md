HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

No statistic of the pre-clip drive reproduces 1.4117, but the stored sweep does: `g1s` is the median early robot1 shoulder command at ten strengths, and its zero crossing on a 0-to-2 grid falls at 1.41. So `best_2`'s rule for robot1 is "the strength at which robot1's median early shoulder command on the recorded target states is zero", a level-0 calibration like `best_1`'s but measured on the clipped command in the target. The yaw breakdown also explains why the exact value matters little: robot1's early drive ranges from 1.5 at yaw −60° to 3.1 above +20°, so either gamma only delays robot1 at negative yaw, which is exactly where the original was weak (0.22-0.56 clean) and the edit is strong (0.69-1.00). I keep `best_2`. Next I want to confirm the sequencing after the delayed descent, since the predictor's clean-touchdown score says nothing about when the fingers close. I will rerun `descent_times` without freezing for original and `best_2` in both environments and compare the gripper height at the first close command. If `best_2` in the target closes at about the same height relative to the handle as the original does in training, the timed sequence is preserved; if it closes while still above the bar, the delay has broken the sequence.

```python
import numpy as np
print('reference heights are relative to own handle site (mm): +20 = fingertip at bar top, 0 = grip site level with handle, -8 = below')
DT = {}
for nm_, Wx_, o_i, b_ in [('orig  TRAIN', W_orig, init_R, 0.07), ('best_2 TRAIN', W_final2, init_R, 0.07), ('orig  TARGET', W_orig, init_T, 0.084), ('B only TARGET', W_B, init_T, 0.084), ('best_1 TARGET', W_final1, init_T, 0.084), ('best_2 TARGET', W_final2, init_T, 0.084)]:
    DT[nm_] = descent_times(nm_, Wx_, o_i, b_)
# verify the stated rule for gamma1: median early post-clip r1 shoulder command on recorded target states
for nm_, Wx_ in [('orig', W_orig), ('B', W_B), ('best_1', W_final1), ('best_2', W_final2)]:
    aT = np.clip(pre_sh(Wx_, obs_tgA[:, 3:13]), -1, 1); aR = np.clip(pre_sh(Wx_, obs_trA[:, 3:13]), -1, 1)
    print(f'{nm_:7s} early t3-12 post-clip shoulder median: target r0 {np.median(aT[..., 1]):+.2f} r1 {np.median(aT[..., 9]):+.2f} | train r0 {np.median(aR[..., 1]):+.2f} r1 {np.median(aR[..., 9]):+.2f}')
```