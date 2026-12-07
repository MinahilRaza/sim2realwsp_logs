HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel "keep open while moving" cue and turns its gripper hover loop into a delayed relay oscillation that closes the fingers above the carton. The saved edit (joint_vel ×1.4 + 0.1 s finger-position predictor) compensates without harming the later phases.

The after-release check is mostly clean. The extra close commands occur far from the carton (minimum distances 5.5–25 cm in 10 of 12 target episodes). On train, the number of episodes with a ≥3-step close run within 6 cm is unchanged (4 vs 4). The one exception is target ep 15: three extra close steps, one as close as 1 cm from the carton, forming a 3-step run where the original had none. Ep 15 is an unusual episode (carton toppled, then grasped and placed lying down, released at step 339). I will inspect it step by step to see whether the run comes right after the release, while the hand is still at the carton, or later during back-off. A run in the first few steps after release while the fingers are still around the carton could re-grasp it, which would be a real risk to the success condition. A run during back-off with the fingers already clear is harmless.

```python
e = 15
m = np.where(Lg[e] == 4)[0]
a0 = policy_act(W, obs_tg[e, m])[:, 7]; a1 = policy_act(QP_final, obs_tg[e, m])[:, 7]
d_ = np.linalg.norm(obs_tg[e, m, 49:52] - obs_tg[e, m, 7:10], axis=1) * 100
idx = np.where((d_ < 8))[0]
print('ep15 after-release steps with d<8cm: step, d(cm), opening, a7 orig, a7 edit, grasp flag, milk z')
for i in idx[:40]:
    t = m[i]
    print('%3d %5.1f %5.1f %6.2f %6.2f %d %.3f' % (t, d_[i], opening(obs_tg[e, t]), a0[i], a1[i], ph_tg[e, t, 1], obs_tg[e, t, 9]))
print('segment starts at', m[0], 'ends at', m[-1], '; is_success at end:', tg['is_success'][e, -1])
```