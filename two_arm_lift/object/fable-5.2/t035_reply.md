HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy starts a saturated, feed-forward shoulder descent at step 0 and relies on it taking about 25 steps to reach the handle bars, the time the feedback-steered joints need to align the gripper; in the target the bars are reached after about 12-15 steps with the gripper still about 5 cm inside the handle bar, so the fingers land on the rim or a bar and stay pressed there; and because the lift and hold height is regulated from the robot's own joint angles, the pot ends about 2.8 cm lower relative to the success line.

The hold-height regulation reads proprioception, not the pot: lowering the perceived handle or pot height by 2.8 cm changes the intended vertical command by at most about 1 mm, while lowering the robots' perceived height by 2.8 cm (joint angles alone are enough) adds 14-19 mm of upward command on training hold states. So a bias on the pot inputs cannot raise the lift, and the height correction has to be a re-reading of the joint angles, which I can make proportional to the measured pot-size signal (mean handle height minus pot centre height minus 0.06, which is 0 in training and 0.014 in the target) so that it switches itself off for the training pot. Before building the affine version of that re-reading, I will check with exact virtual observations how it combines with the shoulder delay in the predictor on the 100 target starts (delay alone, delay plus full shift, delay plus vertical-only shift), and what the delay alone does to the approach from training starts with the training pot, since the delay is not size-dependent and must not harm the training behaviour.

```python
def virt_zonly(obs, db=DB):
    """exact vertical-only virtual shift: handles -2db, pot centre -db (upright approx via axis), grippers perceived 2db lower (min-norm IK, orientation kept); g2h unchanged"""
    o = obs.copy(); ez = np.array([0, 0, 1.0])
    h0 = obs[..., F['handle0_xpos']]; h1 = obs[..., F['handle1_xpos']]; c = obs[..., F['pot_pos']]
    axis = ((h0 + h1) / 2 - c); axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    o[..., F['pot_pos']] = c + db * axis - 2 * db * ez
    o[..., F['handle0_xpos']] = h0 - 2 * db * ez; o[..., F['handle1_xpos']] = h1 - 2 * db * ez
    for r in (0, 1):
        q = obs[..., F[f'robot{r}_joint_pos']]; qn = ik_shift(q, r, np.broadcast_to(-2 * db * ez, q.shape[:-1] + (3,)))
        o[..., F[f'robot{r}_joint_pos']] = qn; o[..., F[f'robot{r}_joint_pos_cos']] = np.cos(qn); o[..., F[f'robot{r}_joint_pos_sin']] = np.sin(qn)
        o[..., F[f'robot{r}_eef_pos']] = obs[..., F[f'robot{r}_eef_pos']] - 2 * db * ez
    return o

gam0 = {r: med_early[r] for r in (0, 1)}
W_A = edit_shoulder_dir(W_orig, d_c2, mref_c2, gam0)
print('TARGET starts, b=0.084')
for name, fn in (('A (delay) + exact full shift', lambda o: policy_act(W_A, virt_exact(o))), ('A (delay) + exact vertical-only shift', lambda o: policy_act(W_A, virt_zonly(o)))):
    P_x, A_x = free_rollout(fn, init_T, 90); res = td_summary(name, P_x, 0.084); path_summary('   path', P_x, ts=(0, 5, 10, 15, 20, 25, 30, 40))
    for r in (0, 1): print(f'   r{r}: never down within 90 steps {(res[r]["t"] < 0).mean():.2f}; rise above home mm 50/95 {np.percentile((P_x[:, :, 56 + 50*r].max(1) - P_x[:, 0, 56 + 50*r]) * 1000, [50, 95]).round(1)}')

print('\nTRAIN starts with the training pot, b=0.07')
_ = td_summary('original (pred)', P_tr, 0.07)
P_At, A_At = free_rollout(lambda o: policy_act(W_A, o), obs_tr[:, 0], 90); res_At = td_summary('A (delay) alone', P_At, 0.07); path_summary('   path', P_At, ts=(0, 5, 10, 15, 20, 25, 30, 40, 50))
for r in (0, 1): print(f'   r{r}: never down within 90 steps {(res_At[r]["t"] < 0).mean():.2f}; rise above home mm 50/95 {np.percentile((P_At[:, :, 56 + 50*r].max(1) - P_At[:, 0, 56 + 50*r]) * 1000, [50, 95]).round(1)}')
```