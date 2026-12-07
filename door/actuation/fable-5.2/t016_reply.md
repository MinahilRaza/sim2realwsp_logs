HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50, so unsaturated joint commands deliver 60% of their training force and the handle stalls near 1.09 rad for door rotations at one end of the range; the delay additionally turns the policy's well-damped joint-velocity feedback into a lightly damped loop with a period of 7-9 steps, which limits how much output gain can be added safely.

The single-joint loop model behaves as required: with the measured velocity gains the training loop is well damped (dominant root 0.05-0.27) and the target loop is lightly damped with periods of 7.7-9.3 steps (root 0.60-0.87), which matches the roughly 7-step oscillation in the recordings. It also gives three design facts. Raising the output gain by 50/30 pushes the strongest loop (joint 4, K=8.3) to the edge of instability (root 1.01). Extrapolating velocity with the observed acceleration makes things worse (root up to 1.23), because the acceleration only reflects an already old command, so I drop that idea. Reducing how strongly the policy reads joint velocity restores damping (with a factor 0.5 the roots are 0.65-0.82, slightly better than the recorded target). Before fixing the factor I need to check what scaling the velocity inputs means in normalised units (mean and scale of those channels), and to look at the gripper channel, whose relay loop is the other oscillation source and which feeds a4, a5 and a6.

```python
mu = NORM['obs_mean']
print('joint_vel  mean', mu[35:42].round(4), ' sigma', sig[35:42].round(4))
print('joint_acc  mean', mu[42:49].round(3), ' sigma', sig[42:49].round(3))
print('grip_qpos  mean', mu[60:62].round(4), ' sigma', sig[60:62].round(4))
print('grip_qvel  mean', mu[62:64].round(4), ' sigma', sig[62:64].round(4))
print('joint_pos  mean', mu[14:21].round(3), ' sigma', sig[14:21].round(3))
print('h2e        mean', mu[10:13].round(3), ' sigma', sig[10:13].round(3))

# gripper time series in turn phase, train vs target
for name, D, ep, t0 in (('train', tr, 4, 84), ('target', tg, 4, 100)):
    print(name, 'ep', ep, ' t | a7 (pre-clip) | grip qpos0 qpos1 | qvel0 qvel1')
    for t in range(t0, t0 + 16):
        o = D['obs'][ep, t]
        print(f'  {t:3d} | {act(o[None])[0, 7]:6.2f} | {o[60]:.4f} {o[61]:.4f} | {o[62]:7.4f} {o[63]:7.4f}')

# is qvel1 = -qvel0 ? and effective gripper-velocity gains of the policy along the mirrored direction
gv = tg['obs'][:, :, 62:64].reshape(-1, 2)
print('corr(qvel0, qvel1) target:', np.corrcoef(gv[:, 0], gv[:, 1])[0, 1].round(3), ' std', gv.std(0).round(4))
S = sample_states(tg, 20, 0.3, 1.0)
J = jac(S)
print('effective d a / d(finger opening speed) = J[:,62]-J[:,63] (per m/s):', (J[:, 62] - J[:, 63]).round(1))
print('effective d a / d(finger opening)       = J[:,60]-J[:,61] (per m):  ', (J[:, 60] - J[:, 61]).round(0))
# typical size of the gripper-velocity driven action swing in target vs train
for name, D in (('train', tr), ('target', tg)):
    m = turn_mask(D, 20); g = D['obs'][:20][m][:, 62] - D['obs'][:20][m][:, 63]
    print(name, 'std of finger opening speed in turn phase: %.4f m/s -> implied action swing (std)' % g.std(), (np.abs(J[:, 62] - J[:, 63]) * g.std() / 2).round(2))
```