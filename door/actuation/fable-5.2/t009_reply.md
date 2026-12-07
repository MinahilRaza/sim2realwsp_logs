HYPOTHESIS: The 2-step action delay and the weaker joint tracking (kp about 30 instead of 50) leave the reach intact but, during handle turning, make the policy's commands jittery and let back-driven joints (especially joint 2) give way, so the posture drifts; for door rotations at one end of the range (handle-door x offset of 0.068 or more) the drift reaches a posture where the push on joints 0 and 1 collapses and the handle stalls near 1.09 rad.

The reach is not the problem: at first approach within 3 cm, the target posture and orientation match training to within about 0.02-0.05 rad in every episode, just 20-40 steps later. The failures line up perfectly with door rotation: all 7 failures have the handle-door x offset at 0.068 or above and all 11 successes at 0.066 or below, so about 40% of the placement range is affected and the fix must hold across rotations. During the turn in training joint 2 is commanded at +0.4 to +0.6 yet moves negative (back-driven by contact), and in target the command on joint 2 flips between -1 and +0.5 and the joint is pushed further negative. I need to separate two effects: is the jitter a delay-induced oscillation, and which inputs drive it? Next I will print step-by-step action sequences in the turn phase for matched episodes, and measure how much of the target action variation comes from the velocity and acceleration inputs by replacing those inputs with smoothed versions in forward passes.

```python
ep = 4
print('target ep', ep, 'turn phase: t | a0 a1 a2 a3 a4 a5 a6 a7 | vel j2 j3 | acc j2 j3 | handle')
for t in range(96, 126):
    o = tg['obs'][ep, t]
    print(f'{t:3d} |', tg['actions'][ep, t].round(2), '|', o[[37, 38]].round(3), '|', o[[44, 45]].round(2), '|', round(float(o[13]), 3))
print('\ntrain ep', ep, 'turn phase (handle 0.3-0.9)')
t0 = int(np.argmax(np.abs(tr['obs'][ep, :, 13]) > 0.3))
for t in range(t0, t0 + 20):
    o = tr['obs'][ep, t]
    print(f'{t:3d} |', tr['actions'][ep, t].round(2), '|', o[[37, 38]].round(3), '|', o[[44, 45]].round(2), '|', round(float(o[13]), 3))

# scale of joint_acc and joint_vel observations by phase, train vs target
def phase_mask(D, n):
    h = np.abs(D['obs'][:n, :, 13]); return (h > 0.3) & (h < 1.0)
for name, D, n in (('train', tr, 20), ('target', tg, 20)):
    m = phase_mask(D, n); o = D['obs'][:n][m]
    print(name, 'turn phase: n steps', m.sum(), '| joint_vel std', o[:, 35:42].std(0).round(3), '| joint_acc std', o[:, 42:49].std(0).round(2))
print('normalisation sigma joint_vel', sig[35:42].round(3), ' joint_acc', sig[42:49].round(2), ' clip_obs', NORM['clip_obs'])

# how much of the action jitter is driven by vel / acc inputs: replace them with a 9-step moving average, recompute actions
def smooth(x, k=9):
    ker = np.ones(k) / k
    return np.apply_along_axis(lambda s: np.convolve(np.pad(s, (k // 2, k // 2), mode='edge'), ker, mode='valid'), 1, x)
for name, D, n in (('train', tr, 20), ('target', tg, 20)):
    O = D['obs'][:n].copy(); m = phase_mask(D, n)
    base = np.clip(act(O.reshape(-1, 64)), -1, 1).reshape(n, 500, 8)
    res = {'recorded': np.abs(np.diff(base, axis=1))[m[:, 1:]].mean(0)}
    for g in ('joint_vel', 'joint_acc', 'gripper_qpos', 'gripper_qvel'):
        O2 = O.copy(); O2[:, :, OBS_FIELDS[g]] = smooth(O[:, :, OBS_FIELDS[g]])
        a2 = np.clip(act(O2.reshape(-1, 64)), -1, 1).reshape(n, 500, 8)
        res['smoothed ' + g] = np.abs(np.diff(a2, axis=1))[m[:, 1:]].mean(0)
    print(name, 'mean |delta a| in turn phase:')
    for k, v in res.items(): print(f'   {k:22s}', v.round(2))
```