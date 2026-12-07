HYPOTHESIS: The arm moves more slowly in the target environment for the same commands (e.g. weaker tracking of the joint targets, a smaller effective action scale, or added delay/friction), so every phase is reached about 1.5-2 times later and the timed sequence falls apart; the exact cause is not yet identified.

The first comparison shows the target rollouts are slower at every phase: grasp is first reached at a median of step 140 instead of 80, and success falls from 86% to 55%, with failures mostly stopping at grasp or lift. That points to a change in how actions turn into motion rather than a change in the task layout. I will now measure the actuation response directly: for each joint, how the joint position change per step relates to the commanded 0.05 * a, in both environments, including lagged responses and the joint velocity achieved. I will also compare the first observation of matched episodes to confirm the initial states are identical and to see if any observation field is offset. A consistently smaller motion per unit of action in the target data would confirm the hypothesis; equal response would refute it and point to the observations or the object instead.

```python
obs_tr, act_tr = tr['obs'], tr['actions']
obs_tg, act_tg = tg['obs'], tg['actions']
JP = OBS_FIELDS['joint_pos']; JV = OBS_FIELDS['joint_vel']

# 1. initial states identical?
d0 = np.abs(obs_tr[:20, 0] - obs_tg[:, 0]).max(axis=0)
print('max |obs diff| at step 0 per field:')
for k, s in OBS_FIELDS.items():
    print(f'  {k:18s} {d0[s].max():.5f}')

# 2. are the first actions identical?
print('max action diff at step 0:', np.abs(act_tr[:20, 0] - act_tg[:, 0]).max())

# 3. response: dq[t] = q[t+1]-q[t] vs a[t], with lags
def response(obs, act, name, T=slice(0, 499)):
    q = obs[:, :, JP]
    dq = q[:, 1:] - q[:, :-1]           # [E,499,7]
    a = act[:, :-1, :7]
    print(f'\n{name}: regression slope dq[t] ~ sum_k c_k * 0.05*a[t-k], k=0..4')
    for j in range(7):
        X = []
        for k in range(5):
            ak = np.zeros_like(a[:, :, j])
            ak[:, k:] = a[:, :a.shape[1]-k, j]
            X.append(0.05 * ak[:, 5:].ravel())
        X = np.stack(X, 1)
        y = dq[:, 5:, j].ravel()
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ c
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f'  joint {j}: c = {np.round(c, 3)}  sum = {c.sum():.3f}  R2 = {r2:.3f}')

response(obs_tr, act_tr, 'TRAIN')
response(obs_tg, act_tg, 'TARGET')

# 4. action magnitudes and joint speeds
print('\nmean |a| per dim, train(first 20) vs target, steps 0-150')
print(' train :', np.round(np.abs(act_tr[:20, :150]).mean((0, 1)), 3))
print(' target:', np.round(np.abs(act_tg[:, :150]).mean((0, 1)), 3))
print('mean |joint_vel| per joint, steps 0-150')
print(' train :', np.round(np.abs(obs_tr[:20, :150, JV]).mean((0, 1)), 3))
print(' target:', np.round(np.abs(obs_tg[:, :150, JV]).mean((0, 1)), 3))
print('fraction of saturated actions (|a|>0.999), steps 0-150')
print(' train :', np.round((np.abs(act_tr[:20, :150]) > 0.999).mean((0, 1)), 3))
print(' target:', np.round((np.abs(act_tg[:, :150]) > 0.999).mean((0, 1)), 3))
```