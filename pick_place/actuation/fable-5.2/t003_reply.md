HYPOTHESIS: The target environment delays the arm's response to actions by about two control steps (the motion that follows an action at lags 0-1 in training appears at lags 2-4 in the target), so the near bang-bang policy acts on stale state, overshoots and oscillates, which slows reaching and breaks the grasp/lift timing.

The initial states and first actions match exactly, so the observations are not offset at the start. The response regression shows a clear difference: in training the joint motion follows the action at lags 0 and 1 (coefficients about 0.05 and 0.055), while in the target the lag-0 and lag-1 coefficients are near zero and the response sits at lags 2-4. The 5-lag window cuts off the target response, so I cannot yet tell a pure delay from a slower (lower-gain or more damped) controller, or whether the total gain changed. I will now fit a longer impulse response (lags 0-12) for both environments, compare their shapes after shifting, and check the gripper channel the same way. If the target response is the training response shifted by a fixed number of steps with the same total, it is a pure action delay; if it is stretched or has a smaller total, the controller gain or damping changed.

```python
def impulse(obs, act, K=13, name=''):
    q = obs[:, :, JP]
    dq = q[:, 1:] - q[:, :-1]
    a = act[:, :-1, :7]
    out = []
    for j in range(7):
        X = []
        for k in range(K):
            ak = np.zeros_like(a[:, :, j])
            ak[:, k:] = a[:, :a.shape[1]-k, j]
            X.append(0.05 * ak[:, K:].ravel())
        X = np.stack(X, 1)
        y = dq[:, K:, j].ravel()
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ c
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out.append((c, r2))
    return out

np.set_printoptions(linewidth=220, suppress=True)
it = impulse(obs_tr, act_tr)
ig = impulse(obs_tg, act_tg)
print('impulse response of dq to 0.05*a, lags 0..12')
for j in range(7):
    print(f'joint {j}')
    print('  train :', np.round(it[j][0], 3), ' sum', round(it[j][0].sum(), 3), ' R2', round(it[j][1], 3))
    print('  target:', np.round(ig[j][0], 3), ' sum', round(ig[j][0].sum(), 3), ' R2', round(ig[j][1], 3))

# centre of mass of the response (mean lag)
print('\nmean lag (centre of mass of positive part):')
for j in range(7):
    ct = np.clip(it[j][0], 0, None); cg = np.clip(ig[j][0], 0, None)
    print(f'  joint {j}: train {(ct*np.arange(13)).sum()/ct.sum():.2f}  target {(cg*np.arange(13)).sum()/cg.sum():.2f}')

# gripper: finger position response to a[7]
G = OBS_FIELDS['gripper_qpos']
def grip_impulse(obs, act, K=10):
    g = obs[:, :, G.start]
    dg = g[:, 1:] - g[:, :-1]
    a = act[:, :-1, 7]
    X = []
    for k in range(K):
        ak = np.zeros_like(a); ak[:, k:] = a[:, :a.shape[1]-k]
        X.append(ak[:, K:].ravel())
    X = np.stack(X, 1); y = dg[:, K:].ravel()
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return c
print('\ngripper finger0 dq response to a[7], lags 0..9 (x1000)')
print('  train :', np.round(grip_impulse(obs_tr, act_tr) * 1000, 3))
print('  target:', np.round(grip_impulse(obs_tg, act_tg) * 1000, 3))

# direct look at the first steps of episode 0: actions identical at step 0; when do joints diverge?
print('\nepisode 0, joint 1: step, a_train, a_target, q_train, q_target')
for t in range(12):
    print(t, round(float(act_tr[0, t, 1]), 3), round(float(act_tg[0, t, 1]), 3),
          round(float(obs_tr[0, t, JP][1]), 4), round(float(obs_tg[0, t, JP][1]), 4))
```