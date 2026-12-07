HYPOTHESIS: In the target environment the arm commands take effect about 2 control steps (100 ms) late and with roughly half the per-step response (the fitted response matches a joint controller with kp near 25 instead of 50), so the policy's closed loop is laggy and it overshoots and oscillates around the cube, grasping late and holding poorly.

The matched episode shows no joint motion at all for the first two steps in the target, and then motion that follows the action issued two steps earlier. The regression confirms it: in training the displacement depends on the current action (0.0025 rad per unit action, velocity coefficient 0.034), in the target it depends only on the action from two steps before (0.0012, velocity coefficient 0.038). Those two target numbers are what I would expect from a critically damped controller with kp 25 (my remembered formula gives 0.0013 and 0.039), but I need to separate three possibilities: an action delay, an observation delay, and a slower controller, alone or combined. I will fit with lags 0 to 6 to see whether the response is a single delayed tap or a smeared filter, check the gripper channel for the same delay, and use the rewards to tell action delay from observation delay, since the reward is computed from the true state. If the reward computed from the observation at step t+1 matches the recorded reward, observations are current and the delay is on the action side.

```python
import numpy as np

def fit_lags(o, a, lags, jcol_obs, acol, vcol=None):
    L = max(lags)
    X, Y = [], []
    for ep in range(o.shape[0]):
        dq = o[ep, 1:, jcol_obs] - o[ep, :-1, jcol_obs]
        cols = [a[ep, L - l: 499 - l, acol] for l in lags]
        if vcol is not None:
            cols.append(o[ep, L:499, vcol])
        cols.append(np.ones(499 - L))
        X.append(np.stack(cols, 1)); Y.append(dq[L:])
    X = np.concatenate(X); Y = np.concatenate(Y)
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r2 = 1 - ((Y - X @ c)**2).sum() / ((Y - Y.mean())**2).sum()
    return np.r_[c, r2]

lags = tuple(range(0, 7))
print('ARM: dq_j ~ a_{t-l} (l=0..6), qd_t, 1, R2')
for nm, o, a in [('train', otr, atr), ('target', otg, atg)]:
    print(nm)
    for j in range(7):
        print('  j%d' % j, fit_lags(o, a, lags, 10 + j, j, 31 + j))

# single-tap fits to pin down gain and velocity coefficient
print('\nsingle tap: train lag0, target lag2  (c_a, c_v, c0, R2)')
for j in range(7):
    print('  j%d train' % j, fit_lags(otr, atr, (0,), 10 + j, j, 31 + j), ' target', fit_lags(otg, atg, (2,), 10 + j, j, 31 + j))

# remembered model: critically damped, qdd = kp*(target-q) - 2*sqrt(kp)*qd, step dt=0.05
def cd_coeffs(kp, dt=0.05):
    w = np.sqrt(kp)
    return 0.05 * (1 - (1 + w * dt) * np.exp(-w * dt)), dt * np.exp(-w * dt)
for kp in [50, 35, 25, 20, 12.5]:
    print('kp %5.1f -> c_a %.5f  c_v %.5f' % ((kp,) + cd_coeffs(kp)))

# GRIPPER: finger motion vs gripper action lags
print('\nGRIPPER: d(finger1 qpos) ~ a7_{t-l} (l=0..6), 1, R2')
for nm, o, a in [('train', otr, atr), ('target', otg, atg)]:
    print(' ', nm, fit_lags(o, a, lags, 56, 7))
# direct look: around first close in episode 0
for nm, o, a in [('train', otr, atr), ('target', otg, atg)]:
    e = 0
    fc = np.where(a[e, :, 7] > 0)[0][0]
    print(nm, 'ep0 first close at', fc)
    for t in range(fc - 2, fc + 8):
        print('   t=%d a7=%+.2f finger=%.5f fvel=%+.4f' % (t, a[e, t, 7], o[e, t, 56], o[e, t, 58]))

# REWARD timing: reward_t should equal f(state after step t). Compare with obs at t+1+k
def rew_from_obs(o):
    d = np.linalg.norm(o[..., 7:10], axis=-1)
    return (1 - np.tanh(10 * d)) / 2.25
print('\nreward timing (only steps where cube not lifted and reward < no-grasp max):')
for nm, d in [('train', tr), ('target', tg)]:
    o, r = d['obs'], d['rewards']
    for k in range(-1, 4):
        T = 60
        pred = rew_from_obs(o[:, 1 + max(k,0) + 0: T + 1 + k if k >= 0 else T + 1 + k])
        lo = 0 if k >= 0 else -k
        pred = rew_from_obs(o[:, lo + 1 + k: T + 1 + k])
        rr = r[:, lo:T]
        print('  %s shift k=%+d  mean abs err %.6f' % (nm, k, np.abs(pred - rr).mean()))
```