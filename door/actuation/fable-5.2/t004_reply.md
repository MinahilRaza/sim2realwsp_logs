HYPOTHESIS: The target arm responds to joint commands with a delay of about 2 control steps and with a weaker tracking gain (first-step velocity 0.057 vs 0.088 rad/s, consistent with kp near 30 instead of 50), which slows the reach and leaves too little force to finish turning the handle and pull the door.

The early-step data is very clear. In training, a saturated command produces joint velocity 0.088 rad/s after one step, which is exactly what a critically damped kp=50 controller predicts (0.05·kp·dt·exp(-sqrt(kp)·dt) = 0.0877). In target the joints do not move at all for the first two steps, then the velocity rises as 0.057, 0.088, 0.105 and levels off at 0.124 instead of 0.158. A pure action scale would give a constant ratio, but the ratio grows from 0.65 to 0.78, which fits a lower kp of about 30 better. I will now fit a small per-joint dynamics model (kp, kd, action scale, delay) to the free-space steps of both environments to confirm this, using the training data as a validation that the model form is right (it should return kp=50, kd=14.1, delay 0). I will also test whether the lag is an action delay or an observation delay by checking which observation index the recorded rewards agree with.

```python
from scipy.optimize import minimize

def sim_step(q, v, u, kp, kd, scale, nsub=25, h=0.002):
    # joint-space impedance with mass-matrix compensation -> decoupled: qdd = kp*(goal-q) - kd*v, goal fixed over the control step
    goal = q + 0.05 * scale * u
    for _ in range(nsub):
        acc = kp * (goal - q) - kd * v
        v = v + h * acc
        q = q + h * v
    return q, v

def one_step_err(D, n_ep, delay, kp, kd, scale, T0=0, T1=22, joints=range(7)):
    q = D['obs'][:n_ep, :, 14:21]; v = D['obs'][:n_ep, :, 35:42]; a = D['actions'][:n_ep, :, :7]
    errs_q, errs_v = [], []
    for t in range(max(T0, delay), T1):
        u = a[:, t - delay] if t - delay >= 0 else np.zeros_like(a[:, 0])
        qn, vn = sim_step(q[:, t].copy(), v[:, t].copy(), u, kp, kd, scale)
        errs_q.append((qn - q[:, t + 1])[:, list(joints)]); errs_v.append((vn - v[:, t + 1])[:, list(joints)])
    eq = np.concatenate(errs_q); ev = np.concatenate(errs_v)
    return np.sqrt((eq ** 2).mean()), np.sqrt((ev ** 2).mean())

print('TRAIN model check, kp=50 kd=2sqrt(50): rms err (q, v) by delay')
for d in range(4):
    print('  delay', d, one_step_err(tr, 20, d, 50.0, 2 * np.sqrt(50.0), 1.0))
print('TARGET with train parameters by delay')
for d in range(5):
    print('  delay', d, one_step_err(tg, 20, d, 50.0, 2 * np.sqrt(50.0), 1.0))
print('TARGET with kp=30 critically damped by delay')
for d in range(5):
    print('  delay', d, one_step_err(tg, 20, d, 30.0, 2 * np.sqrt(30.0), 1.0))

# fit kp, kd, scale for each delay on target and for train (model of the data, not of the policy)
def fit(D, delay):
    f = lambda p: one_step_err(D, 20, delay, p[0], p[1], p[2])[1]
    best = None
    for p0 in ([50, 14, 1.0], [30, 11, 1.0], [50, 14, 0.7]):
        r = minimize(f, p0, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-7, maxiter=400))
        if best is None or r.fun < best.fun: best = r
    return best.x, best.fun
print('fit train delay 0:', fit(tr, 0))
for d in (1, 2, 3):
    print('fit target delay', d, ':', fit(tg, d))

# action delay or observation delay? compare recorded reward[t] with reward recomputed from obs[t+k]
def rew_from_obs(o):
    d = np.linalg.norm(o[..., 10:13], axis=-1)
    r = 0.25 * (1 - np.tanh(10 * d)) + np.minimum(0.25, 0.25 * np.abs(o[..., 13]) / (np.pi / 2))
    return np.where(o[..., 6] > 0.3, 1.0, r)
for name, D in (('train', tr), ('target', tg)):
    for k in (0, 1, 2, 3, 4):
        r_obs = rew_from_obs(D['obs'][:, k:, :])
        n = 500 - max(k, 1) - 3
        diff = np.abs(D['rewards'][:, :n] - r_obs[:, :n]).mean()
        print(name, 'reward[t] vs reward(obs[t+%d])' % k, 'mean abs diff', round(float(diff), 5))
```