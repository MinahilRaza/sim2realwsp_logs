Anticipation on its own does very little here. The implementable q + τ·dq extrapolation changes actions by only 0.014 on average, against 0.144 for the gain edit. In the critical frames j1 goes 0.77 → 0.76 under extrapolation but 0.77 → 0.95 under gain. The oracle 2-step lookahead changes actions by 0.134, but that comes mostly from velocity, acceleration and quaternion features that a position extrapolation does not touch, and it does not address the force problem. So the gain edit stays the principal candidate.

The remaining risk is a higher loop gain combined with the 2-step delay. The policy reads joint velocity and acceleration, so a gain of 1.75 could make that loop ring. I'll measure the policy's diagonal velocity and acceleration sensitivities (finite differences on forward passes, nothing else). I'll then compute, per joint, the roots of the delayed loop z⁴ − c3′z³ + c4′g[(Kv + Ka/dt)z − Ka/dt] = 0, using the target dynamics, for several g.

```python
# diagonal sensitivities of pre-clip output j to its own joint velocity / acceleration (central differences on forward passes)
Wc = {n: load(n) for n in NAMES}
Osub = tg['obs'][:, 30:400:3].reshape(-1,64)
base_pre = np.asarray(policy_forward(Wc, Osub)[5])
print('obs std for jvel / jacc:', np.round(np.sqrt(NORM['obs_var'][35:42]),2) if isinstance(NORM, dict) and 'obs_var' in NORM else 'n/a')
dv, da = 0.03, 1.0
Kv = np.zeros(7); Ka = np.zeros(7)
for j in range(7):
    for (off, d, store) in [(35, dv, Kv), (42, da, Ka)]:
        Op = Osub.copy(); Om = Osub.copy(); Op[:, off+j] += d; Om[:, off+j] -= d
        pp = np.asarray(policy_forward(Wc, Op)[5])[:, j]; pm = np.asarray(policy_forward(Wc, Om)[5])[:, j]
        store[j] = ((pp-pm)/(2*d)).mean()
print('K_vel (pre-clip per rad/s) :', np.round(Kv,2))
print('K_acc (pre-clip per rad/s^2):', np.round(Ka,3))
# closed-loop poles per joint with target dynamics (c3', c4', delay 2) and gain g
c3t = np.array([0.607,0.604,0.831,0.695,0.511,0.475,0.645]); c4t = np.array([0.049,0.044,0.021,0.027,0.046,0.051,0.030])
dt_ = 0.05
for g in [1.0, 1.4, 1.75, 2.2]:
    mx = []
    for j in range(7):
        k1 = c4t[j]*g*(Kv[j] + Ka[j]/dt_); k0 = -c4t[j]*g*Ka[j]/dt_
        roots = np.roots([1, -c3t[j], 0, k1, k0])
        mx.append(np.abs(roots).max())
    print(f'g={g}: max |pole| per joint', np.round(mx,3))
# same for the training env (no delay, c3=.49,c4=.075): original policy
roots_tr = []
for j in range(7):
    c3, c4 = 0.49, 0.075
    roots_tr.append(np.abs(np.roots([1, -c3, c4*(Kv[j]+Ka[j]/dt_), -c4*Ka[j]/dt_])).max())
print('train env, g=1 (no delay): max |pole|', np.round(roots_tr,3))
```