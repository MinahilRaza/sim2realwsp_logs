HYPOTHESIS: robot0's joint damping is halved in the target environment (damping ratio 1 → 0.5), so its commands overshoot and oscillate. The fix that follows from the physics is to have the policy supply the missing damping: robot0's arm command becomes s·a − K·v with s ≈ 0.87 and K ≈ 2.0 per rad/s.

The plant calculation gives one consistent compensation. From theory (kd 14.14 → 7.07), s = 0.862, K = 2.00; the per-joint data fits give s = 0.862–0.873 and K = 1.89–2.15. With it, the one-step mismatch with the training response drops from (0.11, 0.12, 0.31, 0.20) to (0.04, 0.01, 0.02, 0.007). Freezing the 7 + 7 least important units costs a mean action change of about 0.04 (7% of mean |a|), with gripper changes up to 0.24. That is the price of the explicit pathway, so I will check whether any gripper command changes sign. Now I will build candidate A in memory, without saving: it rescales robot0's arm rows by s = 0.87, and turns those 14 units into a near-linear velocity → output damping channel, a = −2.0·v per joint. I will evaluate it with an offline plant-matching check. For every recorded state, compare the one-step joint response that the edited command produces under target dynamics (kd 7.07) with the response the original command would have produced under training dynamics (kd 14.14), i.e. the intended motion. The unedited policy serves as the baseline. A large reduction of the velocity mismatch on target states, and the damping channel reproducing −2·v to within a few %, would confirm the construction works.

```python
sig = np.sqrt(NORM['obs_var'] + NORM['epsilon']); mu = NORM['obs_mean']
def build_A(s=0.87, K=2.0, L0=L0, L1=L1, joints=range(7), g0=0.02, g1=1.0):
    E = {k: W[k].astype(np.float64).copy() for k in W}
    for k, m in zip(L0, L1):
        E['b1'] += E['W1'][:, k] * m0[k]; E['W1'][:, k] = 0.0
    for k, m in zip(L0, L1):
        E['b2'] += E['W2'][:, m] * m1[m]; E['W2'][:, m] = 0.0
    E['W2'][0:7] *= s; E['b2'][0:7] *= s
    for k, m, j in zip(L0, L1, joints):
        E['W0'][k, :] = 0.0; E['W0'][k, 40+j] = g0; E['b0'][k] = 0.0
        E['W1'][m, :] = 0.0; E['W1'][m, k] = g1; E['b1'][m] = 0.0
        E['W2'][j, m] = -K * sig[40+j] / (g0*g1); E['b2'][j] += -K * mu[40+j]
    return {k: E[k].astype(W[k].dtype) for k in E}
def act(Wx, obs): 
    x, p0, h0_, p1, h1_, out = policy_forward(Wx, obs); return np.clip(h1_ @ Wx['W2'].T + Wx['b2'], -1, 1)
TR = coeffs(50, 14.14); TG = coeffs(50, 7.07); T = 0.05
def plant_mismatch(Wx, d):
    o = d['obs'].reshape(-1,119); a_orig = act(W, o)[:, 0:7]; a_new = act(Wx, o)[:, 0:7]; v = o[:, 40:47]
    dq_star = TR[0]*0.05*a_orig + TR[1]*v; v_star = TR[2]*0.05*a_orig + TR[3]*v
    dq_new = TG[0]*0.05*a_new + TG[1]*v; v_new = TG[2]*0.05*a_new + TG[3]*v
    return np.sqrt(((dq_new-dq_star)/T)**2).mean(), np.sqrt(((v_new-v_star)**2).mean())
A = build_A()
# damping channel linearity check: change only robot0 velocity inputs
o = tg['obs'].reshape(-1,119)[::7]; o2 = o.copy(); o2[:, 40:47] += 0.1
x, p0, h0_, p1, h1_, out = policy_forward(A, o); hA = h1_
x, p0, h0b, p1, h1b, out = policy_forward(A, o2)
chan = (h1b[:, L1] - hA[:, L1]) @ np.diag([A['W2'][j, m] for j, m in zip(range(7), L1)])
print('damping channel response to +0.1 rad/s (expect -0.2):', np.round(chan.mean(0),4), ' min/max', np.round(chan.min(),4), np.round(chan.max(),4))
for name, d in [('train', tr), ('target', tg)]:
    print(name, 'plant mismatch (dq/T rms-abs, v rms) original:', np.round(plant_mismatch(W, d),4), ' A:', np.round(plant_mismatch(A, d),4))
    o = d['obs'].reshape(-1,119); a0_ = act(W, o); aA = act(A, o)
    flips0 = (np.sign(a0_[:,7]) != np.sign(aA[:,7])).mean(); flips1 = (np.sign(a0_[:,15]) != np.sign(aA[:,15])).mean()
    print('   mean|dA| robot0 arm %.3f grip0 %.3f robot1 arm %.3f grip1 %.3f | gripper sign flips %.4f %.4f' % (np.abs(aA-a0_)[:,0:7].mean(), np.abs(aA-a0_)[:,7].mean(), np.abs(aA-a0_)[:,8:15].mean(), np.abs(aA-a0_)[:,15].mean(), flips0, flips1))
```