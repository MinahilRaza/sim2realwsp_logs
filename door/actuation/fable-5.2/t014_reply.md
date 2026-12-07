HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50, so unsaturated joint commands deliver 60% of their training force; in the turn phase the gripper then slides on the handle (handle progress per unit of joint-1 motion falls from about 2.1 to 1.06 and then 0.2 in failures), the posture runs ahead of the handle, the policy's posture schedule backs off, and the handle stalls near 1.09 rad, with a delay-induced oscillation of the rate-feedback loops superimposed.

The kinematic fit is not stable across groups (R² 0.58-0.83, weights change sign), so the handle angle is not a rigid function of the joint angles: the gripper slides on the lever. The useful number is the efficiency: handle progress per unit of joint-1 advance is 2.1-2.9 in training, 1.6-2.3 in target successes, and in failures it decays from 2.06 to 1.45 to 1.06 to 0.21 as the turn proceeds. So weaker delivered force shows up as lost turning efficiency, which supports restoring force on the arm outputs. The risk of raising the output gain is that the 2-step delay has already pushed the rate-feedback loops into oscillation, and more loop gain could make that worse. To judge that I will build a linearised closed-loop model of the free arm (per-joint response constants from the critically damped formulas I validated on joints 0 and 1, end-effector kinematics fitted from data, and the policy's measured Jacobian) and compute its eigenvalues. First check: it must call the training loop stable and the target loop oscillatory with a period near 7 steps; only then will I use it to compare candidate edits.

```python
def plant_consts(kp, T=0.05):
    w = np.sqrt(kp); e = np.exp(-w * T)
    return dict(A=(1 - w * T) * e, B=0.05 * w * w * T * e, C=T * e, E=0.05 * (1 - (1 + w * T) * e), kp=kp, kd=2 * w)
PL_TR, PL_TG = plant_consts(50.0), plant_consts(30.0)
print('train plant', {k: round(v, 4) for k, v in PL_TR.items()}); print('target plant', {k: round(v, 4) for k, v in PL_TG.items()})

# validate the position constants on data (joints 0,1, free space): q[t+1]-q[t] = C v[t] + E u[t-d]
for name, D, d, PL in (('train', tr, 0, PL_TR), ('target', tg, 2, PL_TG)):
    q = D['obs'][:20, :, 14:16]; v = D['obs'][:20, :, 35:37]; a = D['actions'][:20, :, 0:2]
    X = np.stack([v[:, d:25].ravel(), a[:, 0:25 - d].ravel()], 1); Y = (q[:, d + 1:26] - q[:, d:25]).ravel()
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    print(name, 'fitted C, E =', c.round(4), ' theory', round(PL['C'], 4), round(PL['E'], 4))
    # acceleration obs model: acc[t+1] = kp*(0.05 u - (q[t+1]-q[t])) - kd v[t+1]
    acc = D['obs'][:20, :, 42:44]
    pred = PL['kp'] * (0.05 * a[:, 0:25 - d] - (q[:, d + 1:26] - q[:, d:25])) - PL['kd'] * v[:, d + 1:26]
    obsv = acc[:, d + 1:26]
    print('   joint_acc obs vs model: corr %.3f, slope %.3f' % (np.corrcoef(pred.ravel(), obsv.ravel())[0, 1], np.polyfit(pred.ravel(), obsv.ravel(), 1)[0]))

# kinematic Jacobians from data: local linear fits of eef_pos and eef_quat(_site) on joint_pos, around turn-phase / reach-end postures (train data)
Oall = tr['obs'].reshape(-1, 64)
dist = np.linalg.norm(Oall[:, 10:13], axis=1)
near = dist < 0.08
Q = Oall[near, 14:21]; qbar = Q.mean(0)
def fit_lin(Y):
    Xc = np.c_[Q - qbar, np.ones(len(Q))]
    coef, *_ = np.linalg.lstsq(Xc, Y, rcond=None)
    r2 = 1 - ((Xc @ coef - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    return coef[:-1].T, r2
Jp, r2p = fit_lin(Oall[near, 49:52]); Jq, r2q = fit_lin(Oall[near, 52:56]); Jqs, r2qs = fit_lin(Oall[near, 56:60])
print('n near states', near.sum(), ' qbar', qbar.round(2))
print('eef_pos Jacobian (m/rad), R2', r2p.round(3)); print(Jp.round(3))
print('eef_quat Jacobian R2', r2q.round(3), ' eef_quat_site R2', r2qs.round(3))
```