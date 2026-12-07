HYPOTHESIS: The target environment applies every action (arm and gripper) 2 control steps late and the arm's joint controller is about half as stiff (response matches kp near 25 instead of 50), so each unit of action yields half the joint torque; the policy's feedback is too weak to carry the cube to its usual height and the delay makes its grasp and hold loop oscillate, which produces low, marginal or dropped lifts.

The reward check shows observations are current in both environments (zero error at shift 0), so the lag is on the action side. The lag fit gives a clean single tap at lag 2 in the target for all seven joints, with coefficient 0.0013 and velocity coefficient about 0.038, which is what my remembered critically damped formula predicts for kp 25 (0.00132, 0.0389); training matches kp 50 (0.0025, 0.035). The gripper shows the same 2-step lag in the direct trace: the finger moves one observation after the first positive command in training and three observations after in the target. I now need to connect this to the failures. If the stiffness is halved, the static torque from a held action is halved, so in the hold phase the policy should be emitting about twice the action to support the same cube and should settle lower. I will compare hold-phase action means and oscillation amplitudes in matched episodes, test whether the commanded target is stale as well as delayed, and print the time course of the four failed target episodes to see whether they fail by sagging below 0.84, by oscillating, or by losing the grasp.

```python
import numpy as np

# 1) is the controller goal stale (q_{t-2}+0.05a) or fresh (q_t+0.05a_{t-2})?  add regressor (q_{t-2}-q_t)
def fit_stale(o, a, lag):
    out = []
    for j in range(7):
        X, Y = [], []
        for ep in range(o.shape[0]):
            q = o[ep, :, 10 + j]; v = o[ep, :, 31 + j]
            t = np.arange(max(lag, 2), 499)
            X.append(np.stack([a[ep, t - lag, j], q[t - 2] - q[t], v[t], np.ones(len(t))], 1))
            Y.append(q[t + 1] - q[t])
        X = np.concatenate(X); Y = np.concatenate(Y)
        c, *_ = np.linalg.lstsq(X, Y, rcond=None)
        out.append(np.r_[c, 1 - ((Y - X @ c)**2).sum() / ((Y - Y.mean())**2).sum()])
    return np.array(out)
print('target: dq ~ a_{t-2}, (q_{t-2}-q_t), qd_t, 1, R2')
print(fit_stale(otg, atg, 2))

# 2) hold phase statistics, matched successful episodes
both = [e for e in range(20) if tr['success'][e] and tg['success'][e]]
print('\nmatched episodes successful in both:', both)
def hold_stats(o, a, eps, t0=350):
    am = np.array([a[e, t0:, :].mean(0) for e in eps])
    asd = np.array([a[e, t0:, :].std(0) for e in eps])
    qsd = np.array([o[e, t0:, 10:17].std(0) for e in eps])
    return am, asd, qsd
am_tr, asd_tr, qsd_tr = hold_stats(otr, atr, both)
am_tg, asd_tg, qsd_tg = hold_stats(otg, atg, both)
print('hold-phase mean action, train :', am_tr.mean(0))
print('hold-phase mean action, target:', am_tg.mean(0))
print('ratio of means target/train   :', am_tg.mean(0) / am_tr.mean(0))
print('hold-phase action std, train  :', asd_tr.mean(0))
print('hold-phase action std, target :', asd_tg.mean(0))
print('hold-phase joint pos std train :', qsd_tr.mean(0))
print('hold-phase joint pos std target:', qsd_tg.mean(0))
print('hold-phase cube z   train %.4f  target %.4f' % (np.mean([otr[e, 350:, 2].mean() for e in both]), np.mean([otg[e, 350:, 2].mean() for e in both])))
print('hold-phase eef z    train %.4f  target %.4f' % (np.mean([otr[e, 350:, 47].mean() for e in both]), np.mean([otg[e, 350:, 47].mean() for e in both])))
print('hold-phase finger gap train %.4f target %.4f' % (np.mean([(otr[e, 350:, 56] - otr[e, 350:, 57]).mean() for e in both]), np.mean([(otg[e, 350:, 56] - otg[e, 350:, 57]).mean() for e in both])))

# 3) failed target episodes: time course
def trace(o, a, d, e, ts):
    for t in ts:
        print('   t=%3d cube_z=%.4f eef_z=%.4f dist=%.4f g2c=(%+.3f,%+.3f,%+.3f) gap=%.4f a7=%+.2f |a_arm|=%.2f succ=%d' % (
            t, o[e, t, 2], o[e, t, 47], np.linalg.norm(o[e, t, 7:10]), o[e, t, 7], o[e, t, 8], o[e, t, 9],
            o[e, t, 56] - o[e, t, 57], a[e, t, 7], np.abs(a[e, t, :7]).mean(), d['is_success'][e, t]))
ts = [0, 40, 80, 100, 110, 120, 130, 140, 150, 160, 180, 200, 230, 260, 300, 350, 400, 450, 499]
for e in [4, 2, 15, 1]:
    print('\nTARGET episode', e, 'success', tg['success'][e])
    trace(otg, atg, tg, e, ts)
print('\nTRAIN episode 4 (matched, success)')
trace(otr, atr, tr, 4, ts)
```