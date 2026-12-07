HYPOTHESIS: The target environment corrupts the cube position reading with a roughly +1 cm bias along x plus per-step noise of about 3 mm on each axis (carried identically into gripper_to_cube_pos), so the policy aims at a displaced, jittering cube, grasps off-centre and sometimes loses the cube after lifting it.

The cube reading in the target is not static while the cube is at rest: it jitters by about 3 mm per step on all three axes, while the training reading is exactly constant in x and y. On top of that the step-0 difference averages +9.9 mm in x and about zero in y and z, with a spread of about 3 mm that matches the jitter. gripper_to_cube_pos still equals cube_pos − eef_pos exactly, so both fields carry the same corruption. I now want to pin this down properly using the pre-contact window, where the true cube position is known from the matched training episode: the bias per axis, the noise standard deviation, whether the noise is white or correlated in time, and whether the bias depends on cube position. I will also check whether anything else differs, namely cube_quat, and the arm's response to actions (joint displacement per commanded step), to rule out a dynamics change.

```python
ot, og = tr['obs'], tg['obs']
at, ag = tr['actions'], tg['actions']

# ---- A. pre-contact window: true cube xy is constant = train episode xy at step 5 ----
# find first step where the train/target gripper gets close (d < 0.06) to define "pre-contact"
def first_close(o, thr=0.06):
    d = np.linalg.norm(o[:, :, 7:10], axis=2)
    return np.array([np.argmax(dd < thr) if (dd < thr).any() else 500 for dd in d])
fc_t, fc_g = first_close(ot[:20]), first_close(og)
print('first step with |g2c|<6cm: train', fc_t, '\n                         target', fc_g)

true_xy = ot[:20, 5, 0:2]            # cube at rest in training
true_z = ot[:20, 5, 2]
errs = []
for i in range(20):
    n = min(fc_g[i], fc_t[i]) - 2
    e = og[i, 3:n, 0:3] - np.r_[true_xy[i], true_z[i]]
    errs.append(e)
E = np.concatenate(errs)
print('\npre-contact reading error (target reading - true rest position), n=%d samples' % len(E))
print('  mean [m]', E.mean(0), ' std [m]', E.std(0))
print('  per-episode mean x error:', np.array([e[:, 0].mean() for e in errs]))
print('  per-episode mean y error:', np.array([e[:, 1].mean() for e in errs]))
print('  per-episode mean z error:', np.array([e[:, 2].mean() for e in errs]))
print('  per-episode std  x error:', np.array([e[:, 0].std() for e in errs]))

# autocorrelation of the noise at lag 1,2 (white noise -> ~0)
def acorr(e, lag):
    num = den = 0.0
    for x in e:
        x = x - x.mean(0)
        num += (x[lag:] * x[:-lag]).sum(0); den += (x * x).sum(0)
    return num / den
print('  autocorr lag1', acorr(errs, 1), ' lag2', acorr(errs, 2))

# does bias depend on true cube position?
bx = np.array([e[:, 0].mean() for e in errs]); by = np.array([e[:, 1].mean() for e in errs])
print('  corr(bias_x, true_x) %.2f  corr(bias_x, true_y) %.2f  corr(bias_y, true_y) %.2f' % (
    np.corrcoef(bx, true_xy[:, 0])[0, 1], np.corrcoef(bx, true_xy[:, 1])[0, 1], np.corrcoef(by, true_xy[:, 1])[0, 1]))

# distribution shape: kurtosis (gaussian=0, uniform=-1.2)
from scipy.stats import kurtosis
Ec = np.concatenate([e - e.mean(0) for e in errs])
print('  excess kurtosis of noise per axis', kurtosis(Ec, axis=0), ' min/max', Ec.min(0), Ec.max(0))

# ---- B. cube_quat: noisy? ----
print('\ncube_quat step-to-step change, steps 0-19: train', np.abs(np.diff(ot[:20, :20, 3:7], axis=1)).mean(),
      ' target', np.abs(np.diff(og[:, :20, 3:7], axis=1)).mean())

# ---- C. arm response: joint displacement per step vs commanded 0.05*a ----
def gain(o, a):
    dq = o[:, 1:, 10:17] - o[:, :-1, 10:17]
    cmd = 0.05 * a[:, :-1, 0:7]
    return np.array([(dq[..., j] * cmd[..., j]).sum() / (cmd[..., j] ** 2).sum() for j in range(7)])
print('\nregression slope dq/(0.05a) per joint: train[0:20]', gain(ot[:20], at[:20]))
print('                                      target     ', gain(og, ag))

# ---- D. other observation fields: jitter in arm/gripper fields in first 20 steps ----
for name, sl in OBS_FIELDS.items():
    jt = np.abs(np.diff(ot[:20, :, sl], axis=1)).mean(); jg = np.abs(np.diff(og[:, :, sl], axis=1)).mean()
    print('  mean |step change| %-22s train %.5f target %.5f ratio %.2f' % (name, jt, jg, jg / max(jt, 1e-9)))
```