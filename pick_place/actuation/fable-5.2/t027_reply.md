HYPOTHESIS: The target environment makes the arm about 0.71x as fast (the joint controller behaves like the training one slowed in time by 0.71) and delays every action by two control steps; the policy's gripper decisions depend on the joint speed it reads, so the slower arm produces premature closing and sustained finger oscillation during the approach, which knocks the carton over or gives a bad grasp in most failed episodes.

The start-of-episode comparison settles the reading question with a clean number: at corresponding slowed-time states with identical finger state, the unchanged network's gripper output in the target is +0.44 higher than in training (toward closing), and reading velocity divided by 0.71 removes this (+0.06), while also bringing the arm outputs closer (0.334 to 0.211); rescaling acceleration in addition gives no further gain (0.218-0.230 for the arm, 0.148-0.151 for the gripper), so the edit stays on the joint-velocity columns only. That handles the slower arm. For the dead time, position-type anticipation was nearly inert, but the fast inputs are what the policy reacts to, so I will test whether any single-observation anticipation of them helps: predicting the joint velocity two steps ahead from velocity plus a multiple of the measured acceleration, shrinking the acceleration and finger-velocity readings (their values two steps later are poorly related to the current ones), and advancing the finger opening by its velocity. The test is the same future-reference check on the target recordings: the output at step t should match what the speed-corrected policy outputs for the true observation at step t+2, and I will fit nothing here, only scan a few physically motivated settings and report the mismatch.

```python
def reader_var(o, c_acc=0.0, beta_acc=1.0, tau_g=0.0, beta_gv=1.0, beta_v=1.0, alpha=0.71):
    o = o.astype(np.float64).copy()
    v = o[..., JV].copy(); a = o[..., JA].copy()
    vhat = beta_v * (v + c_acc * a)
    o[..., JV] = vhat / alpha
    o[..., JA] = beta_acc * a
    gv = o[..., 62:64].copy()
    o[..., 60:62] = o[..., 60:62] + tau_g * gv
    o[..., 62:64] = beta_gv * gv
    return o.astype(np.float32)

def fut_check(obs_all, phases, kw, delay=2, eps=None):
    ts = np.arange(6, 480)
    oa = obs_all if eps is None else obs_all[eps]; ph = phases if eps is None else phases[eps]
    A = oa[:, ts].reshape(-1, 64); B = oa[:, ts + delay].reshape(-1, 64)
    first_g = np.where(ph[:, :, 1].any(1), np.argmax(ph[:, :, 1], 1), 500)
    before = (ts[None, :] < (first_g[:, None] - 2)).reshape(-1)
    hold = ph[:, ts, 1].reshape(-1)
    ref_raw = pol(Xread(B)); ref = np.clip(ref_raw, -1, 1)
    out = pol(reader_var(A, **kw)); c = np.clip(out, -1, 1)
    err = np.abs(c - ref); sg = np.sign(out[:, 7]) == np.sign(ref_raw[:, 7])
    return (err[before][:, :7].mean(), err[before][:, 7].mean(), sg[before].mean(), err[hold][:, :7].mean(), err[hold][:, 7].mean(), sg[hold].mean(), err[:, :7].mean(), err[:, 7].mean(), sg.mean())

print('future-reference check on TARGET recordings. columns: approach arm | approach gripper | approach grip-sign || hold arm | hold gripper | hold sign || all arm | all gripper | all sign')
settings = {
 'velocity reading only (X)': dict(),
 'v + 0.03*acc': dict(c_acc=0.03), 'v + 0.063*acc': dict(c_acc=0.063), 'v + 0.10*acc': dict(c_acc=0.10),
 'acc x0.5': dict(beta_acc=0.5), 'acc x0 (mean)': dict(beta_acc=0.0),
 'finger vel x0.5': dict(beta_gv=0.5), 'finger vel x0': dict(beta_gv=0.0),
 'finger pos + 0.1*fvel': dict(tau_g=0.1), 'finger pos + 0.1*fvel, fvel x0.5': dict(tau_g=0.1, beta_gv=0.5),
 'joint vel x0.8': dict(beta_v=0.8),
 'acc x0, fvel x0.5': dict(beta_acc=0.0, beta_gv=0.5),
 'v+0.063acc, acc x0, fvel x0.5': dict(c_acc=0.063, beta_acc=0.0, beta_gv=0.5),
}
for nm, kw in settings.items():
    r = fut_check(obs_tg, tg['phases'], kw)
    print(f'  {nm:34s} {r[0]:.3f} {r[1]:.3f} {r[2]:.3f} || {r[3]:.3f} {r[4]:.3f} {r[5]:.3f} || {r[6]:.3f} {r[7]:.3f} {r[8]:.3f}')
# how persistent are the fast signals over two steps in the target recordings, and in training (one step, its own latency)
def autoc(obs_all, s, h):
    x = obs_all[:, 6:480, s]; y = obs_all[:, 6 + h:480 + h, s]
    return np.round([np.corrcoef(x[:, :, i].ravel(), y[:, :, i].ravel())[0, 1] for i in range(x.shape[2])], 2)
print('\n2-step autocorrelation in target: joint_vel', autoc(obs_tg, JV, 2), ' joint_acc', autoc(obs_tg, JA, 2), ' finger vel', autoc(obs_tg, slice(62, 64), 2))
print('2-step autocorrelation in training: joint_vel', autoc(obs_tr, JV, 2), ' joint_acc', autoc(obs_tr, JA, 2), ' finger vel', autoc(obs_tr, slice(62, 64), 2))
```