HYPOTHESIS: The target environment adds a dead time of about two control steps between an action and the arm's response, and possibly also a lower steady-state speed (about 0.7x); the saturated, timed policy therefore acts on stale state, overshoots or hunts around the carton, and reaches each phase much later or not at all.

The longer impulse response confirms the dead time: in the target, lags 0 and 1 are essentially zero for all seven joints and the response then follows the training shape from lag 2 on. The total also looks smaller (about 0.10 versus 0.13), and in episode 0 a constant action of 1 gives about 0.0055 rad per step in the target against 0.0080 in training, so there may be a gain or damping change as well, although closed-loop regression can be biased. I will now separate these effects: measure steady-state joint speed during long saturated runs in both environments, check whether the delay is in the action path or in the observations (joint_vel against finite differences of joint_pos, and end-effector position against a kinematic fit learned on training data, at several lags), and check the gripper channel. If observations are mutually consistent at lag 0 and the saturated speed is lower, the change is in actuation (delay plus slower response); if some observation fields lag others, it is a sensor delay.

```python
dt = 0.05
# 1. steady-state speed in long saturated runs: action sign constant and |a|>0.999 for the last L steps
def sat_speed(obs, act, L=8):
    q = obs[:, :, JP]; dq = q[:, 1:] - q[:, :-1]
    res = []
    for j in range(7):
        a = act[:, :, j]
        vals = []
        for e in range(a.shape[0]):
            run = 0; sgn = 0
            for t in range(498):
                s = np.sign(a[e, t]) if abs(a[e, t]) > 0.999 else 0
                if s != 0 and s == sgn: run += 1
                else: run = 1 if s != 0 else 0; sgn = s
                if run >= L:
                    vals.append(dq[e, t, j] * sgn)
        res.append((np.median(vals) if vals else np.nan, len(vals)))
    return res
for L in (6, 10, 15):
    st = sat_speed(obs_tr, act_tr, L); sg = sat_speed(obs_tg, act_tg, L)
    print(f'saturated-run length >= {L}: median dq per step (rad) train | target | ratio | n')
    for j in range(7):
        print(f'  joint {j}: {st[j][0]:.5f} | {sg[j][0]:.5f} | {sg[j][0]/st[j][0]:.2f} | {st[j][1]}, {sg[j][1]}')

# 2. joint_vel consistency with finite differences of joint_pos at different lags
def vel_lag(obs, name):
    q = obs[:, :, JP]; v = obs[:, :, JV]
    print(name, 'corr of joint_vel[t] with (q[t+k+1]-q[t+k])/dt for k=-3..2 (all joints pooled)')
    for k in range(-4, 3):
        t0 = 5; t1 = 490
        fd = (q[:, t0+k+1:t1+k+1] - q[:, t0+k:t1+k]) / dt
        vv = v[:, t0:t1]
        print(f'   k={k:+d}: corr {np.corrcoef(fd.ravel(), vv.ravel())[0,1]:.4f}  rms diff {np.sqrt(((fd-vv)**2).mean()):.4f}')
vel_lag(obs_tr, 'TRAIN'); vel_lag(obs_tg, 'TARGET')

# 3. kinematic consistency: fit eef_pos from cos/sin features on TRAIN, test on TARGET at lags
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
C = OBS_FIELDS['joint_pos_cos']; S = OBS_FIELDS['joint_pos_sin']; EP = OBS_FIELDS['eef_pos']
def feats(obs):
    return np.concatenate([obs[..., C], obs[..., S]], -1).reshape(-1, 14)
pf = PolynomialFeatures(3, include_bias=True)
Xtr = pf.fit_transform(feats(obs_tr[:, ::3])); ytr = obs_tr[:, ::3, EP].reshape(-1, 3)
rg = Ridge(alpha=1e-6).fit(Xtr, ytr)
print('\nFK fit rms on train (m):', np.sqrt(((rg.predict(Xtr) - ytr) ** 2).mean()))
for k in range(-3, 4):
    t0, t1 = 5, 490
    Xg = pf.transform(feats(obs_tg[:, t0+k:t1+k])); yg = obs_tg[:, t0:t1, EP].reshape(-1, 3)
    print(f'  target: eef_pos[t] vs FK(joint_pos[t{k:+d}]) rms {np.sqrt(((rg.predict(Xg) - yg) ** 2).mean()):.5f}')
for k in range(-3, 4):
    t0, t1 = 5, 490
    Xg = pf.transform(feats(obs_tr[:20, t0+k:t1+k])); yg = obs_tr[:20, t0:t1, EP].reshape(-1, 3)
    print(f'  train : eef_pos[t] vs FK(joint_pos[t{k:+d}]) rms {np.sqrt(((rg.predict(Xg) - yg) ** 2).mean()):.5f}')
```