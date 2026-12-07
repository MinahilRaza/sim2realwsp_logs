HYPOTHESIS: The target environment makes the arm about 0.71x as fast (stiffness roughly halved) and delays every action by two control steps; the policy reads joint velocity (mainly joints 1, 3, 4, 6) as the cue that keeps the gripper open while the arm travels, so the slower arm triggers early closing, and the dead time destabilises the feedback loops, so closing is uncoordinated with the hand's alignment.

The sensitivities explain the size of the premature-closing shift: the gripper command falls with the velocity of joints 1, 3, 5 and 6 (about -0.42, -0.19, -0.14 and -0.45 per normalised unit) and rises with joint 4, and during the approach these joints travel at roughly two normalised units, so losing 29% of the speed raises the command by about 0.9, which is what the matched states showed. The median local self-gains of the arm are moderate, so the arm loops are not uniformly relay-like; the large oscillation must come from specific phases where the loop gain is high. To evaluate fixes properly I need to be able to construct kinematically consistent "advanced" observations (the arm moved ahead by a short time), so I will now build a kinematic model of the data: a polynomial fit from joint angles to hand position and orientation, and a check of how the carton-in-gripper-frame inputs are computed from carton and hand pose with the one-step lag. I will also measure how well the future joint positions and velocities two steps ahead can be predicted linearly from the current velocity and acceleration in the target data, which tells me how much a first-layer anticipation edit can achieve. If positions two steps ahead are predicted with small error but velocities are not, anticipation should be applied to position-type inputs only.

```python
from scipy.spatial.transform import Rotation as Rot
EQ = OBS_FIELDS['eef_quat']; EQS = OBS_FIELDS['eef_quat_site']; M2Q = OBS_FIELDS['milk_to_eef_quat']

# 1. check milk_to_eef_pos formula with one-step lag
def check_m2e(obs, name):
    e = slice(0, 20)
    R = Rot.from_quat(obs[e, :-1, EQ].reshape(-1, 4)).as_matrix()        # at t-1
    rel = (obs[e, :-1, MP] - obs[e, :-1, EP]).reshape(-1, 3)
    pred = np.einsum('nji,nj->ni', R, rel)                                 # R^T rel
    err = pred - obs[e, 1:, M2E].reshape(-1, 3)
    R2 = Rot.from_quat(obs[e, :-1, EQS].reshape(-1, 4)).as_matrix()
    pred2 = np.einsum('nji,nj->ni', R2, rel)
    err2 = pred2 - obs[e, 1:, M2E].reshape(-1, 3)
    print(f'{name}: milk_to_eef_pos[t] vs R(eef_quat[t-1])^T (milk-eef)[t-1]: rms {np.sqrt((err**2).mean()):.5f} ; with eef_quat_site: rms {np.sqrt((err2**2).mean()):.5f}')
check_m2e(obs_tr, 'train'); check_m2e(obs_tg, 'target')

# quaternion sign consistency
for nm, s in (('eef_quat', EQ), ('eef_quat_site', EQS), ('milk_to_eef_quat', M2Q)):
    q = np.concatenate([obs_tr[:, 1:, s].reshape(-1, 4), obs_tg[:, 1:, s].reshape(-1, 4)])
    print(nm, 'component ranges min', np.round(q.min(0), 2), 'max', np.round(q.max(0), 2))

# 2. FK polynomial for eef_pos, eef_quat, eef_quat_site (fit on train + target, subsampled; test on held-out steps)
allobs = np.concatenate([obs_tr.reshape(-1, 64), obs_tg.reshape(-1, 64)])
rng = np.random.RandomState(0)
idx = rng.permutation(len(allobs)); tr_idx = idx[:30000]; te_idx = idx[30000:40000]
def kin_feats(q):
    return np.concatenate([np.cos(q), np.sin(q)], -1)
pf4 = PolynomialFeatures(4, include_bias=True)
Xk = pf4.fit_transform(kin_feats(allobs[tr_idx][:, JP].astype(np.float64)))
targets = np.concatenate([allobs[:, EP], allobs[:, EQ], allobs[:, EQS]], 1).astype(np.float64)
fk = Ridge(alpha=1e-8).fit(Xk, targets[tr_idx])
pred = fk.predict(pf4.transform(kin_feats(allobs[te_idx][:, JP].astype(np.float64))))
err = pred - targets[te_idx]
print('\nFK poly(4) held-out rms: eef_pos', np.sqrt((err[:, :3]**2).mean()).round(6), ' eef_quat', np.sqrt((err[:, 3:7]**2).mean()).round(5), ' eef_quat_site', np.sqrt((err[:, 7:]**2).mean()).round(5))
print('   target-only rms: ', np.sqrt(((fk.predict(pf4.transform(kin_feats(obs_tg[:, ::5, JP].reshape(-1, 7).astype(np.float64)))) - np.concatenate([obs_tg[:, ::5, EP], obs_tg[:, ::5, EQ], obs_tg[:, ::5, EQS]], -1).reshape(-1, 11))**2).mean(0)).round(5))
print('cos/sin obs consistent with joint_pos? max err', np.abs(np.cos(allobs[:, JP]) - allobs[:, OBS_FIELDS['joint_pos_cos']]).max(), np.abs(np.sin(allobs[:, JP]) - allobs[:, OBS_FIELDS['joint_pos_sin']]).max())

# 3. predictability two steps ahead in the target (and one step in train) from current vel/acc
def pred_ahead(obs, h, name):
    q = obs[:, :, JP].astype(np.float64); v = obs[:, :, JV].astype(np.float64); a = obs[:, :, JA].astype(np.float64)
    t = slice(5, 495 - h); t2 = slice(5 + h, 495)
    dq = (q[:, t2] - q[:, t]).reshape(-1, 7); dv = (v[:, t2] - v[:, t]).reshape(-1, 7)
    V = v[:, t].reshape(-1, 7); A = a[:, t].reshape(-1, 7)
    print(f'{name}, horizon {h} steps:')
    for j in (0, 1, 3, 6):
        # position increment from velocity only (fixed coefficient h*dt), and fitted with vel+acc
        r_fixed = dq[:, j] - h * dt * V[:, j]
        X = np.stack([V[:, j], A[:, j]], 1); c, *_ = np.linalg.lstsq(X, dq[:, j], rcond=None)
        r_fit = dq[:, j] - X @ c
        cv, *_ = np.linalg.lstsq(X, v[:, t2].reshape(-1, 7)[:, j], rcond=None)
        r_v = v[:, t2].reshape(-1, 7)[:, j] - X @ cv
        print(f'   joint {j}: rms dq {dq[:, j].std():.4f} | resid with h*dt*v {r_fixed.std():.4f} | fitted (v,acc) coef {np.round(c, 4)} resid {r_fit.std():.4f} || v ahead: rms {V[:, j].std():.3f} coef {np.round(cv, 3)} resid {r_v.std():.3f}')
pred_ahead(obs_tg, 2, 'TARGET'); pred_ahead(obs_tg, 3, 'TARGET'); pred_ahead(obs_tr, 2, 'TRAIN')
# gripper
g = obs_tg[:, :, 60].astype(np.float64); gv = obs_tg[:, :, 62].astype(np.float64)
for h in (1, 2, 3):
    dgg = (g[:, 5 + h:495] - g[:, 5:495 - h]).ravel(); vv = gv[:, 5:495 - h].ravel()
    c = (dgg * vv).sum() / (vv * vv).sum()
    print(f'TARGET finger: horizon {h}: rms d {dgg.std():.5f}, resid with h*dt*v {(dgg - h*dt*vv).std():.5f}, fitted coef {c:.4f} (h*dt={h*dt:.2f}) resid {(dgg - c*vv).std():.5f}')
```