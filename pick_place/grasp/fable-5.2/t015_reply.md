HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); closing and releasing therefore lag the arm's schedule by 10–16 steps, and in addition the arm's approach is perturbed because the arm commands read the (now unusual) finger position and velocity during the dithering pre-close phase.

Seeds 10 and 21 show a second-order effect: both pre-close, but during the dithering phase the target hand falls about 2 cm behind in the gripper-frame x direction (rel x −2.9 cm at the firm close versus −1.1 cm in training), and then the fingers sweep past the carton width without gripping while the lift starts on schedule. The arm commands in the dither phase differ between the environments at the same step (for example joint 3 at step 42: −0.8 in training, +1.7 in target), so the arm does read the finger state during the approach, even though it ignores it for the lift decision. I need to know which gripper input matters for the arm: finger velocity (3.3x smaller in target for the same command) or finger position. I will test on matched pairs at early steps, where the arm state is still almost identical: feed the target observation with (a) finger velocity multiplied by 3.3, (b) finger position replaced by the training value, (c) both, and measure how close the arm action comes to the training action. If (a) closes most of the gap, an input recalibration of gripper_qvel is justified as part of the fix; if (b) dominates, it is the finger position lag itself and recalibration will not help.

```python
def act_pre(Wd, obs):
    return policy_forward(Wd, obs)[5]

res = {k: [] for k in ['orig', 'vel x3.33', 'qpos<-train', 'both', 'qvel<-train', 'all gripper<-train']}
arm_gap = []
for t in range(2, 16):
    ot = O_tg[:, t].copy(); otr = O_tr[idx_tr, t]
    ztr = act_pre(W, otr)
    # how different is the non-gripper part of the observation?  replace all gripper fields by the training ones
    variants = {}
    variants['orig'] = ot
    v = ot.copy(); v[:, 62:64] *= 3.33; variants['vel x3.33'] = v
    v = ot.copy(); v[:, 60:62] = otr[:, 60:62]; variants['qpos<-train'] = v
    v = ot.copy(); v[:, 60:62] = otr[:, 60:62]; v[:, 62:64] *= 3.33; variants['both'] = v
    v = ot.copy(); v[:, 62:64] = otr[:, 62:64]; variants['qvel<-train'] = v
    v = ot.copy(); v[:, 60:64] = otr[:, 60:64]; variants['all gripper<-train'] = v
    for k, v in variants.items():
        z = act_pre(W, v)
        res[k].append(np.abs(np.clip(z, -1, 1) - np.clip(ztr, -1, 1)).mean(0))
print('Mean |clipped action - training action| over matched pairs, steps 2-15 (arm state nearly identical there)')
print('variant                 a0     a1     a2     a3     a4     a5     a6     a7')
for k, v in res.items():
    m = np.mean(v, 0)
    print(f'{k:20s} ' + ' '.join(f'{x:6.3f}' for x in m))

# sensitivity of arm actions to gripper inputs over all training approach states (finite differences in normalized units)
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
print('\nnormalisation std of gripper_qpos:', sd[60:62], ' gripper_qvel:', sd[62:64], ' means:', NORM['obs_mean'][60:64])
print('clip_obs =', NORM['clip_obs'])
# fraction of normalized gripper inputs that are clipped
xn_tr = normalize(O_tr.reshape(-1, 64)); xn_tg = normalize(O_tg.reshape(-1, 64))
print('share of |normalized input| at clip: train qpos', (np.abs(xn_tr[:, 60:62]) >= NORM['clip_obs'] - 1e-6).mean(), ' qvel', (np.abs(xn_tr[:, 62:64]) >= NORM['clip_obs'] - 1e-6).mean(),
      '| target qpos', (np.abs(xn_tg[:, 60:62]) >= NORM['clip_obs'] - 1e-6).mean(), ' qvel', (np.abs(xn_tg[:, 62:64]) >= NORM['clip_obs'] - 1e-6).mean())
print('normalized qvel range train', xn_tr[:, 62].min(), xn_tr[:, 62].max(), ' target', xn_tg[:, 62].min(), xn_tg[:, 62].max())
print('column norms of W0 for gripper inputs:', np.linalg.norm(W['W0'][:, 60:64], axis=0), ' median column norm:', np.median(np.linalg.norm(W['W0'], axis=0)))
```