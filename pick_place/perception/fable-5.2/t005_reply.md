HYPOTHESIS: The target environment adds a perturbation delta(t) = constant offset (about +1.5 cm in x and +1.5 cm in y, world frame) + white Gaussian noise (std 3 mm per axis) to the observed carton position, entering milk_pos directly and milk_to_eef_pos rotated into the gripper frame; the policy then steers the hand to a point ~2.1 cm from the real carton and misses or delays the grasp.

Run 4 established the training formula exactly: milk_to_eef_pos(t) = R(t)^T (milk_pos(t-1) - eef_pos(t)) with the current eef_quat (residual 1e-7). In target the offset on milk_pos is (0.0148, 0.0149, -0.0002) m, the same in every episode (per-episode means within ~1 mm), independent of carton position (regression slopes ~0), and the noise is white, Gaussian (kurtosis ~3), uncorrelated across axes, std 0.003 m. The lag-0 residual in target is smaller than the lag-1 residual, suggesting milk_to_eef_pos carries the same perturbation sample as milk_pos at that step. I will now test that model exactly: R(t)·m2e(t) + eef(t) - milk_pos(t) should equal the carton's one-step motion (zero while untouched) if both fields carry the same delta(t). I will also check whether the offset stays constant later in the episode and in the target bin, using the reward (which encodes the true hand-carton distance when not grasped) and the resting carton height.

```python
# 1. same-sample model: R(t) m2e_obs(t) + eef(t) - milk_obs(t) = milk_true(t-1) - milk_true(t)
def lag0_resid(O):
    E, T, _ = O.shape
    R = Rot.from_quat(O[:, :, eq].reshape(-1, 4))
    w = R.apply(O[:, :, me].reshape(-1, 3)).reshape(E, T, 3)
    return w + O[:, :, ep] - O[:, :, mp]
r_tg = lag0_resid(O_tg); r_tr = lag0_resid(O_tr)
print('untouched steps 2..30: |resid| max  train', np.abs(r_tr[:, 2:30]).max(), ' target', np.abs(r_tg[:, 2:30]).max())
print('whole episode rms: train', np.sqrt((r_tr[:, 1:]**2).mean((0,1))), ' target', np.sqrt((r_tg[:, 1:]**2).mean((0,1))))
# step 0: m2e_obs(0) should be R(0)^T delta(0), i.e. R(0) m2e(0) = milk_obs(0) - milk_true(0)
R0 = Rot.from_quat(O_tg[:, 0, eq])
print('step 0: max | R0 m2e_obs(0) - (milk_obs(0)-milk_train(0)) | =', np.abs(R0.apply(O_tg[:, 0, me]) - d0).max())

# 2. is the offset constant later in the episode?  reward gives true distance when r<0.1 (not grasped, not over compartment)
rew = tg['rewards']; ph = tg['phases']
rel_obs = O_tg[:, 1:, mp] - O_tg[:, 1:, ep]          # obs after step t -> aligned with rewards[:, t]
r = rew[:, :-1]
mask = (r < 0.0999) & (r > 1e-4) & (~ph[:, :-1, 1])
d_true = np.arctanh(np.clip(1 - 10 * r, -0.999999, 0.999999)) / 10
from scipy.optimize import least_squares
def fit_b(sel):
    ro = rel_obs[sel]; dt = d_true[sel]
    f = lambda b: np.linalg.norm(ro - b, axis=1) - dt
    s = least_squares(f, np.zeros(3))
    return s.x, np.sqrt((s.fun**2).mean()), sel.sum()
tt = np.broadcast_to(np.arange(499)[None], mask.shape)
good = mask & (d_true < 0.30)          # tanh saturates at large distance -> keep well-conditioned samples
for name, sel in [('steps   0-60 ', good & (tt < 60)), ('steps  60-150', good & (tt >= 60) & (tt < 150)),
                  ('steps 150-300', good & (tt >= 150) & (tt < 300)), ('steps 300-499', good & (tt >= 300)),
                  ('all          ', good)]:
    if sel.sum() > 30:
        b, rms, n = fit_b(sel)
        print(f'{name}: fitted offset b = {b}, resid rms {rms:.4f} m, n={n}')

# 3. resting height of the carton after successful placement: observed z vs training
succ_tg = tg['success']
print('\nobserved carton z, last 50 steps of successful episodes: target mean', O_tg[succ_tg, -50:, 9].mean(), 'std', O_tg[succ_tg, -50:, 9].std(),
      ' train mean', tr['obs'][tr['success'], -50:, 9].mean(), 'std', tr['obs'][tr['success'], -50:, 9].std())
print('clip_obs', NORM['clip_obs'], 'eps', NORM['epsilon'])
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
print('obs std: m2e', sd[0:3], ' milk_pos', sd[7:10], ' mean m2e', NORM['obs_mean'][0:3], ' mean milk_pos', NORM['obs_mean'][7:10])
```