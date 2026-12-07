HYPOTHESIS: The target environment corrupts the carton-position observation — a constant offset of about (+1.4 cm, +1.4 cm, 0) in the world frame plus per-step noise of about 3 mm on milk_pos, also reflected in milk_to_eef_pos — so the policy reaches for a spot ~2 cm away from the real carton and misses or delays the grasp.

The step-0 difference in milk_pos between matched episodes is nearly the same in every seed: mean (0.0143, 0.0145, 0.0002) m with spread 0.003 m, and during the untouched period the target milk_pos jitters with std 0.0029 m per axis while training is static. milk_to_eef_pos at step 0 is zero in training but about (+0.015, -0.015, 0) in target, which looks like the same world-frame offset rotated into the gripper frame (gripper pointing down flips y and z). Arm dynamics and all other fields match. Before designing a fix I need the exact structure: the precise formula and lag for milk_to_eef_pos in training, whether target milk_to_eef_pos is computed from the corrupted milk_pos (same noise sample) or corrupted separately, whether the offset is constant across carton positions and over time, and whether the noise is white. I will fit these on the untouched early steps where the true carton position is known from the matched training episode.

```python
# 1. exact formula for milk_to_eef_pos in TRAIN: try lag combinations and both quats
eqs = OBS_FIELDS['eef_quat_site']
def m2e_pred(O, lag_m, lag_e, quat_sl):
    T = O.shape[1]
    t = np.arange(1, T)
    R = Rot.from_quat(O[:, t - lag_e][:, :, quat_sl].reshape(-1, 4))
    rel = (O[:, t - lag_m][:, :, mp] - O[:, t - lag_e][:, :, ep]).reshape(-1, 3)
    return R.inv().apply(rel).reshape(O.shape[0], T - 1, 3)
for qn, qs in [('eef_quat', eq), ('eef_quat_site', eqs)]:
    for lm in (0, 1):
        for le in (0, 1):
            for name, O in [('train', O_tr), ('target', O_tg)]:
                c = O[:, 1:, me] - m2e_pred(O, lm, le, qs)
                print(f'{qn:14s} lag_milk={lm} lag_eef={le} {name:6s} rms {np.sqrt((c**2).mean((0,1)))}  max {np.abs(c).max()}')

# 2. offset structure on untouched steps (first 30 steps, carton static in both envs)
T0 = 30
truth = O_tr[:, 1:T0, mp]            # true carton position (train obs is exact)
dlt = O_tg[:, 1:T0, mp] - truth       # perturbation delta(t) on milk_pos
print('\ndelta on milk_pos, steps 1..29: mean', dlt.mean((0, 1)), 'std', dlt.std((0, 1)))
print('per-episode mean delta:\n', dlt.mean(1))
resid = dlt - dlt.mean((0, 1))
print('noise: skew-free check, kurtosis (3=gauss, 1.8=uniform):', ((resid**4).mean((0,1)) / (resid**2).mean((0,1))**2))
print('noise lag-1 autocorr per axis:', [(resid[:, 1:, k] * resid[:, :-1, k]).mean() / (resid[:, :, k]**2).mean() for k in range(3)])
print('noise cross-axis corr:\n', np.corrcoef(resid.reshape(-1, 3).T))
# dependence of offset on carton position (scale error?)
X = np.c_[np.ones(20), O_tr[:, 5, mp][:, :2]]
coef, *_ = np.linalg.lstsq(X, dlt.mean(1), rcond=None)
print('regression of per-episode mean delta on [1, x, y] (rows):\n', coef)
print('min/max |delta| (uniform bound check):', dlt.min((0,1)), dlt.max((0,1)))
```