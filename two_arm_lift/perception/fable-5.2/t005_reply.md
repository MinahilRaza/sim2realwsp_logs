HYPOTHESIS: In the target environment the pot position observation is corrupted: a constant bias of about +1 cm in world x plus per-step noise of about 3 mm per axis, shared by pot_pos, handle0/1_xpos and both gripper_to_handle vectors; the bias makes the arms aim about 1 cm off the handles so robot0's fingers often fail to close on handle0, and the noise adds action jitter.

Run 4 showed that in the untouched period (pot physically static, as in the matched training episode) the target pot_pos jitters from step to step by ~3.4 mm per axis, while in training it is constant to 0.04 mm; and the mean is shifted in x by about +1 cm. The lift/success flags (true state) are consistent with reported z up to ±5 mm, which fits sensing noise rather than real motion. Now I will quantify this precisely: the bias vector and noise standard deviation per axis (using steps before any contact, where the true pot pose equals the matched training value), whether the bias is in the world or pot frame, whether the noise is temporally correlated, whether the same noise sample appears in all five pot-related fields, and whether any other observation field (pot_quat, eef_pos, joint values) is also corrupted. A constant world-frame bias that is identical across episodes and fields would confirm the hypothesis and gives an exactly computable input-layer correction.

```python
# Untouched window: steps 0..14 (pot static in matched train episodes?)
T0 = 15
static = np.abs(pp_tr[jm][:, :T0] - pp_tr[jm][:, :1]).max()
print('train pot max displacement in first %d steps: %.5f' % (T0, static))
true_pot = pp_tr[jm][:, :T0]                      # same initial state -> true pot position in target as well (before contact)
err = pp_tg[:, :T0] - true_pot                    # [20, T0, 3]
print('bias (mean err) x,y,z:', np.round(err.mean((0, 1)), 5), ' +- se', np.round(err.std((0, 1)) / np.sqrt(err.shape[0]*err.shape[1]), 5))
print('noise std x,y,z (after removing global mean):', np.round(err.std((0, 1)), 5))
print('per-episode mean err (x,y,z):\n', np.round(err.mean(1), 4))
print('std across episodes of per-episode mean:', np.round(err.mean(1).std(0), 5), ' expected if iid per step:', np.round(err.std((0, 1)) / np.sqrt(T0), 5))
# temporal autocorrelation lag 1
e0 = err - err.mean((0, 1))
ac = [(e0[:, 1:, k] * e0[:, :-1, k]).mean() / (e0[:, :, k] ** 2).mean() for k in range(3)]
print('lag-1 autocorrelation of noise x,y,z:', np.round(ac, 3))
from scipy import stats
print('noise kurtosis (0 = gaussian):', np.round(stats.kurtosis(e0.reshape(-1, 3), axis=0), 2), ' max |noise|:', np.round(np.abs(e0).max((0, 1)), 4))

# bias in world or pot frame? regress x-error on pot yaw
q = obs_tg[:, 0, sl('pot_quat')].astype(np.float64)
yaw = 2 * np.arctan2(q[:, 2], q[:, 3])
print('pot yaw (deg) per target episode:', np.round(np.degrees(yaw), 1))
me = err.mean(1)
print('corr(per-ep x err, cos yaw)=%.2f  corr(x err, sin yaw)=%.2f  corr(y err, sin yaw)=%.2f' % (
    np.corrcoef(me[:, 0], np.cos(yaw))[0, 1], np.corrcoef(me[:, 0], np.sin(yaw))[0, 1], np.corrcoef(me[:, 1], np.sin(yaw))[0, 1]))

# same noise sample in all pot-related fields?
for name, obs in (('train', obs_tr), ('target', obs_tg)):
    o = obs.astype(np.float64)
    c0 = o[:, :, sl('handle0_xpos')] - o[:, :, sl('robot0_eef_pos')] - o[:, :, sl('gripper0_to_handle0')]
    c1 = o[:, :, sl('handle1_xpos')] - o[:, :, sl('robot1_eef_pos')] - o[:, :, sl('gripper1_to_handle1')]
    print(f'{name}: max |handle0 - eef0 - g0_to_h0| = {np.abs(c0).max():.2e}; robot1: {np.abs(c1).max():.2e}')
    # joint cos/sin consistency
    for r in (0, 1):
        jp = o[:, :, sl(f'robot{r}_joint_pos')]
        print(f'   robot{r}: max|cos(q)-cos_obs| {np.abs(np.cos(jp)-o[:, :, sl(f"robot{r}_joint_pos_cos")]).max():.2e}  max|sin(q)-sin_obs| {np.abs(np.sin(jp)-o[:, :, sl(f"robot{r}_joint_pos_sin")]).max():.2e}')

# other fields: roughness (mean |second difference|) in the first 15 steps, target vs matched train
print('\nmean |2nd difference| over t<15, train(matched) vs target, per field:')
for k, v in F.items():
    a = np.abs(np.diff(obs_tr[jm][:, :T0, v].astype(np.float64), 2, axis=1)).mean()
    b = np.abs(np.diff(obs_tg[:, :T0, v].astype(np.float64), 2, axis=1)).mean()
    print('  %-24s train %.6f  target %.6f  ratio %.2f' % (k, a, b, b / max(a, 1e-12)))
```