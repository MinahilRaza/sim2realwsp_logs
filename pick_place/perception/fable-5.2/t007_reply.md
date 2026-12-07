HYPOTHESIS: The target environment adds delta(t) = constant world-frame offset b ≈ (+0.015, +0.015, 0) m plus white noise (3 mm/axis) to the observed carton position; the policy is steered mainly by milk_to_eef_pos, where the offset appears as R(t)^T·b (about 1.9 cm along the gripper's finger-closing axis), so the hand closes ~2 cm off-centre on a 5 cm carton and the grasp fails or is delayed.

Applying the perturbation model to clean training observations shows the pathway: the offset on milk_to_eef_pos alone changes joint actions by rms 0.25-0.38 (joints 0 and 2) before the grasp, while the offset on milk_pos alone gives only ~0.04 and the 3 mm noise gives zero-mean jitter of ~0.05. So the damage comes from the systematic offset through the milk_to_eef_pos inputs, not from noise. In the gripper frame the offset is not constant: y is steady near -0.019 m but x ranges from -0.019 to +0.017 m as the hand yaws, so a constant bias correction for milk_to_eef_pos would leave errors of up to ~2 cm in x. The correction must therefore depend on hand orientation, which the first layer can read from eef_quat. Next I will measure the orientation range and quaternion sign consistency, look at the true hand-carton geometry when the gripper closes in target versus training, and quantify how well candidate corrections of R^T·b (constant, first-order expansion in eef_quat) reproduce the exact one.

```python
# 1. orientation statistics of the hand (eef_quat) in training and target
q_tr = OT[:, :, eq]; q_tg = O_tg[:, :, eq].astype(np.float64)
print('eef_quat train: mean', q_tr.mean((0, 1)), 'std', q_tr.std((0, 1)), 'min', q_tr.min((0, 1)), 'max', q_tr.max((0, 1)))
print('eef_quat target: mean', q_tg.mean((0, 1)), 'std', q_tg.std((0, 1)), 'min', q_tg.min((0, 1)), 'max', q_tg.max((0, 1)))
print('norm of eef_quat: ', np.linalg.norm(q_tr, axis=2).min(), np.linalg.norm(q_tr, axis=2).max())
Rm = Rall.as_matrix().reshape(E, T, 3, 3)
tilt = np.degrees(np.arccos(np.clip(-Rm[:, :, 2, 2], -1, 1)))      # angle between gripper z axis and world -z
yaw = np.degrees(np.arctan2(Rm[:, :, 1, 0], Rm[:, :, 0, 0]))       # heading of gripper x axis in world
for nm, m in [('all', np.ones((E, T), bool)), ('pre-grasp', pre), ('near pre-grasp', near), ('grasped', PH[:, :, 1])]:
    print(f'{nm:15s} tilt deg: mean {tilt[m].mean():6.1f} p1 {np.percentile(tilt[m],1):6.1f} p99 {np.percentile(tilt[m],99):6.1f} | yaw deg: mean {yaw[m].mean():7.1f} std {yaw[m].std():5.1f} p1 {np.percentile(yaw[m],1):7.1f} p99 {np.percentile(yaw[m],99):7.1f}')

# 2. true hand-carton geometry at the moment the gripper command first goes to "close" (a[7] > 0)
def first_close(A):
    return np.array([int(np.argmax(a[:, 7] > 0)) if (a[:, 7] > 0).any() else -1 for a in A])
fc_tr = first_close(tr['actions']); fc_tg = first_close(tg['actions'])
m2e_true_tr = np.array([OT[i, fc_tr[i] + 1, me] for i in range(E) if 0 <= fc_tr[i] < T - 1])
Rtg = Rot.from_quat(q_tg.reshape(-1, 4))
bg_tg = Rtg.inv().apply(np.tile(b_w, (20 * T, 1))).reshape(20, T, 3)
m2e_true_tg_all = O_tg[:, :, me] - bg_tg                              # de-biased (noise remains)
print('\nfirst close step: train median', np.median(fc_tr), ' target', fc_tg)
m_obs = np.array([O_tg[j, fc_tg[j] + 1, me] for j in range(20)])
m_tru = np.array([m2e_true_tg_all[j, fc_tg[j] + 1] for j in range(20)])
print('TRAIN  true m2e at first close: mean', m2e_true_tr.mean(0), 'std', m2e_true_tr.std(0))
print('TARGET observed m2e at first close: mean', m_obs.mean(0), 'std', m_obs.std(0))
print('TARGET true m2e at first close    : mean', m_tru.mean(0), 'std', m_tru.std(0))
print('per target episode (seed, success, first close, first grasp, true m2e xyz at close, R^T b at close):')
for j in range(20):
    print(f'  {int(tg["seed"][j]):2d} {bool(tg["success"][j])!s:5s} close {fc_tg[j]:3d} grasp {tg["phase_first_step"][j,1]:3d}  true {m_tru[j]}  R^Tb {bg_tg[j, fc_tg[j]+1]}')
```