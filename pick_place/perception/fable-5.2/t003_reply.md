HYPOTHESIS: The target environment changes what the policy observes about the carton position (milk_pos and milk_to_eef_pos differ at step 0 by up to ~2 cm although the initial state is identical), not the arm dynamics, and the misplaced carton estimate makes the hand miss the grasp.

Joint response to commands is the same in both environments (per-joint gain ratios agree within ~2%) and joints, end-effector and gripper fields are identical at step 0. But milk_pos differs at step 0 by up to 2.1 cm in x and y and 0.8 cm in z, and milk_to_eef_pos is non-zero or different at step 0 too, while milk_quat is identical. So the carton observation is perturbed. I now need to characterise the perturbation: is it a constant offset per episode, a bias common to all episodes, a scale error, or per-step noise? I will look at the step-0 differences per seed, their time course while the carton is still untouched (first ~40 steps, when the true carton position is static), and whether milk_to_eef_pos is consistent with milk_pos and eef_pos in each environment.

```python
from scipy.spatial.transform import Rotation as Rot
mp = OBS_FIELDS['milk_pos']; me = OBS_FIELDS['milk_to_eef_pos']; ep = OBS_FIELDS['eef_pos']; eq = OBS_FIELDS['eef_quat']

d0 = O_tg[:, 0, mp] - O_tr[:, 0, mp]
print('step-0 milk_pos target - train, per seed:')
for j, s in enumerate(tg['seed']):
    print(f'  seed {int(s):2d} succ={bool(tg["success"][j])!s:5s}', d0[j], ' train milk_pos', O_tr[j, 0, mp], ' m2e tg', O_tg[j, 0, me], ' m2e tr', O_tr[j, 0, me])
print('mean', d0.mean(0), 'std', d0.std(0))

# time course while the carton is untouched: is target milk_pos static or noisy?
print('\nper-step std of milk_pos over steps 0..30 (carton untouched):')
print(' train :', O_tr[:, :30, mp].std(axis=1).mean(0))
print(' target:', O_tg[:, :30, mp].std(axis=1).mean(0))
print('\nseed 0 target milk_pos steps 0..9:\n', O_tg[0, :10, mp])
print('seed 0 train milk_pos steps 0..9:\n', O_tr[0, :10, mp])
print('\nseed 0 target milk_pos - train, steps 0..9:\n', O_tg[0, :10, mp] - O_tr[0, :10, mp])

# consistency: milk_to_eef_pos(t) should equal R(t-1)^T (milk_pos(t-1) - eef_pos(t-1))
def consistency(O):
    R = Rot.from_quat(O[:, :-1, eq].reshape(-1, 4))
    rel = (O[:, :-1, mp] - O[:, :-1, ep]).reshape(-1, 3)
    pred = R.inv().apply(rel).reshape(O.shape[0], -1, 3)
    return O[:, 1:, me] - pred
for name, O in [('train', O_tr), ('target', O_tg)]:
    c = consistency(O)
    print(f'\n{name}: milk_to_eef_pos(t) - R^T(milk_pos-eef_pos)(t-1): mean {c.mean((0,1))}, std {c.std((0,1))}, max abs {np.abs(c).max((0,1))}')
```