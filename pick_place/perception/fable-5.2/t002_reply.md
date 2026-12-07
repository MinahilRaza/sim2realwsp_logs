HYPOTHESIS: unknown — the target failures break off at or before the grasp phase (grasp is late or never made in seeds 1, 2, 8, 15, 18, 20, 24, 26, 31), so the difference likely affects how the hand arrives at the carton or how the gripper closes.

The forward pass reproduces the recorded actions exactly (error ~3e-8), so counterfactual passes are trustworthy. In matched seeds, target successes have nearly the same timing as training, while the failures show grasp delayed by 50-300 steps or never reached, with reach often happening where training did not need it. That points to something at the approach/grasp stage rather than at carry or place. Next I will compare matched episodes step by step from the common initial state: check that step-0 observations are identical, then see where the trajectories first diverge and in which observation fields (joint response to actions, gripper finger motion, carton pose, end-effector fields). A dynamics change (e.g. joint tracking or gripper speed) would show as a different response to the same actions; an observation change would show as an inconsistency between observation fields.

```python
def F(d, name): return d['obs'][..., OBS_FIELDS[name]]

idx_tr = np.array([int(np.where(tr['seed'] == s)[0][0]) for s in tg['seed']])
O_tr = tr['obs'][idx_tr]; A_tr = tr['actions'][idx_tr]
O_tg = tg['obs'];          A_tg = tg['actions']

# 1. step-0 observation differences per field
print('step-0 max abs obs difference per field (target vs matched train):')
for n, sl in OBS_FIELDS.items():
    print(f'  {n:18s}', np.abs(O_tg[:, 0, sl] - O_tr[:, 0, sl]).max(axis=0))

# 2. first step where trajectories diverge, per field
print('\nmean abs difference per field at steps 1,2,3,5,10,20,40:')
for n, sl in OBS_FIELDS.items():
    print(f'  {n:18s}', [float(np.round(np.abs(O_tg[:, t, sl] - O_tr[:, t, sl]).mean(), 5)) for t in (1, 2, 3, 5, 10, 20, 40)])

# 3. response of joints to actions: delta q over a step vs commanded 0.05*a
def step_response(O, A, T=60):
    q = O[:, :, OBS_FIELDS['joint_pos']]
    dq = q[:, 1:T+1] - q[:, :T]
    cmd = 0.05 * np.clip(A[:, :T, :7], -1, 1)
    return dq, cmd
for name, (O, A) in [('train', (O_tr, A_tr)), ('target', (O_tg, A_tg))]:
    dq, cmd = step_response(O, A)
    print(f'\n{name}: per-joint ratio  sum(dq*cmd)/sum(cmd^2) over first 60 steps')
    print('  ', (dq * cmd).sum(axis=(0, 1)) / (cmd ** 2).sum(axis=(0, 1)))

# 4. first-step actions equal?
print('\nstep-0 action diff max:', np.abs(A_tg[:, 0] - A_tr[:, 0]).max())
print('step-1 obs joint_pos diff (seed 0):', O_tg[0, 1, OBS_FIELDS['joint_pos']] - O_tr[0, 1, OBS_FIELDS['joint_pos']])
print('step-1..5 joint_vel seed0 train:\n', O_tr[0, 1:6, OBS_FIELDS['joint_vel']])
print('step-1..5 joint_vel seed0 target:\n', O_tg[0, 1:6, OBS_FIELDS['joint_vel']])
```