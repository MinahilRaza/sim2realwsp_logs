HYPOTHESIS: unknown (target failures occur early: robot0 often never reaches/grasps its handle, suggesting a dynamics change in the arms or object rather than a late-phase problem).

The target failures mostly never reach grasp0 (7 of 10 failures have grasp0 = "no"), and reach0 is often missed, while in training reach0/grasp0 happen within ~20-50 steps. Even target successes show delayed grasp0 (e.g. 374, 378). So something early in the trajectory is different. Since matched seeds start from the same initial state, I will compare the observations step by step between train and target for the same seed: at step 0 they must agree, and the first channels to diverge (joint positions, velocities, eef positions, pot pose) will tell me what physical quantity changed. I will look at which observation groups diverge first and how (e.g. slower joint motion → arm dynamics change; different pot behaviour → object change).

```python
seeds_tg = tg['seed']
O_tr, O_tg = tr['obs'], tg['obs']
A_tr, A_tg = tr['actions'], tg['actions']
fields = list(OBS_FIELDS.keys())
print(fields)
# step 0 agreement
for k, s in enumerate(seeds_tg):
    d0 = np.abs(O_tr[s,0]-O_tg[k,0]).max()
    if k<5: print('seed', s, 'max |obs0 diff|', d0, 'act0 diff', np.abs(A_tr[s,0]-A_tg[k,0]).max())
# divergence by group over first 30 steps for matched episodes
groups = {n: OBS_FIELDS[n] for n in fields}
for t in [0,1,2,3,5,8,12,20,30]:
    row = []
    for n in ['pot_pos','robot0_joint_pos','robot0_joint_vel','robot0_eef_pos','robot0_gripper_qpos','robot1_joint_pos','robot1_joint_vel','robot1_eef_pos']:
        sl = groups[n]
        d = np.mean([np.abs(O_tr[s,t,sl]-O_tg[k,t,sl]).max() for k,s in enumerate(seeds_tg)])
        row.append(f'{n}:{d:.4f}')
    print(t, ' '.join(row))
```