HYPOTHESIS: Something in the target environment slows the arm or the grasp (e.g., weaker joint tracking, a heavier load, or a changed carton/gripper), so the timed policy grasps late or misses.

In every matched seed the target episode grasps later than its training twin (e.g. seed 0: 121 vs 80; seed 8: 73 vs 58). Several training successes (1, 4, 15, 25, 35, 37) become target failures, mostly at or before the grasp. The reach phase is also met more often in the target, so the hand ends up nearer the carton centre or lingers there. Next I'll compare matched seeds step by step from step 0. The quantities are eef_pos divergence, joint-position change per step relative to the commanded 0.05*a, gripper qpos and the carton position. A different joint response to the same actions would point to the controller or arm dynamics. Identical arm motion with a carton or gripper that behaves differently would point to the object or gripper.

```python
S = OBS_FIELDS
seeds_tg = tg['seed']; 
idx_tr = {s:i for i,s in enumerate(tr['seed'])}
def f(d, e, name): return d['obs'][e][:, S[name]]
for e in [0, 2, 8]:
    s = seeds_tg[e]; et = idx_tr[s]
    print('seed', s)
    for t in [0,1,2,5,10,20,30,40,50,60]:
        a_tg = tg['actions'][e,t]; a_tr = tr['actions'][et,t]
        print(t, 'eefdiff %.4f'%np.linalg.norm(f(tg,e,'eef_pos')[t]-f(tr,et,'eef_pos')[t]),
              'jdiff %.4f'%np.abs(f(tg,e,'joint_pos')[t]-f(tr,et,'joint_pos')[t]).max(),
              'adiff %.3f'%np.abs(a_tg-a_tr).max(),
              'milkdiff %.4f'%np.linalg.norm(f(tg,e,'milk_pos')[t]-f(tr,et,'milk_pos')[t]),
              'grip tg', np.round(f(tg,e,'gripper_qpos')[t],4), 'tr', np.round(f(tr,et,'gripper_qpos')[t],4))
```