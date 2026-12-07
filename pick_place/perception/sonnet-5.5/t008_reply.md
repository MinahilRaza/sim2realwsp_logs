HYPOTHESIS: Only the carton position observation is corrupted. The target reports the carton at true + b, with b = (+1.49, +1.50, 0) cm in world frame, plus about 3 mm white noise, in both milk_pos and milk_to_eef_pos (rotated into the gripper frame). The policy therefore reaches and grasps about 2.1 cm off the real carton, and its most sensitive input pathway, milk_to_eef_pos, carries that error.

Per metre of carton offset, the first layer is 3-9 times more sensitive to milk_to_eef_pos (84, 108, 40 per m in x, y, z) than to milk_pos (26, 12, 40), so the gripper-frame pathway is the one that matters. The gripper yaw varies a lot: -40° at grasp onset (10th-90th percentile -63° to -21°), changing by about 40° within an episode before grasp. The gripper also tilts about 30°. So the gripper-frame bias R^T b is not constant, and a constant correction of that input could leave errors around 1 cm. Before designing corrections, I want an exact model of the perturbation so I can apply it to the 100 training rollouts as a counterfactual. That means checking which rotation (current or previous step's eef_quat) maps the world-frame perturbation into milk_to_eef_pos, using the step-0 values (where the true relative position is 0) and later rest steps. If one choice reproduces the target observations to within about 1 mm, I can simulate "the target sensor" on all training states and measure how much each candidate fix restores the original actions.

```python
# Step 0: m2e_obs should be R^T (milk_obs - true_rest) exactly if same noise; check with eef_quat at step 0
err0=[]
for e in range(20):
    p = o_tg[e,0,F['milk_pos']] - o_tr[e,0,F['milk_pos']]  # b + n0 (true pos at step0 = train step0 value)
    R = Rot.from_quat(o_tg[e,0,F['eef_quat']])
    err0.append(np.abs(R.inv().apply(p) - o_tg[e,0,0:3]).max())
print('step0 err using R0, milk at train step0:', np.round(err0,5))
# later rest steps t in 1..30: m2e_obs[t] = R_{t-1}^T(true - eef_{t-1}) + R_?^T (milk_obs[t] - true_t)
# true carton z at rest: use train trajectory value at same step (carton settling identical before contact)
for which in ['prev','cur']:
    errs=[]
    for e in range(20):
        for t in range(1,30):
            true_t = o_tr[e,t,F['milk_pos']]; true_tm1 = o_tr[e,t-1,F['milk_pos']]
            Rp = Rot.from_quat(o_tg[e,t-1,F['eef_quat']]); Rc = Rot.from_quat(o_tg[e,t,F['eef_quat']])
            clean = Rp.inv().apply(true_tm1 - o_tg[e,t-1,F['eef_pos']])
            pert = o_tg[e,t,F['milk_pos']] - true_t
            Rx = Rp if which=='prev' else Rc
            errs.append(np.abs(clean + Rx.inv().apply(pert) - o_tg[e,t,0:3]).max())
    print(which, 'max err', np.max(errs).round(5), 'median', np.median(errs).round(6))
# does the train obs satisfy clean formula exactly?
errs=[]
for e in range(20):
    for t in range(1,30):
        Rp = Rot.from_quat(o_tr[e,t-1,F['eef_quat']])
        errs.append(np.abs(Rp.inv().apply(o_tr[e,t-1,F['milk_pos']] - o_tr[e,t-1,F['eef_pos']]) - o_tr[e,t,0:3]).max())
print('train clean formula err max', np.max(errs).round(5), 'median', np.median(errs).round(6))
```