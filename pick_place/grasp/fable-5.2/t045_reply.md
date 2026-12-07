HYPOTHESIS: The target gripper actuates ~3.3x slower (finger command integrator step 0.06 instead of 0.2), so the arm reverses into the lift before the fingers have reached the carton, and the late release carries the carton past its compartment; the gripper command must anticipate, or the arm reversal must wait for the fingers.

This run gave the sharpest evidence so far: in training the opening at the arm reversal equals the eventual grasp opening (median gap 0.5 mm), so the reversal normally coincides with the fingers arriving. In the target, the episodes that held the carton had a long lead between close command and reversal (12-21 steps; seeds 1, 4, 5, 11, 12, 13, 17), while the failures had a 2-7 step lead with the opening still 54-71 mm. So the arm does sometimes wait, which my earlier note ("lift not gated on finger state") does not explain. I need to know what triggers the reversal: the relative height of the hand over the carton, the carton being disturbed, or the finger state. I will swap individual observation groups at the reversal step back to their values 6 steps earlier and measure how much of the a1/a3 change each group undoes, in both datasets. If the reversal is driven by the relative pose, the milk_to_eef and joint groups will dominate; if finger state matters, gripper_qpos/qvel will show a clear share.

```python
groups = {'milk_to_eef_pos': slice(0, 3), 'milk_to_eef_quat': slice(3, 7), 'milk_pos': slice(7, 10), 'milk_quat': slice(10, 14),
          'joint_pos(+cos,sin)': slice(14, 35), 'joint_vel': slice(35, 42), 'joint_acc': slice(42, 49), 'eef_pos': slice(49, 52),
          'eef_quat(s)': slice(52, 60), 'grip_qpos': slice(60, 62), 'grip_qvel': slice(62, 64)}
def pre_out(Wd, o):
    _, _, _, _, h1, _ = fwd(Wd, o)
    return h1 @ Wd['W2'].T + Wd['b2']
def attribution(d, ls, back=6):
    res = []
    for _, r in ls.iterrows():
        if r.t_rev < 10: continue
        e = int(np.where(d['seed'] == r.seed)[0][0]); o = d['obs'][e]
        t1 = int(r.t_rev) + 1; t0 = t1 - back
        base1 = pre_out(W, o[t1:t1+1])[0]; base0 = pre_out(W, o[t0:t0+1])[0]
        row = dict(seed=int(r.seed), d_a1=base1[1] - base0[1], d_a3=base1[3] - base0[3])
        for g, sl in groups.items():
            oc = o[t1:t1+1].copy(); oc[0, sl] = o[t0, sl]
            p = pre_out(W, oc)[0]
            row[g] = (base1[1] - p[1]) + (base1[3] - p[3])     # how much of the (a1+a3) drop this group accounts for
        res.append(row)
    return pd.DataFrame(res)
at_tr = attribution(tr, ls_tr); at_tg = attribution(tg, ls_tg)
print('TRAIN: mean change of a1,a3 pre-activation over the 6 steps into the arm reversal:', at_tr[['d_a1', 'd_a3']].mean().round(2).to_dict())
print('share of the (a1+a3) drop undone by resetting one obs group to its value 6 steps earlier (mean, median):')
print(pd.DataFrame({'train_mean': at_tr[list(groups)].mean(), 'train_med': at_tr[list(groups)].median(),
                    'target_mean': at_tg[list(groups)].mean(), 'target_med': at_tg[list(groups)].median()}).round(2).to_string())
```