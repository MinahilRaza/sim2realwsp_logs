HYPOTHESIS: The target pot is about 20% larger and heavier, with handles 2.8 cm higher and 1.4 cm further out. Starting only about 5.3 cm above the bar, the policy's roughly straight approach reaches bar height about 5 cm inward, so the inner finger lands on the raised rim and the grasp never forms (mainly robot0, often robot1). Separately, the hold height is marginal.

Both idealised gates help in the surrogate. P(no wedge on either arm) rises from 0.62 to 0.72-0.75, and robot1's crossing moves from -4.9 cm to -1 to -2 cm. Robot0 improves less (-5.1 to -3.0/-3.8 cm), so a gate that only removes descent drive is not enough for robot0. In training starts the gates also help (0.84 versus 0.74 base), so they don't hurt the trained task. Before investing in building a gate from units, I need to know how the surrogate's wedge proxy (minimum height above the wall during the crossing) maps to real outcomes in the target. I'll compute that feature from the recorded target trajectories and relate it to whether each arm ever grasped. If low clearance (<2.5 cm) predicts grasp failure much more strongly than the training calibration (0.29), the wedge-avoidance gain matters even more than the surrogate suggests.

```python
for r in (0,1):
    f_tg = traj_features(Otg[:, :80], r, T=80); w_tg = f_tg['wall_minup']
    f_trm = traj_features(Otr[list(tg['seed'])][:, :80], r, T=80); w_trm = f_trm['wall_minup']
    gr_tg = tg['phase_first_step'][:, 2+r] >= 0
    gr_trm = tr['phase_first_step'][list(tg['seed']), 2+r] >= 0
    oc_, first_, _ = approach_metrics(Otg[:, :80], r, thr=0.025)
    print(f'r{r} TARGET  wall_minup(cm):', np.round(100*w_tg,1))
    print(f'r{r} TARGET  cross(cm)     :', np.round(100*oc_,1))
    print(f'r{r} TARGET  grasp ever    :', gr_tg.astype(int))
    print(f'r{r} TRAIN(m) wall_minup   :', np.round(100*w_trm,1))
    lo_ = w_tg < 0.025
    print(f'   target: P(grasp | wall<2.5)={gr_tg[lo_].mean() if lo_.any() else np.nan:.2f} (n={lo_.sum()}), P(grasp | wall>=2.5 or nan)={gr_tg[~lo_].mean() if (~lo_).any() else np.nan:.2f} (n={(~lo_).sum()})')
    # all 100 training
    f_all = traj_features(Otr[:, :80], r, T=80); w_all = f_all['wall_minup']; g_all = tr['phase_first_step'][:, 2+r] >= 0
    print(f'   train100: P(grasp | wall<2.5)={g_all[w_all<0.025].mean():.2f} (n={(w_all<0.025).sum()}), else {g_all[~(w_all<0.025)].mean():.2f}')
```