HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the gripper read-out must lead by about 16 steps at the grasp and 14 at the release, but the lead signals must be consistent across carton positions, which the first unit votes are not.

The combined test exposes a serious flaw: the release vote with β = 2.8 closes the fingers far too early on real target approaches for far cartons (seed 1: fingers at the carton width 39 steps before the lift, opening 12 mm while the hand is still above the carton). Its level in the far-carton approach is much lower than the average approach level I used to zero it, so a large β turns that heterogeneity into a closing drive. The close vote alone is better (α = 0.75: median reach at lift onset −1, margin to the carton while the hand is high at least 5.2 mm) but also has episodes reaching the carton width 30+ steps early. So rule-selected units must also be consistent across near, middle and far cartons, in both environments. I will inspect how the two votes behave along the approach in the real target rollouts, per carton position, and print the per-episode result for the close vote alone, so I can tighten the selection rule (require the same resting level in the approach for all carton positions) instead of guessing.

```python
vC_tr = vote(H1_tr, U_C, S_C); vR_tr = vote(H1_tr, U_R, S_R)
vC_tg = vote(H1_tg, U_C, S_C); vR_tg = vote(H1_tg, U_R, S_R)

offs_l = np.array([-45, -35, -28, -22, -18, -14, -10, -6, -2, 2])
def prof_tg(vals, js, offs):
    out = []
    for j in js:
        out.append([vals[j, tl_tg[j] + k] if 0 <= tl_tg[j] + k < 500 else np.nan for k in offs])
    return np.nanmean(np.array(out), 0)
xg_tg = np.array([O_tg[j, 0, 7] for j in range(20)])
G_tg = {'near/mid x<0.1': [j for j in range(20) if xg_tg[j] < 0.10 and tl_tg[j] > 0], 'mid 0.1-0.146': [j for j in range(20) if 0.10 <= xg_tg[j] < 0.146 and tl_tg[j] > 0], 'far >0.146': [j for j in range(20) if xg_tg[j] >= 0.146 and tl_tg[j] > 0]}
print('TARGET rollouts, offsets relative to lift onset:', offs_l)
for nm, js in G_tg.items():
    print(f' {nm:16s} n={len(js)} close vote  :', np.round(prof_tg(vC_tg, js, offs_l), 2))
    print(f' {"":16s}      release vote:', np.round(prof_tg(vR_tg, js, offs_l), 2))
    print(f' {"":16s}      a7 orig     :', np.round(prof_tg(Z_tg[:, :, 7], js, offs_l), 2))
    print(f' {"":16s}      relz cm     :', np.round(prof_tg(O_tg[:, :, 2] * 100, js, offs_l), 1))
    print(f' {"":16s}      |rel y| cm  :', np.round(prof_tg(np.abs(O_tg[:, :, 1]) * 100, js, offs_l), 2))
    print(f' {"":16s}      rel x cm    :', np.round(prof_tg(O_tg[:, :, 0] * 100, js, offs_l), 2))
print('\nTRAIN rollouts (same offsets, relative to lift onset):')
for nm, eps in grp.items():
    print(f' {nm:5s} close vote  :', np.round(prof(vC_tr, eps, tl_tr, offs_l), 2))
    print(f' {"":5s} release vote:', np.round(prof(vR_tr, eps, tl_tr, offs_l), 2))
    print(f' {"":5s} |rel y| cm  :', np.round(prof(np.abs(O_tr[:, :, 1]) * 100, eps, tl_tr, offs_l), 2))

n = TG[(0.75, 0.0)]; o = target_grasp_eval(W)
print('\nclose vote alone a=0.75, per target episode:')
print(pd.DataFrame({'seed': o.seed, 'x': o.x.round(3), 'wg': o.wg.round(1), 'lift': o.tl, 'orig_w_lift': o.w_sim_lift.round(1), 'new_w_lift': n.w_sim_lift.round(1),
                    'orig_reach': o.reach_rel_lift, 'new_reach': n.reach_rel_lift, 'relz_at_reach': n.relz_at_reach.round(1), 'new_min_high': n.min_high.round(1)}).to_string())
```