HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the gripper read-out needs to close about 7 steps (3–12) earlier and open about 13 steps (11–16) earlier, and the hidden layer has usable but noisy progress signals for both.

The first strength scan is informative but not good enough. The release feature works in the right direction: with β = 1.5 the median release delay drops from +13.3 to +1.8 steps (10–90% range −5 to +7), but there are outliers (minimum −21), and stronger β produces many premature releases (14 episodes more than 8 steps early at β = 2.5). The approach feature reduces the median grip delay from +7 to +4 and the median opening deficit at lift from 15.5 to about 8 mm, but the 90th percentile stays at 23 mm for every strength, so a subset of episodes is not helped at all. Given the landing tolerance (roughly ±6 steps around the training release point), the release side is close; the grasp side needs a better signal. I will now look at which episodes remain late for the grasp (by carton position, time available, and the feature's time course) and which episodes release far too early, to understand the failure pattern before changing the features.

```python
d0 = RES['orig_T'].set_index('ep'); d1 = RES['a1.0_T'].set_index('ep'); d2 = RES['a2.0_T'].set_index('ep'); db = RES['b1.5_T'].set_index('ep'); db2 = RES['b2.5_T'].set_index('ep')
tab = pd.DataFrame({'x': d0.x, 'wg': d0.wg, 'tc': [tc_tr[e] for e in d0.index], 'tl': [tl_tr[e] for e in d0.index], 't_ct': [REF[e]['t_ct'] for e in d0.index],
                    'gd_orig': d0.grip_delay, 'gd_a1': d1.grip_delay, 'gd_a2': d2.grip_delay, 'def_orig': d0.deficit_lift, 'def_a1': d1.deficit_lift, 'def_a2': d2.deficit_lift,
                    'rel_orig': d0.rel_delay, 'rel_b1.5': db.rel_delay, 'rel_b2.5': db2.rel_delay})
tab['xgrp'] = pd.cut(tab.x, [-1, 0.062, 0.146, 1], labels=['near', 'mid', 'far'])
print(tab.groupby('xgrp', observed=True)[['gd_orig', 'gd_a1', 'gd_a2', 'def_orig', 'def_a1', 'def_a2', 'rel_orig', 'rel_b1.5', 'rel_b2.5']].median().round(1).to_string())
print('\nworst remaining opening deficits at lift with alpha=2:')
print(tab.sort_values('def_a2', ascending=False).head(12).round(2).to_string())
print('\nmost premature releases with beta=1.5:')
print(tab.sort_values('rel_b1.5').head(8).round(2).to_string())

# time course for two of the worst grasp cases: a7 orig, phi_app, opening in training, relz
worst = tab.sort_values('def_a2', ascending=False).index[:3]
for e in worst:
    r = replay_episode(make_edit(alpha=2.0), O_tr, e, REF[e]['wg'], REF[e]['t_rel'], GM_T, REF[e]['t_ct'] - 12)
    print(f'\nep {e}: x={O_tr[e,0,7]:.3f} tc={tc_tr[e]} lift onset={tl_tr[e]} training grip step={REF[e]["t_ct"]} grasp width={REF[e]["wg"]*1000:.1f}')
    print('   t | a7 orig | phi_app | a7 edited(alpha=2, sim) | sim opening | train opening | relz cm | a1 pre')
    for t in range(tl_tr[e] - 26, tl_tr[e] + 8, 2):
        print(f' {t:4d} | {Z_tr[e,t,7]:+5.2f} | {phi_app_tr[e,t]:+5.2f} | {r["a7"][t]:+5.2f} | {r["width"][t]*1000:5.1f} | {finger_width(O_tr[e,t])*1000:5.1f} | {O_tr[e,t,2]*100:5.1f} | {Z_tr[e,t,1]:+5.1f}')
```