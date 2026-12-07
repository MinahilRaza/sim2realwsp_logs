HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); adding gripper weight on the close vote (approach) and on units 2 and 76 (carry progress) should restore the training timing of grip and release in the target environment.

The release results are encouraging. On training trajectories with the target gripper model, the original weights release a median 13.3 steps after the training release point (none within ±6 steps); with β = 1.5 the median is +1.6 (68 of 84 within ±6, 2 more than 8 steps early, 4 more than 8 late), and with β = 2.0 it is −1.0 (66 of 84 within ±6, 8 more than 8 early); stronger values produce many premature releases. On the real target carries, β = 1.5–2.0 moves the predicted release to x 0.0–0.09, y 0.06–0.17, which is the training release region, including the two recorded failures (seeds 4 and 17 would release at about (0.03, 0.09) and (0.015, 0.09) instead of x = −0.16 and −0.14). One row (seed 13) is an artefact of my check firing before the command had wound up past the hold level, and my crude landing estimate is unreliable for late releases, so I will fix the check and score position directly. Next I will compute, for each training trajectory and each real target carry, the carton position at the predicted release and whether it lies in the region from which training releases land inside the compartment, plus the grip level during the hold, for β between 1.5 and 2.25, to pick the strength.

```python
# empirical 'good release region': training releases (fast gripper) that ended in success: carton position at reference release step
relpos = np.array([O_tr[e, r0['t_rel'], 7:9] for e, r0 in REF.items()])
relvel = np.array([(O_tr[e, r0['t_rel'], 7:9] - O_tr[e, r0['t_rel'] - 4, 7:9]) / 4 for e, r0 in REF.items()])
print('training release position percentiles (5,25,50,75,95): x', np.percentile(relpos[:, 0], [5, 25, 50, 75, 95]).round(3), ' y', np.percentile(relpos[:, 1], [5, 25, 50, 75, 95]).round(3))
XLO, XHI = np.percentile(relpos[:, 0], [2.5, 97.5]); YLO, YHI = np.percentile(relpos[:, 1], [2.5, 97.5])
print(f'region used as "training-like release": x in [{XLO:.3f},{XHI:.3f}], y in [{YLO:.3f},{YHI:.3f}]')

def replay_release_pos(Wd, gm):
    rows = []
    for e, r0 in REF.items():
        r = replay_episode(Wd, O_tr, e, r0['wg'], r0['t_rel'], gm, r0['t_ct'] - 12)
        d = r['release']
        if d is None: rows.append(dict(ep=e, d=np.nan, x=np.nan, y=np.nan)); continue
        if d <= 0:
            p = O_tr[e, int(r0['t_rel'] + d), 7:9]
        else:   # later than the training release: extrapolate along the carry velocity (crude)
            v = (O_tr[e, r0['t_rel'], 7:9] - O_tr[e, r0['t_rel'] - 4, 7:9]) / 4
            p = O_tr[e, r0['t_rel'], 7:9] + d * v
        rows.append(dict(ep=e, d=d, x=p[0], y=p[1]))
    return pd.DataFrame(rows)

def region_share(d):
    return ((d.x >= XLO) & (d.x <= XHI) & (d.y >= YLO) & (d.y <= YHI)).mean()

print('\nTRAINING trajectories + TARGET gripper: release position statistics')
for name, Wd in [('orig', W)] + [(f'a=0.75 b={be}', vote_edit2(alpha=0.75, beta=be)) for be in [1.5, 1.75, 2.0, 2.25]]:
    d = replay_release_pos(Wd, GM_T)
    print(f' {name:16s}: release delay med {d.d.median():+5.1f}; carton at release x {d.x.mean():+.3f}+-{d.x.std():.3f}, y {d.y.mean():+.3f}+-{d.y.std():.3f}; share in training-like release region {region_share(d):.2f}; before bin border (y<0.0): {(d.y < 0.0).mean():.2f}; past x<-0.03: {(d.x < -0.03).mean():.2f}')

def target_release_eval(Wd):
    rows = []
    for j in np.where(gl)[0]:
        g = tg['phase_first_step'][j, 1]
        ca = 0.0
        for t in range(0, g + 3):
            ca = np.clip(ca + S_T * np.sign(A_tg[j, t, 7]), -1, 1)
        pst_rec = sim_integrator(A_tg[j, :, 7], S_T); held0 = finger_width(O_tg[j, to_tg[j]]) / 2
        k = np.where(pst_rec[to_tg[j]:] > held0)[0]; rel_rec = to_tg[j] + k[0]
        rel = -1; armed = False; negs = 0; n = 0
        for t in range(g + 3, rel_rec + 1):
            z = policy_forward(Wd, O_tg[j, t][None])[5][0, 7]
            ca = np.clip(ca + S_T * np.sign(z), -1, 1)
            ca_hold = 1 - (finger_width(O_tg[j, t]) / 2) / 0.02
            if ca > ca_hold + 0.3: armed = True          # grip established (about 6 N); only then can a release be counted
            if armed and ca < ca_hold: rel = t; break
        if rel < 0: rel = rel_rec
        c = O_tg[j, rel, 7:10]
        rows.append(dict(seed=int(seeds_t[j]), rel_rec=rel_rec, rel_new=rel, lead=rel_rec - rel, x=c[0], y=c[1], z=c[2],
                         in_region=bool(XLO <= c[0] <= XHI and YLO <= c[1] <= YHI), succ_rec=bool(tg['success'][j])))
    return pd.DataFrame(rows)
print('\nREAL TARGET carries: carton position at predicted release')
for name, Wd in [('orig', W)] + [(f'a=0.75 b={be}', vote_edit2(alpha=0.75, beta=be)) for be in [1.5, 1.75, 2.0, 2.25]]:
    d = target_release_eval(Wd)
    print(f' {name:16s}: lead vs recorded release {d.lead.values}; x {np.round(d.x.values, 3)}; y {np.round(d.y.values, 3)}; in training-like region {int(d.in_region.sum())}/10')
```