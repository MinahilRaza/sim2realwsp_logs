HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge); a second effect may be that the changed finger motion also perturbs the arm's alignment in the approach.

The seed 10 trace is not what the opening-only story predicts. In the target run the fingers pass the carton width (56.6 mm) one step after the reversal, the same timing as in training, yet they close on nothing and continue down to 11 mm. The difference is lateral: the carton centre is 30 mm off in the gripper x axis at the firm close in the target run against 12 mm in training, and the hand was already about 1 cm off in x ten steps earlier, with the carton being nudged (tilt up to 5 degrees) during the descent. The elbow action a3 visibly follows the gripper dither in both runs, so the slower finger motion may be feeding through to the arm path. I need to know whether this lateral misalignment is a general second failure mechanism or peculiar to seed 10. For all 20 matched pairs I will compare the carton position in the gripper frame at the reversal and the hand position difference between target and training during the approach, and relate both to grasp outcome.

```python
rows = []
for e, s_ in enumerate(tgD['seed']):
    s_ = int(s_); trv = int(ls_all[(False, s_)]); etr = int(np.where(trD['seed'] == s_)[0][0]); trv_tr = ls_all.get((True, s_), None)
    o = tgD['obs'][e]; ot = trD['obs'][etr]
    d = dict(seed=s_, succ=int(succ_tg[e]), grasp=int(pfs_tg[e, 1]), trev=trv, trev_tr=trv_tr, lead=int(tabA.lead[e]),
             m2e_x=o[trv+1, 0]*1000, m2e_y=o[trv+1, 1]*1000, m2e_z=o[trv+1, 2]*1000)
    if trv_tr is not None:
        d.update(tr_m2e_x=ot[trv_tr+1, 0]*1000, tr_m2e_y=ot[trv_tr+1, 1]*1000, tr_m2e_z=ot[trv_tr+1, 2]*1000)
    for t in [20, 35, 50]:
        d['dEEF_t%d' % t] = np.linalg.norm(o[t, 49:52] - ot[t, 49:52])*1000
    tt = min(trv, trv_tr if trv_tr is not None else trv) - 8
    d['dEEFxy_k8'] = np.linalg.norm(o[tt, 49:51] - ot[tt, 49:51])*1000
    d['dmilk_k0'] = np.linalg.norm(o[trv, 7:9] - o[1, 7:9])*1000      # carton displaced before reversal (target)
    d['tr_dmilk_k0'] = np.linalg.norm(ot[trv_tr, 7:9] - ot[1, 7:9])*1000 if trv_tr is not None else np.nan
    q = o[:, 10:14]; tilt = np.degrees(np.arccos(np.clip(1 - 2*(q[:, 0]**2 + q[:, 1]**2), -1, 1))); d['tilt_pre'] = tilt[trv-10:trv+1].max()
    qt = ot[:, 10:14]; tiltt = np.degrees(np.arccos(np.clip(1 - 2*(qt[:, 0]**2 + qt[:, 1]**2), -1, 1))); d['tr_tilt_pre'] = tiltt[trv_tr-10:trv_tr+1].max() if trv_tr is not None else np.nan
    rows.append(d)
tabB = pd.DataFrame(rows)
print(tabB.round(1).to_string())
# training distribution of the lateral offsets at reversal, by success of the grasp
mx = np.array([trD['obs'][e, trev_v[i]+1, 0]*1000 for i, e in enumerate(eps_v)]); my = np.array([trD['obs'][e, trev_v[i]+1, 1]*1000 for i, e in enumerate(eps_v)]); mz = np.array([trD['obs'][e, trev_v[i]+1, 2]*1000 for i, e in enumerate(eps_v)])
print('TRAIN (n=%d) carton centre in gripper frame at reversal: x med %.0f [p10 %.0f, p90 %.0f]; y med %.0f [%.0f, %.0f]; z med %.0f [%.0f, %.0f]' % (len(eps_v), np.median(mx), *np.quantile(mx, [.1, .9]), np.median(my), *np.quantile(my, [.1, .9]), np.median(mz), *np.quantile(mz, [.1, .9])))
```