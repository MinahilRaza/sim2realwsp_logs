HYPOTHESIS: The target gripper actuates ~3.3x slower (finger command integrator step 0.06 instead of 0.2); the policy issues the close command only about 5 steps before the hand reaches grasp height (and the arm reversal is seeded by finger motion and by arriving at the bottom), so the slow fingers arrive about 10 steps late and the lifting hand tips the carton; the release is late for the same reason.

Seeds 1 and 5 explain the target successes: there the close command happened to come while the hand was still 12-15 steps above grasp height (carton 74 mm ahead along the gripper axis instead of about 55 mm), the hand kept descending at about 2.5-3.5 mm/step while the fingers closed, and the reversal came at the bottom just as the fingers reached about 53 mm. So closing during the descent is a regime the policy already handles, and what the target needs is the close command about 10 steps (roughly 25 mm of descent) earlier. Next I will measure how the gripper pre-activation a7 behaves over the last 45 steps before the arm reversal in all training episodes, as a function of steps-to-reversal and of the remaining descent, for fully open and pre-closed states. This tells me whether a7 rises smoothly enough that a readout change can advance the close command by a controlled amount, and how much variation between episodes to expect. A tight, monotonic a7 ramp would support a simple readout shift; a flat plateau followed by a jump would mean I need earlier-switching units instead.

```python
def approach_table(d, ls):
    rows = []
    for _, r in ls.iterrows():
        if r.t_rev < 50: continue
        e = int(np.where(d['seed'] == r.seed)[0][0]); o = d['obs'][e]
        p = pre_out(W, o)
        width = 1000*(o[:, 60] - o[:, 61])
        zbot = o[int(r.t_rev)-2:int(r.t_rev)+3, 51].min()
        for k in range(0, 46):
            t = int(r.t_rev) - k
            rows.append(dict(seed=int(r.seed), k=k, t=t, a7=p[t, 7], width=width[t], rz=1000*o[t, 2], dz=1000*(o[t, 51] - zbot),
                             a1=p[t, 1], a3=p[t, 3], mx=o[0, 7]))
    return pd.DataFrame(rows)
ap_tr = approach_table(tr, ls_tr); ap_tg = approach_table(tg, ls_tg)
def q(x): return pd.Series({'p10': x.quantile(.1), 'p25': x.quantile(.25), 'med': x.median(), 'p75': x.quantile(.75), 'p90': x.quantile(.9)})
print('TRAIN: a7 pre-activation vs steps before arm reversal (all states)')
print(ap_tr.groupby('k').a7.apply(q).unstack().iloc[::2].round(2).to_string())
print('\nTRAIN: height of the hand above its lowest point (mm) vs steps before reversal')
print(ap_tr.groupby('k').dz.apply(q).unstack().iloc[::3].round(1).to_string())
print('\nTRAIN: finger opening (mm) vs steps before reversal')
print(ap_tr.groupby('k').width.apply(q).unstack().iloc[::3].round(1).to_string())
op = ap_tr[ap_tr.width > 79]
print('\nTRAIN, fingers fully open (>79 mm): a7 vs remaining descent dz (mm)')
op = op.assign(dzb=pd.cut(op.dz, [-1, 5, 10, 15, 20, 25, 30, 40, 50, 70, 200]))
print(op.groupby('dzb', observed=True).a7.apply(q).unstack().round(2).to_string())
```