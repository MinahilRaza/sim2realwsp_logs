HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; handle progress is driven by joint 1, which is saturated, while the unsaturated joints 0, 2 and 3 deliver only 60% of their training force, so in door rotations that already need the most joint-1 travel the handle has only reached about 1.0 rad when joint 1 arrives at 0.75 rad, where the policy's schedule backs off, and the handle locks near 1.09 rad.

The handle angle reached when joint 1 arrives at 0.75 rad separates the outcomes cleanly: 1.095 or more in all 11 target successes, 1.059 or less in all 7 failures, and 1.10 at the minimum in training. So the failing door rotations fall short by 0.04-0.14 rad of handle angle at that point. In the pre-stall window the target successes actually match training in efficiency (0.209 against 0.212 m/rad), while failures sit at 0.187, about 11% lower, so a gain of that order is what is needed. The fixed-load estimate gives 14-25% for the earlier candidate, 18-28% without row 5, and 20-32% with the 1.667 scale on rows 0-3, which moves every failing episode to 1.105 or above (1.118 or above for the larger scale). The margin for the two worst episodes is thin and the fixed-load assumption is optimistic, so I want to know how large the deficit is against each failing episode's own training rollout. I will compare, per failing episode, the handle angle at fixed joint-1 positions (0.5, 0.6, 0.7) and the pre-stall efficiency between training and target, and see how the three candidates' estimated gains compare with that gap.

```python
def handle_at_q1(D, e, q1v):
    o = D['obs'][e]
    if not (o[:, 15] > q1v).any(): return np.nan
    # first time after contact that q1 exceeds q1v
    hstart = int(np.argmax(np.abs(o[:, 13]) > 0.05))
    idxs = np.where((o[:, 15] > q1v) & (np.arange(500) >= hstart))[0]
    return o[idxs[0], 13] if len(idxs) else np.nan
def train_eff_window(e, lo=0.3, hi=0.8):
    o = tr['obs'][e]; mfit = (o[:, 13] > 0.3) & (o[:, 13] < 1.09) & (o[:, 6] < 0.08)
    X = np.c_[o[mfit, 13], o[mfit, 6], np.ones(mfit.sum())]; c, *_ = np.linalg.lstsq(X, o[mfit, 3:6], rcond=None)
    that = c[0] / np.linalg.norm(c[0]); m = (o[:, 13] > lo) & (o[:, 13] < hi) & (o[:, 6] < 0.1)
    sp = np.mean([that @ geo_jac(o[t, 14:21]) @ o[t, 35:42] for t in np.where(m)[0]])
    return sp, sp / o[m, 36].mean()
rows = []
for e in fail_tg + succ_tg:
    r = dict(ep=e, outcome='S' if tg['success'][e] else 'F')
    for qv in (0.5, 0.6, 0.7):
        r[f'tr_h@q1={qv}'] = handle_at_q1(tr, e, qv); r[f'tg_h@q1={qv}'] = handle_at_q1(tg, e, qv)
    sp, ef = train_eff_window(e); r['tr_eff'] = ef; r['tg_eff'] = df.loc[df.ep == e, 'orig_eff'].values[0]
    r['needed_gain'] = r['tr_eff'] / r['tg_eff']
    r['F2_gain'] = df.loc[df.ep == e, 'F2_gain'].values[0]; r['F3_gain'] = df.loc[df.ep == e, 'F3_gain'].values[0]
    rows.append(r)
d2 = pd.DataFrame(rows)
print(d2.round(3).to_string(index=False))
print('\nmeans by outcome'); print(d2.groupby('outcome').mean(numeric_only=True).round(3).drop(columns=['ep']).T)
# training failures: where do they sit?
print('\ntraining rollouts: handle angle when joint 1 reaches 0.7, successes vs failures (100 eps)')
h7 = np.array([handle_at_q1(tr, e, 0.7) for e in range(100)])
print('  success: n reached', np.isfinite(h7[tr['success'] == 1]).sum(), 'min %.2f, 10th pct %.2f' % (np.nanmin(h7[tr['success'] == 1]), np.nanpercentile(h7[tr['success'] == 1], 10)))
print('  failure:', h7[tr['success'] == 0].round(2))
```