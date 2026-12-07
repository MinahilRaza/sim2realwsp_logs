HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, catches only its end, and slides off before the latch releases.

Run 20 was not a useful measurement. Solving for a 3D "attractor" from mean commands is ill-posed in the contact phases, because the commands along the door normal and vertical are pushes against the handle and door rather than position servoing; it produced nonsense such as shifts of hundreds of millimetres. A constant inverse Jacobian is also too crude (60% variability, 10-14 mm position error for a 45 mm move), so the "virtual joints" variant is not trustworthy. I will keep the one-dimensional along-lever attractor (the hand is free to slide along the lever) and the command residual as offline criteria. Before choosing the strength, I want the empirical dose-response from the target data itself: across the 20 target episodes, how does the hand's along-lever position during the turn relate to how far the handle got and whether the door opened? If the two successes and the near-misses are the episodes where the hand happened to sit farthest inboard, that both confirms the mechanism and tells me how large a shift is needed.

```python
def turn_stats(D, GAPS, n):
    rows = []
    for i in range(n):
        o = D['obs'][i]; loc = eef_local(D, i); q = o[:, 13]
        tmax = int(np.argmax(q[:260]))                      # first push
        m = (q > 0.2) & (q < 0.6) & (np.arange(500) < tmax)
        m2 = (q > 0.6) & (q < 0.9) & (np.arange(500) < tmax)
        rows.append(dict(ep=i, succ=int(D['success'][i]), qmax_first=q[:260].max(), hinge_end=o[-1, 6],
                         x_02_06=loc[m, 0].mean() * 1000 if m.any() else np.nan, y_02_06=loc[m, 1].mean() * 1000 if m.any() else np.nan,
                         z_02_06=loc[m, 2].mean() * 1000 if m.any() else np.nan,
                         x_06_09=loc[m2, 0].mean() * 1000 if m2.any() else np.nan, y_06_09=loc[m2, 1].mean() * 1000 if m2.any() else np.nan,
                         fgap_06_09=(o[m2, 60] - o[m2, 61]).mean() * 1000 if m2.any() else np.nan))
    return pd.DataFrame(rows)
st_tg = turn_stats(TG, GAP_TG, 20); st_tr = turn_stats(TR, GAP_TR, 100)
print('TARGET (eef position in handle frame, mm; x along lever from site, tip of short lever at x=-20, nominal tip +25)')
print(st_tg.round(2).sort_values('qmax_first').to_string(index=False))
print('\nTRAIN summary by success:')
print(st_tr.groupby('succ')[['qmax_first', 'x_02_06', 'y_02_06', 'z_02_06', 'x_06_09', 'y_06_09', 'fgap_06_09']].agg(['mean', 'std', 'min', 'max']).round(1).T)
print('\ncorrelation in target between x_06_09 and qmax_first:', np.corrcoef(st_tg.x_06_09.fillna(st_tg.x_06_09.mean()), st_tg.qmax_first)[0, 1])
print('correlation in target between y_06_09 and qmax_first:', np.corrcoef(st_tg.y_06_09.fillna(st_tg.y_06_09.mean()), st_tg.qmax_first)[0, 1])
```