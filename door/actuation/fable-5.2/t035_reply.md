HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; handle progress is driven by joint 1, which is saturated and therefore about 30% slower than in training, while the unsaturated joints 0, 2 and 3 deliver only 60% of their training force, so handle progress per unit of joint-1 advance falls, the policy's joint-1 schedule runs out with the handle near 1.09 rad for door rotations at one end of the range, and the handle locks.

No single input channel carries the fast swings of a2: smoothing any one changes its fast variation by less than 0.08 and removing the fast part altogether would raise the mean clipped a2 only from 0.80 to 0.85 at the 1.539 scale. The larger limit is the slow part, which follows the policy's intent: a2 starts low early in the turn (0.3 at handle 0.3-0.5) and rises to 1.4 late, very much as in training. So there is no further oscillation fix worth making for joint 2. My efficiency numbers for episodes 5 and 14 were also contaminated by the long stalled period inside the measurement window (166 steps, with a1 already backing off), so I will redo the fixed-load estimate on the pre-stall window (handle 0.3-0.8), where all episodes are still progressing, and compare three row sets directly: rows 0, 1, 2, 3, 5 at 1.539, rows 0, 1, 2, 3 at 1.539 (dropping the counterproductive row 5), and rows 0, 1, 2, 3 at 1.667. I will also compute the handle angle reached when joint 1 hits 0.75 rad, the point where the schedule starts backing off, as a direct outcome predictor.

```python
WRd = {4: GW, 6: GW}
cand = {'orig': W,
        'F1 rows 0,1,2,3,5 x1.539': make_edit4(loaded(S154, (0, 1, 2, 3, 5)), WRd),
        'F2 rows 0,1,2,3 x1.539': make_edit4(loaded(S154, (0, 1, 2, 3)), WRd),
        'F3 rows 0,1,2,3 x1.667': make_edit4(loaded(S53, (0, 1, 2, 3)), {4: 1 / S53, 6: 1 / S53})}

def eff_window(Wd, e, lo, hi):
    r = tangent_efficiency(Wd, e, lo=lo, hi=hi)
    return r['tan_new'], r['tan_new'] / r['v1_new'], r['tan_rec'], r['n']

rows = []
for e in succ_tg + fail_tg:
    rec = dict(ep=e, outcome='S' if tg['success'][e] else 'F')
    o = tg['obs'][e]
    # handle angle when joint 1 first reaches 0.75 rad (recorded)
    t75 = int(np.argmax(o[:, 15] > 0.75)) if (o[:, 15] > 0.75).any() else -1
    rec['handle_at_q1_0.75'] = o[t75, 13] if t75 >= 0 else np.nan
    for nm, Wd in cand.items():
        ts, ef, trc, nn = eff_window(Wd, e, 0.3, 0.8)
        rec[nm.split()[0] + '_tan'] = ts * 1000; rec[nm.split()[0] + '_eff'] = ef
    rows.append(rec)
df = pd.DataFrame(rows)
for c in ('F1', 'F2', 'F3'):
    df[c + '_gain'] = df[c + '_tan'] / df['orig_tan']
    df[c + '_pred_handle'] = 0.3 + (df['handle_at_q1_0.75'] - 0.3) * df[c + '_gain']
print(df[['ep', 'outcome', 'handle_at_q1_0.75', 'orig_tan', 'orig_eff', 'F1_gain', 'F2_gain', 'F3_gain', 'F1_pred_handle', 'F2_pred_handle', 'F3_pred_handle']].round(3).to_string(index=False))
print('\nmeans by outcome'); print(df.groupby('outcome')[['handle_at_q1_0.75', 'orig_eff', 'F1_gain', 'F2_gain', 'F3_gain', 'F1_pred_handle', 'F2_pred_handle', 'F3_pred_handle']].mean().round(3))
# training reference: handle angle when joint 1 reaches 0.75
ht = [tr['obs'][e, int(np.argmax(tr['obs'][e, :, 15] > 0.75)), 13] for e in succ_tg + fail_tg if (tr['obs'][e, :, 15] > 0.75).any()]
print('training: handle angle when joint 1 reaches 0.75 rad: mean %.2f min %.2f (n=%d)' % (np.mean(ht), np.min(ht), len(ht)))
```