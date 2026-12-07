HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and the eef reaching the lever; the policy's own gripper command oscillates in sign during the opening window (fingers open at ~1.7 mm/step though they could run at 2.5 mm/step even in the target), so a decisive and slightly earlier "open" command restores the margin in both environments.

Confirmed in training: with three consecutive negative gripper commands the fingers open at 0.059 m/s versus 0.021 m/s with two and ≈0 with one, i.e. the sign oscillation of a7 is what makes the opening slow; the target table is contaminated by the stuck episodes (blocked finger, hundreds of samples) and is not informative. A decisive negative a7 through the opening window would thus make the target fingers run at their cap (2.5 mm/step) — faster than the training average — while staying within the states the arm has seen. To decide how much earlier opening is safe, I check the natural variation in training: the distance at which the fingers actually begin to open per episode, and how outcomes relate to it; and I quantify the arm-pathway's reaction to moderately open fingers in the 6.5–12 cm window relative to the natural spread of arm actions there.

```python
# opening onset distance per training episode (first t>10 where finger0 > 0.004 after having closed)
onset = []
for e in range(100):
    g = gq0[e]; closed = np.where(g[:60] < 0.003)[0]
    if len(closed) == 0: onset.append((e, np.nan, np.nan)); continue
    t0 = closed[-1] + 1 if closed[-1] < 59 else np.nan
    onset.append((e, d_all[e, int(t0)] if not np.isnan(t0) else np.nan, t0))
on = pd.DataFrame(onset, columns=['ep', 'd_onset', 't_onset']); on['succ'] = tr['success'].astype(int)
hq_max = fld(otr, 'handle_qpos')[..., 0].max(1); on['t_turn'] = [np.argmax(fld(otr[e], 'handle_qpos')[:, 0] > 1.0) if (fld(otr[e], 'handle_qpos')[:, 0] > 1.0).any() else 500 for e in range(100)]
print(on.describe().round(3))
print('onset distance quantiles', np.nanquantile(on.d_onset, [0.05, 0.25, 0.5, 0.75, 0.95]).round(3))
print('episodes with earliest onset (largest d):'); print(on.sort_values('d_onset', ascending=False).head(8).round(3))
print('corr(d_onset, t_turn) among successes', on[on.succ == 1][['d_onset', 't_turn']].corr().iloc[0, 1].round(2))
# arm sensitivity to moderately open fingers in window 0.065<d<0.12 vs natural spread
m = (d_all > 0.065) & (d_all < 0.12); ob = otr[m]
ob_cf = ob.copy(); ob_cf[:, 60] = 0.015; ob_cf[:, 61] = -0.015; ob_cf[:, 62] = 0.03; ob_cf[:, 63] = -0.03
a_o = policy_act(W, ob); a_c = policy_act(W, ob_cf)
print('window n', len(ob), 'arm |da| mean per joint', np.abs(a_c[:, :7] - a_o[:, :7]).mean(0).round(2), ' natural std per joint', a_o[:, :7].std(0).round(2), ' da7 mean', (a_c[:, 7] - a_o[:, 7]).mean().round(2))
```