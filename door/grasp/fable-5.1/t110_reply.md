HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and eef arrival at the lever; a decisive-open gripper readout (units 136/250) makes the fingers run at cap speed, while a scaled finger perception makes the arm wait for wider real opening — but the perception edit also alters turning-phase arm forces, so its strength must be kept small or dropped.

The edited gripper commands look right (tg5, tg14: a7 ≤ −0.3 at every step from t≈34 on, instead of flipping to +0.4…+0.84), but the perception edit shifts the turning-phase arm commands by |da| 0.45 on the elbow joint, mapping to ~−1.9 mm/step backwards and −1.3 mm/step downwards in eef terms — comparable to the actual lever-pressing motion (−1.2 mm/step), an uncontrolled change in a phase that works fine. So the perception edit must be weak (s≈0.85) or omitted, and the question becomes whether the readout-only edit achieves the margin despite the arm's "go on fingers" coupling. I test this empirically on the recorded episodes: per episode, how decisive the original gripper commands happened to be during the opening window versus the finger opening at arrival (d<0.035) and the outcome; a positive relation (more decisive → wider fingers at arrival, faster handle turn) supports the readout edit.

```python
rows = []
for lab, o, a, succ in [('train', otr, atr, tr['success']), ('target', otg, atg, tg['success'])]:
    for e in range(len(o)):
        d = np.linalg.norm(o[e][:, 10:13], axis=-1); g0 = o[e][:, 60]; hq = o[e][:, 13]
        win = (d > 0.04) & (d <= 0.07) & (np.arange(500) < 100) & (hq < 0.3) & (g0 < 0.036)
        if win.sum() < 3: continue
        tc = np.argmax(d < 0.035) if (d < 0.035).any() else None
        if tc is None: continue
        tturn = np.argmax(hq > 1.0) if (hq > 1.0).any() else 500
        rows.append((lab, e, (a[e][win, 7] < -0.3).mean(), (a[e][win, 7] < 0).mean(), win.sum(), g0[tc], g0[min(tc + 6, 499)], tturn, int(succ[e])))
dd = pd.DataFrame(rows, columns=['env', 'ep', 'decisive', 'openfrac', 'nwin', 'g_tc', 'g_tc6', 't_turn', 'succ'])
for env in ['train', 'target']:
    x_ = dd[dd.env == env]
    print(env, 'n', len(x_), ' corr(decisive, g_tc)', x_[['decisive', 'g_tc']].corr().iloc[0, 1].round(2), ' corr(decisive, g_tc6)', x_[['decisive', 'g_tc6']].corr().iloc[0, 1].round(2), ' corr(decisive, t_turn)', x_[['decisive', 't_turn']].corr().iloc[0, 1].round(2), ' corr(openfrac, g_tc6)', x_[['openfrac', 'g_tc6']].corr().iloc[0, 1].round(2))
    lo = x_[x_.decisive < x_.decisive.median()]; hi = x_[x_.decisive >= x_.decisive.median()]
    print(f'   low-decisive half: mean g_tc {lo.g_tc.mean():.4f} g_tc6 {lo.g_tc6.mean():.4f} t_turn {lo.t_turn.mean():.0f} succ {lo.succ.mean():.2f} | high half: g_tc {hi.g_tc.mean():.4f} g_tc6 {hi.g_tc6.mean():.4f} t_turn {hi.t_turn.mean():.0f} succ {hi.succ.mean():.2f}')
print(dd[dd.env == 'train'].sort_values('t_turn', ascending=False).head(6).round(3))
```