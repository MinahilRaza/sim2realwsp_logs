HYPOTHESIS: the slower target gripper removes the thin timing margin between finger opening and eef arrival at the lever, so a half-open finger jams on the lever; the fix is to make the policy open the fingers earlier in the approach via the gripper output pathway.

The class-mean direction separates approach (+8) from pull/done (−9) but the turn phase is intermediate (−4, wide spread) and the open window overlaps with approach, so any linear a7 shift that opens the gripper during the approach will also push a7 positive (close) during turning/pulling. Whether that matters depends on whether closing the fingers during turning hurts: if the handle turns just as fast when the fingers are more closed (and the fingers do close when commanded), a "close during turn/pull" side effect is harmless or even helps holding the door (ep1 target drifted back with open fingers). I'll check this in the training data: finger response to a7 during the turn phase, and the handle turning speed as a function of finger opening; I also check the sign of a7 the original policy outputs during turning/pulling episodes that succeeded versus the ones that stalled.

```python
hq_tr = fld(otr, 'handle_qpos')[..., 0]; hg_tr = fld(otr, 'hinge_qpos')[..., 0]; g_tr = fld(otr, 'gripper_qpos'); gv_tr2 = fld(otr, 'gripper_qvel')
turn = (d_all[:, :-1] <= 0.04) & (hq_tr[:, :-1] > 0.1) & (hq_tr[:, :-1] < 1.4) & (hg_tr[:, :-1] < 0.05)
dh = np.diff(hq_tr, axis=1)[turn]; g0 = g_tr[:, :-1, 0][turn]; g1 = g_tr[:, :-1, 1][turn]; a7t = atr[:, :-1, 7][turn]
dv0 = (gv_tr2[:, 1:, 0] - gv_tr2[:, :-1, 0])[turn]
print('turn phase n', turn.sum())
for lo, hi in [(0, 0.015), (0.015, 0.025), (0.025, 0.032), (0.032, 0.036), (0.036, 0.041)]:
    m = (g0 >= lo) & (g0 < hi)
    print(f'finger0 in [{lo:.3f},{hi:.3f}) n={m.sum():5d} mean dh/step {dh[m].mean():.4f}  mean a7 {a7t[m].mean():+.2f}')
print('finger response during turn: a7>0.3 -> mean dv0', dv0[a7t > 0.3].mean().round(4), ' a7<-0.3 -> ', dv0[a7t < -0.3].mean().round(4))
# fingers positions during turn per episode (mean) vs turning speed per episode
rows = []
for e in range(100):
    m = turn[e]
    if m.sum() > 5: rows.append((e, g_tr[e, :-1, 0][m].mean(), g_tr[e, :-1, 1][m].mean(), np.diff(hq_tr[e])[m].mean(), atr[e, :-1, 7][m].mean(), int(tr['success'][e])))
df = pd.DataFrame(rows, columns=['ep', 'f0', 'f1', 'dh', 'a7', 'succ'])
print(df.sort_values('f0').head(8).round(4)); print(df.sort_values('dh').head(6).round(4))
print('corr(f0, dh)', df[['f0', 'f1', 'dh', 'a7']].corr().round(2))
```