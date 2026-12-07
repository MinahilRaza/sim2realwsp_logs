HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and eef arrival at the lever; the arm pathway advances in proportion to perceived finger opening, so perceiving the fingers as 70% as open (scaled finger inputs) makes the arm wait for wider real opening, and a decisive-open gripper readout (units 136/250) makes the fingers run at cap speed — together the lever is met by fully open fingers.

The combination (perception s=0.7 + readout 0.4) gives the best window behaviour: open commands 0.69→0.94 (train) / 0.67→0.92 (target), decisive 0.43→0.82 / 0.39→0.79, the eef approaches 20% slower while the fingers open, pull becomes a firm hold, far/pre-open approach is almost untouched (|da| ≤ 0.04), and the two edits' opposite tendencies in the turning phase largely cancel (open-frac 0.55→0.62). The remaining uncertainty is the turning-phase arm change of the perception edit (|da| 0.17), so I map it through the data Jacobian to see whether it alters the lever-pressing motion (vertical eef velocity) appreciably; I also print the edited a7 time courses for the failing target episodes and record notes. If the turning-phase eef change is a small fraction of the baseline 1.1 mm/step descent, I will save this combined edit as the candidate.

```python
Wc = make_W(s=0.7, readout=ro)
X_ = otr.reshape(-1, 64); ph = window_masks(X_, 500); a_o = policy_act(W, X_); a_n = policy_act(Wc, X_)
for p in ['turn', 'pull']:
    m = ph[p]
    dcmd = (a_n[m, :7] - a_o[m, :7]).mean(0) * 0.05 * 0.13; base = (a_o[m, :7].mean(0)) * 0.05 * 0.13
    print(f'{p}: extra eef motion per step (mm) from edit {(dcmd @ J * 1000).round(2)}  baseline from mean action {(base @ J * 1000).round(2)}  mean |da| per joint {np.abs(a_n[m, :7] - a_o[m, :7]).mean(0).round(2)}')
# actual turning-phase eef velocity for reference
mm = (d_all[:, :-1] <= 0.04) & (fld(otr, 'handle_qpos')[:, :-1, 0] > 0.1) & (fld(otr, 'handle_qpos')[:, :-1, 0] < 1.4)
print('actual mean Δeef per step during turning (mm):', (np.diff(fld(otr, 'eef_pos'), axis=1)[mm].mean(0) * 1000).round(2))
# time courses under edit C for target ep5, ep14 and train ep0 (a7 orig > new), fingers, d
for lab, Xo, e in [('tg5', otg, 5), ('tg14', otg, 14), ('tr0', otr, 0), ('tr11', otr, 11)]:
    ao = policy_act(W, Xo[e]); an = policy_act(Wc, Xo[e]); d = np.linalg.norm(Xo[e][:, 10:13], axis=-1)
    print(lab, ' '.join(f'{t}:d{d[t]:.3f} g{Xo[e][t,60]:.3f} {ao[t,7]:+.2f}>{an[t,7]:+.2f}' for t in range(28, 64, 3)))
    print('    arm |da| per step mean (t28-64):', np.abs(an[28:64, :7] - ao[28:64, :7]).mean().round(3), ' (t100-200):', np.abs(an[100:200, :7] - ao[100:200, :7]).mean().round(3))
```