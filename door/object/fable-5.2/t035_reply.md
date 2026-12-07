HYPOTHESIS: The target handle lever is shorter (about 105 mm instead of 150 mm, ending about 20 mm before the handle site) and lower on top, while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 34 printed the yaw-estimate quality for both data sets and then failed, because the table helper was defined after the line that crashed in the previous run and so never existed. The estimate figures are consistent across environments: maximum error about 0.02 rad in the approach, 0.06 rad in the turn, and 0.08-0.09 rad with the door opening or open. I will define the helper and print the shift-error table for all forms, plus how the yaw-estimate error with the door open depends on hinge angle and on the true yaw, to decide whether to reduce the yaw correction's gain.

```python
def err_table_L(L, c0):
    out = {}
    for nm, D, lev, nn_ in (('train', TR, lev_tr, n_tr), ('target', TG, lev_tg, n_tg)):
        O = D['obs']; n_ep = O.shape[0]
        err = (O.reshape(-1, 64) @ L.T + c0).reshape(n_ep, 500, 3) + 0.045 * lev
        q = O[:, :, 13]; h = O[:, :, 6]
        e_abs = np.linalg.norm(err, axis=-1) * 1000; e_lev = (err * lev).sum(-1) * 1000; e_n = (err * nn_).sum(-1) * 1000
        for pn, m in (('approach |q|<0.1,h<0.05', (np.abs(q) < 0.1) & (h < 0.05)), ('turn 0.1<q<1.4,h<0.05', (q > 0.1) & (q < 1.4) & (h < 0.05)), ('pull 0.05<h<0.3', (h > 0.05) & (h < 0.3)), ('hold h>0.3', h > 0.3), ('q<-0.1', q < -0.1)):
            out[(nm, pn)] = (e_abs[m].mean(), e_abs[m].max(), np.abs(e_lev[m]).max(), np.abs(e_n[m]).max()) if m.sum() else (np.nan,) * 4
    return out
tabs = {'w=0': err_table_L(*shift_linear_map2(1.0, 0.0)), 'w=0.5': err_table_L(*shift_linear_map2(1.0, 0.5)), 'w=1': err_table_L(*shift_linear_map2(1.0, 1.0)),
        'L4': err_table_L(L4, c4), 'L4 g=0.7': err_table_L(*shift_linear_map4(1.0, 0.7)[:2])}
print('shift error (mm) [mean |err|, max |err|, max along-lever, max normal]')
for key in tabs['w=0']:
    print(f'{key[0]:6s} {key[1]:24s} ' + ' | '.join(f'{k}: ' + ' '.join(f'{v:4.1f}' for v in tabs[k][key]) for k in tabs))
O = TR['obs']; est = (O.reshape(-1, 64) @ dl4 + d04).reshape(100, 500); e = est - (psi0_tr - PSIBAR)[:, None]
h = O[:, :, 6]; q = O[:, :, 13]; yd = np.repeat((psi0_tr - PSIBAR)[:, None], 500, 1)
for lo, hi in ((0.05, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.41)):
    m = (h >= lo) & (h < hi)
    print(f'hinge [{lo},{hi}): yaw-est error mean {e[m].mean():+.4f} std {e[m].std():.4f}; slope of error vs true yaw dev {np.polyfit(yd[m], e[m], 1)[0]:+.2f}; mean q {q[m].mean():.2f}')
```