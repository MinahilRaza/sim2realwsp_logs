HYPOTHESIS: The target handle lever is shorter (about 105 mm instead of 150 mm, ending about 20 mm before the handle site) and lower on top, while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 33 stopped on a printing error (an empty selection in the target data, which has no strongly negative handle angles), after printing the training figures for the new yaw estimate. Those show it is accurate where it matters most (maximum error 0.021 rad in the approach, 0.060 rad in the turn), but worse with the door open (up to 0.091 rad) and useless for handle angles pushed far the wrong way (0.31 rad). I will fix the printing and produce the full shift-error table by phase for the four forms (fixed yaw, the two blends, and the yaw-estimate form L4), so I can see whether L4 is the best compromise or whether its yaw correction should be scaled down.

```python
def safe_max(x): return float(np.abs(x).max()) if x.size else float('nan')
for nm, D, psi0 in (('train', TR, psi0_tr), ('target', TG, psi0_tg)):
    O = D['obs']; est = O.reshape(-1, 64) @ dl4 + d04; true = np.repeat(psi0 - PSIBAR, 500)
    q = O[:, :, 13].ravel(); h = O[:, :, 6].ravel(); e = est - true
    print(f'{nm}: yaw-estimate error (rad): rms {np.sqrt((e**2).mean()):.4f}; approach max {safe_max(e[(np.abs(q)<0.05)&(h<0.02)]):.4f}; turn max {safe_max(e[(q>0.1)&(q<1.4)&(h<0.05)]):.4f}; '
          f'pull max {safe_max(e[(h>0.05)&(h<0.3)]):.4f}; hold max {safe_max(e[h>0.3]):.4f} mean {e[h>0.3].mean() if (h>0.3).any() else float("nan"):+.4f}; q<-0.05 max {safe_max(e[q<-0.05]):.4f}')
tabs = {'w=0': err_table_L(*shift_linear_map2(1.0, 0.0)), 'w=0.5': err_table_L(*shift_linear_map2(1.0, 0.5)), 'w=1': err_table_L(*shift_linear_map2(1.0, 1.0)),
        'L4': err_table_L(L4, c4), 'L4 g=0.7': err_table_L(*shift_linear_map4(1.0, 0.7)[:2])}
print('\nshift error (mm) [mean |err|, max |err|, max along-lever, max normal]')
for key in tabs['w=0']:
    print(f'{key[0]:6s} {key[1]:24s} ' + ' | '.join(f'{k}: ' + ' '.join(f'{v:4.1f}' for v in tabs[k][key]) for k in tabs))
# where does L4 err in hold? relation to hinge and yaw
O = TR['obs']; est = (O.reshape(-1, 64) @ dl4 + d04).reshape(100, 500); e = est - (psi0_tr - PSIBAR)[:, None]
h = O[:, :, 6]; q = O[:, :, 13]
for lo, hi in ((0.05, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.41)):
    m = (h >= lo) & (h < hi)
    print(f'hinge [{lo},{hi}): yaw-est error mean {e[m].mean():+.4f} std {e[m].std():.4f}; corr with true yaw dev {np.corrcoef(e[m], np.repeat((psi0_tr-PSIBAR)[:,None],500,1)[m])[0,1]:+.2f}; mean q {q[m].mean():.2f}')
```