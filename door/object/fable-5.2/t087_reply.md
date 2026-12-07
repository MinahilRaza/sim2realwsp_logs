HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 86 refuted my explanation for the turn-phase shortfall: re-weighting the phases (V8) or excluding hold altogether (V9) leaves the realised turn shift essentially unchanged (-36.4 to -37.9 mm against -36.7 to -37.5 mm for V4). So the hold-dominated average is not the cause, and V8/V9 offer no benefit over V4.

The shortfall has a parabolic shape in handle angle (near zero at 0 and at about 1.1 rad, largest near 0.5 rad). That points instead to the shift estimate itself, where the lever geometry is linearised in the handle angle, or to the constant joint matrix being applied to a rotating shift direction. To separate these I will decompose the error by phase: (b) the estimated shift vector alone, compared with the exact -45 mm along the lever; (c) the exact shift pushed through the constant `A_v4`; (d) both together, which is what V4 does. Whichever of (b) or (c) carries the 7-8 mm error tells me where a correction would have to go, and whether it can be expressed as a linear edit at all.

```python
dl_exact = -0.045 * lB
dp_c, ang_c = realised(A_v4, OB, dl_exact)       # exact shift, constant joint matrix
dp_d, ang_d = res['V4']                          # estimated shift, constant joint matrix
rows = []
for pn, mk in phases.items():
    r = dict(phase=pn, n=int(mk.sum()))
    for nm, v in (('(b) est. shift', dlt), ('(c) exact shift via A', dp_c), ('(d) est. shift via A', dp_d)):
        r[nm + ' al'] = (v[mk] * lB[mk]).sum(1).mean() * 1e3
        r[nm + ' n'] = (v[mk] * nB[mk]).sum(1).mean() * 1e3
        r[nm + ' u'] = (v[mk] * uB[mk]).sum(1).mean() * 1e3
    rows.append(r)
print(pd.DataFrame(rows).round(1).to_string())

# how is the estimate built?  show the non-zero entries of L4 and c4
print('c4 (m):', np.round(c4, 4))
for r_ in range(3):
    nz = np.where(np.abs(L4[r_]) > 1e-9)[0]
    print('L4 row', r_, {f'{names[int(i)]}[{int(i)}]': round(float(L4[r_, i]), 4) for i in nz})
# along-lever error of the estimate versus handle angle, with yaw dependence
yaw_ep = np.arctan2(v0[:, 1], v0[:, 0])
turn = (qB >= 0.05) & (qB < 1.13) & (hB < 0.05)
e_al = ((dlt + 0.045 * lB) * lB).sum(1) * 1e3
e_n = ((dlt + 0.045 * lB) * nB).sum(1) * 1e3
for a_, b_ in ((0.05, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.13)):
    mk = turn & (qB >= a_) & (qB < b_)
    print('q %.2f-%.2f  estimate error along lever: mean %+.1f sd %.1f mm | along normal: mean %+.1f sd %.1f mm' % (a_, b_, e_al[mk].mean(), e_al[mk].std(), e_n[mk].mean(), e_n[mk].std()))
```