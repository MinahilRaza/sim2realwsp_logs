HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 94 shows the training failures are not caused by along-lever clearance at the crossing. Five of the six failures never turn the handle (maximum angle below 0.1 rad), and their crossing clearance to the tip is a comfortable 4.6-11 mm. What sets them apart is height: at the crossing their door-side fingertip is 17.2-19.7 mm below the lever centreline, whereas every success is above -16.4 mm (median -9.8 mm). Afterwards the finger stays beyond the tip (44-53 mm) instead of moving in behind the lever. So when the hand arrives too low, it cannot slide in over the lever and gets stuck outside the tip. The sixth failure (episode 11) is different: it reaches 0.78 rad with only 1 mm of hook overlap and then loses the handle.

Two conclusions follow. First, along-lever crossing clearance is not the critical margin, so there is no case for reducing the 45 mm shift. Second, hand height at the crossing is a critical margin with a sharp threshold, so I must check what the edit does to it. V4 and V10 both place the hand about 4.5 mm higher than habitual in the approach, which is the safe direction on average, but the spread across door placements matters.

This run computes, for all 100 training episodes at their crossing time, the height shift each variant realises and the resulting fingertip height. I count how many episodes fall below the -17 mm threshold under V4 and V10, compared with 5 of 100 for the unedited policy in training.

```python
rows = []
for i in range(100):
    r = cs.loc[i]
    if not np.isfinite(r.t): continue
    t = int(r.t); o = TR['obs'][i]
    Rw_ = handle_frames(TR, i)
    ts_ = np.arange(max(t - 6, 0), t + 1)                  # the last 0.3 s before the crossing
    Ot = o[ts_]; dl_ = Ot @ L4.T + c4
    out = dict(ep=i, succ=int(TR['success'][i]), t=t, f1z=r.f1z, f1x=r.f1x, yaw=np.arctan2(o[0, 4] - o[0, 1], o[0, 3] - o[0, 0]))
    for nm, (Aq_, gv_) in (('V4', (A_v4, np.zeros(7))), ('V10', (A_v4, g_vec))):
        dpw, ang_ = realised_affine(Aq_, gv_, Ot, dl_)
        loc = np.einsum('tji,tj->ti', Rw_[ts_], dpw) * 1e3      # shift in lever frame (mm)
        out[nm + '_dx'] = loc[-1, 0]; out[nm + '_dy'] = loc[-1, 1]; out[nm + '_dz'] = loc[-1, 2]; out[nm + '_rot'] = np.degrees(ang_[-1])
        out[nm + '_f1z'] = r.f1z + loc[-1, 2]; out[nm + '_clear'] = (r.f1x + loc[-1, 0]) - (-20.0) - r.f1_halfwidth_x
    rows.append(out)
X = pd.DataFrame(rows)
print('height shift at crossing (mm), all 100 episodes:')
print(X[['V4_dz', 'V10_dz', 'V4_dx', 'V10_dx', 'V4_dy', 'V10_dy', 'V4_rot', 'V10_rot']].describe().loc[['mean', 'std', 'min', '5%' if False else '25%', '50%', '75%', 'max']].round(2).to_string())
print('correlation of V4 height shift with door yaw: %.2f | with f1z: %.2f' % (np.corrcoef(X.V4_dz, X.yaw)[0, 1], np.corrcoef(X.V4_dz, X.f1z)[0, 1]))
TH = -17.0
for nm in ('f1z', 'V4_f1z', 'V10_f1z'):
    print('%-8s: episodes with fingertip below %.0f mm at crossing: %d of %d | among training successes: %d | among training failures: %d | min %.1f, 5%% %.1f, median %.1f' % (
        nm, TH, int((X[nm] < TH).sum()), len(X), int(((X[nm] < TH) & (X.succ == 1)).sum()), int(((X[nm] < TH) & (X.succ == 0)).sum()), X[nm].min(), X[nm].quantile(0.05), X[nm].median()))
print('predicted crossing clearance to short tip (-20 mm), successes: V4 min/5%%/median %.1f/%.1f/%.1f | V10 %.1f/%.1f/%.1f' % (
    X.V4_clear[X.succ == 1].min(), X.V4_clear[X.succ == 1].quantile(0.05), X.V4_clear[X.succ == 1].median(), X.V10_clear[X.succ == 1].min(), X.V10_clear[X.succ == 1].quantile(0.05), X.V10_clear[X.succ == 1].median()))
print(X.loc[X.succ == 0, ['ep', 't', 'f1z', 'V4_dz', 'V4_f1z', 'V10_f1z', 'V4_dx', 'V10_dx']].round(1).to_string())
```