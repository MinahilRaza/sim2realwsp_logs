HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release is late for the same reason.

The replay comparison is informative. A constant offset of +0.6 on the closing drive gives a slow-gripper opening trajectory close to the recorded training coordination (15, 10, 5, 0 steps before reversal: 70, 65, 60, 52 mm against 73, 70, 60, 48 mm in training; first contact at 60 mm a median 5.5 steps before reversal against 6), with 80% of states within 10 mm at the reversal; +1.0 reaches grasp width in 89% but closes much too early (60 mm a median 16 steps before reversal). Weakening the width feedback is worse in every variant, because the regulator's throttling is what keeps early closing in check. So the grasp side of the fix is "keep the regulator, lower its set point by a moderate amount in the approach", with the exact strength still to choose between 0.6 and 0.8. Before fixing that, I need the release facts in the same detail, since an offset on the gripper output also acts there. I will measure, in both datasets, where the carton is when the open command is issued, how long the fingers take to let go, how far the hand travels meanwhile, and where the carton lands relative to the compartment edges.

```python
XLO, XHI, YLO, YHI = -0.095, 0.10, 0.035, 0.28
rows = []
for nm, dd, ls in [('train', D['tr'], ls_tr), ('target', D['tg'], ls_tg)]:
    for _, r in ls.iterrows():
        e = int(r.ep); o = dd['obs'][e]; w = dd['width'][e]; pre = dd['PRE'][e]; g = dd['ph'][e, :, 1]
        if r.t_rev < 0 or r.t_open < 0 or not g.any(): continue
        to = int(r.t_open)
        if not g[max(to-6, 0):to+1].any(): continue          # carton must be held just before the open command
        wh = np.median(w[to-5:to+1])
        rel = np.where(w[to:to+60] > wh + 3)[0]
        t_rel = to + int(rel[0]) if len(rel) else -1
        gl = np.where(~g[to:])[0]; t_gone = to + int(gl[0]) if len(gl) else -1
        hv = 1000*np.linalg.norm(o[to+1, 49:52] - o[to-4, 49:52])/5
        rows.append(dict(env=nm, seed=int(r.seed), succ=r.succ, t_open=to, lag_w=t_rel - to, lag_g=t_gone - to, hand_mm_step=hv,
                         mx_open=o[to, 7], my_open=o[to, 8], mz_open=o[to, 9], mx_rel=o[t_rel, 7] if t_rel > 0 else np.nan, my_rel=o[t_rel, 8] if t_rel > 0 else np.nan, mz_rel=o[t_rel, 9] if t_rel > 0 else np.nan,
                         mx_end=o[-1, 7], my_end=o[-1, 8], mz_end=o[-1, 9], a7_m12=pre[to-12, 7], a7_m8=pre[to-8, 7], a7_m4=pre[to-4, 7], hold=to - int(r.t_rev)))
R = pd.DataFrame(rows)
for nm in ['train', 'target']:
    r = R[R.env == nm]
    print(f'\n{nm}: n={len(r)}; lag open-cmd -> opening grows 3 mm: median {r.lag_w.median():.0f} (p10 {r.lag_w.quantile(.1):.0f}, p90 {r.lag_w.quantile(.9):.0f}); hand speed at open cmd {r.hand_mm_step.median():.1f} mm/step; hold time {r.hold.median():.0f} steps')
    print('  carton at open cmd  x: %s  y: %s  z: %s' % (r.mx_open.quantile([.1, .5, .9]).round(3).tolist(), r.my_open.quantile([.1, .5, .9]).round(3).tolist(), r.mz_open.quantile([.1, .5, .9]).round(3).tolist()))
    print('  carton at release   x: %s  y: %s  z: %s' % (r.mx_rel.quantile([.1, .5, .9]).round(3).tolist(), r.my_rel.quantile([.1, .5, .9]).round(3).tolist(), r.mz_rel.quantile([.1, .5, .9]).round(3).tolist()))
    print('  carton at the end   x: %s  y: %s' % (r.mx_end.quantile([.1, .5, .9]).round(3).tolist(), r.my_end.quantile([.1, .5, .9]).round(3).tolist()))
    print('  a7 pre-activation 12/8/4 steps before open cmd (median):', r.a7_m12.median().round(2), r.a7_m8.median().round(2), r.a7_m4.median().round(2))
print('\nTARGET rows:'); print(R[R.env == 'target'].round(3).to_string())
print('compartment: x in [%.3f, %.3f], y in [%.3f, %.3f]' % (XLO, XHI, YLO, YHI))
```