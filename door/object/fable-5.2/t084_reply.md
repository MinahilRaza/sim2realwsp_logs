HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 83 gave me the conventions: `finger_tracks` returns the door-side finger position in the frame that rotates with the lever, and overlap is defined as tip position minus finger x plus the 10.5 mm finger half-width. `loc_tr` and `loc_true4` hold the habitual and the V4-implied true hand locations in that same frame, so their difference is the per-state shift the edit produces.

Now I will compute the overlap per handle-angle bin for the successful training episodes (tip at +25 mm), and the predicted target overlap under V4 (tip at -20 mm, and also -18 and -22 mm to cover my uncertainty about the tip). I also compare with what the recorded target rollouts actually had. The check is: predicted target overlap should stay clearly positive in every bin up to release (1.13 rad) and through the pull, as in training; the recorded target rollouts should show overlap near or below zero in the late turn where they fail. If the predicted late-turn overlap approaches zero in a meaningful fraction of episodes, V4 needs a turn-phase correction.

```python
import pandas as pd
succ_tr = np.where(TR['success'] > 0.5)[0]
qb = [(0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.13), (1.13, 1.6)]

def per_bin(D, eps, shift_fn, tip_mm, tmax=500):
    rows = []
    for i in eps:
        f1, f2, xdir, A_ = finger_tracks(D, i)
        o = D['obs'][i]; q = o[:, 13]; hh_ = o[:, 6]
        sx = shift_fn(i)                       # (500,3) shift of hand in lever frame, metres
        fx = (f1[:, 0] + sx[:, 0]) * 1e3; fy = (f1[:, 1] + sx[:, 1]) * 1e3
        for (a_, b_) in qb:
            mk = (q >= a_) & (q < b_) & (hh_ < 0.05)
            if mk.sum() < 1: continue
            rows.append(dict(ep=i, phase='q %.2f-%.2f' % (a_, b_), ov_mean=tip_mm - fx[mk].mean() + 10.5, ov_min=tip_mm - fx[mk].max() + 10.5, sx=sx[mk, 0].mean() * 1e3, sy=sx[mk, 1].mean() * 1e3, sz=sx[mk, 2].mean() * 1e3))
        mk = (hh_ >= 0.05) & (hh_ < 0.3)
        if mk.sum() >= 1:
            rows.append(dict(ep=i, phase='pull h .05-.3', ov_mean=tip_mm - fx[mk].mean() + 10.5, ov_min=tip_mm - fx[mk].max() + 10.5, sx=sx[mk, 0].mean() * 1e3, sy=sx[mk, 1].mean() * 1e3, sz=sx[mk, 2].mean() * 1e3))
    return pd.DataFrame(rows)

def summ(df, tag):
    g = df.groupby('phase', sort=False)
    out = pd.DataFrame({'n_ep': g.ep.nunique(), 'ov_mean_med': g.ov_mean.median(), 'ov_min_p05': g.ov_min.quantile(0.05), 'ov_min_min': g.ov_min.min(),
                        'frac_ov_min<5': g.ov_min.apply(lambda s: (s < 5).mean()), 'sx': g.sx.mean(), 'sy': g.sy.mean(), 'sz': g.sz.mean()})
    print(tag); print(out.round(1).to_string())

zero = lambda i: np.zeros((500, 3))
shift4 = lambda i: loc_true4[i] - loc_tr[i]
summ(per_bin(TR, succ_tr, zero, 25.0), 'TRAIN recorded (tip +25 mm), successful episodes')
for tip in (-20.0, -18.0, -22.0):
    summ(per_bin(TR, succ_tr, shift4, tip), 'PREDICTED target with V4 (train trajectories mapped), tip %+.0f mm' % tip)
summ(per_bin(TG, range(20), zero, -20.0), 'TARGET recorded, original policy (tip -20 mm), all 20 episodes')
```