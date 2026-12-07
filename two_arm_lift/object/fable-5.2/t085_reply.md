HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold.

The re-score reproduces the notes and explains `best_2`. In the predictor, target clean touchdowns go from 0.24 / 0.46 (both 0.12) with the original to 0.84 / 0.74 (both 0.59) with `best_1` and 0.86 / 0.75 (both 0.65) with `best_2`. Training stays at 0.75 / 0.88 (both 0.65) against 0.71 / 0.89 (both 0.66) originally. `best_2` gives robot1 a smaller delay (rise 5 mm instead of 16 mm, touchdown at step 22 instead of 27) for the same clean share, so it is the gentler edit and I keep it; the differences between the two are within noise for n=100. The weaker `g_final` pair is worse on target (both 0.50), so it stays discarded. The yaw split failed because `yaw0tr` is the raw yaw near ±180°, so I will redo it with the relative yaw. I will also look at where the remaining unclean touchdowns land relative to the handle, to see whether the residual 14% (r0) and 25% (r1) share a common cause that a further principled edit could address.

```python
import numpy as np
print('yr_tr', np.shape(yr_tr), 'range', float(np.min(yr_tr)), float(np.max(yr_tr)), '| yr_tg', np.shape(yr_tg), '| yaw_rel' , type(yaw_rel).__name__)
yy = np.asarray(yr_tr).astype(float)
bins_y = [(-61, -40), (-40, -20), (-20, 0), (0, 20), (20, 40), (40, 61)]
def ysplit(res, env):
    c0_, c1_ = res[env]['clean']
    parts = []
    for lo_y, hi_y in bins_y:
        m_y = (yy >= lo_y) & (yy < hi_y)
        parts.append('[%+d,%+d) n=%2d r0 %.2f r1 %.2f' % (lo_y, hi_y, m_y.sum(), c0_[m_y].mean() if m_y.any() else np.nan, c1_[m_y].mean() if m_y.any() else np.nan))
    return ' | '.join(parts)
for nm_ in ['orig', 'best_1 (3.03/1.97)', 'best_2 (3.03/1.41)']:
    print(f'{nm_:20s} TARGET {ysplit(CMP[nm_], "TARGET")}')
    print(f'{nm_:20s} TRAIN  {ysplit(CMP[nm_], "TRAIN")}')
# where do unclean touchdowns land (best_2, target)?
R2 = CMP['best_2 (3.03/1.41)']
for env_, b_ in (('TARGET', 0.084), ('TRAIN', 0.07)):
    P_ = R2[env_]['P']
    for r in (0, 1):
        td_ = R2[env_]['td'][r]; cl_ = R2[env_]['clean'][r]
        g_ = P_[np.arange(len(P_)), np.maximum(td_['t'], 0)]
        gl_ = g2h_local(g_, r) * (np.array([1, 1, 1]) if r == 0 else np.array([-1, -1, 1])) * 1000
        for lab_, m_ in (('clean', cl_), ('unclean', ~cl_)):
            if m_.sum() == 0: continue
            print(f'{env_} r{r} {lab_:8s} n={m_.sum():3d}: g2h_local at touch median {np.round(np.median(gl_[m_], 0), 1)} p10 {np.round(np.percentile(gl_[m_], 10, 0), 1)} p90 {np.round(np.percentile(gl_[m_], 90, 0), 1)} | sd mm median {np.median(td_["sd"][m_]) * 1000:.1f} | straddle {td_["straddle"][m_].mean():.2f} | t med {np.median(td_["t"][m_]):.0f} | yaw med {np.median(yy[m_]):+.0f} (p10 {np.percentile(yy[m_], 10):+.0f}, p90 {np.percentile(yy[m_], 90):+.0f})')
print(_insp.getsource(touchdown)[:1800])
```