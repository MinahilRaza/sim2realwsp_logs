HYPOTHESIS: In the target environment robot0's gripper closes at half speed, so robot0's fingers are still travelling when the lift begins; robot0's arm reads the weaker finger-velocity signal as "nearly done" and lifts early, and robot1, which clamps on time, lifts on its own schedule, so handle0 is gripped too high or missed and the pot tilts.

Run 51 was only partly useful because my finger-stop detector fires several steps after the real clamp, so hand rise at that moment is already large in training too (median 13 mm). One number is informative: at closure the handle sits 11 to 15 mm below robot0's grip site in the target-only failures 56, 73 and 79, and 62 mm below in seed 53, while training grasps had the handle between about -9 and +20 mm. So robot0's hand ends up too high relative to handle0 at closure. Two things can cause that: robot0's hand rising early, and robot1 raising handle1 first, which pivots the pot and lowers handle0. To separate them I need to know whether robot1's lift is tied to robot0's clamp or to its own. Training has natural variation in which arm clamps first, so I will regress robot1's rise time on both first-grasp times across training episodes and compare with the target. A slope near 1 on robot0's grasp time means robot1 waits for robot0 through state it observes; a slope near 0 means it is self-timed and would lift alone in the target even with my edit.

```python
def rise_onset(z, t_ref, thr=0.004, look=12):
    lo = max(t_ref - look, 0); hi = min(t_ref + 6, 499)
    tm = lo + int(np.argmin(z[lo:hi + 1])); zmin = z[tm]
    for t in range(tm, 497):
        if z[t] > zmin + thr and z[t + 1] > zmin + thr and z[t + 2] > zmin + thr: return t
    return -1
def timing(O_, pfs, tilt_, ph_):
    rows = []
    for e in range(O_.shape[0]):
        g0f, g1f = int(pfs[e, 2]), int(pfs[e, 3])
        if g0f < 0 or g1f < 0 or max(g0f, g1f) > 200: rows.append(None); continue
        r0 = rise_onset(O_[e, :, 56], g0f); r1 = rise_onset(O_[e, :, 106], g1f)
        # pot handle heights at the first grasp0 step relative to start
        rows.append(dict(e=e, g0f=g0f, g1f=g1f, d=g0f - g1f, r0=r0, r1=r1, r1_m_g1=r1 - g1f, r1_m_g0=r1 - g0f, r0_m_g0=r0 - g0f, tilt_g0=tilt_[e, g0f],
                         h1up=1000 * (O_[e, g0f, 12] - O_[e, 0, 12]), h0up=1000 * (O_[e, g0f, 9] - O_[e, 0, 9])))
    return rows
tm_tr = pd.DataFrame([r_ for r_ in timing(obs_tr, tr['phase_first_step'], tilt_tr, ph_tr) if r_]); tm_tr['succ'] = tr['success'][tm_tr.e.values].astype(int)
tm_tg = pd.DataFrame([r_ for r_ in timing(obs_tg, tg['phase_first_step'], tilt_tg, ph_tg) if r_]); tm_tg['succ'] = tg['success'][tm_tg.e.values].astype(int); tm_tg['seed'] = seeds_tg[tm_tg.e.values]
ok = (tm_tr.r0 >= 0) & (tm_tr.r1 >= 0)
T_ = tm_tr[ok]
print('train n=%d: median g0f %.0f g1f %.0f | d=g0f-g1f pct10/50/90: %s' % (len(T_), T_.g0f.median(), T_.g1f.median(), np.percentile(T_.d, [10, 50, 90])))
print('  r1 rise - g1f: median %.0f (10-90: %s) | r1 rise - g0f: median %.0f (%s) | r0 rise - g0f: median %.0f (%s)' % (T_.r1_m_g1.median(), np.percentile(T_.r1_m_g1, [10, 90]), T_.r1_m_g0.median(), np.percentile(T_.r1_m_g0, [10, 90]), T_.r0_m_g0.median(), np.percentile(T_.r0_m_g0, [10, 90])))
# regression of r1 rise time on g0f and g1f
X = np.c_[T_.g0f, T_.g1f, np.ones(len(T_))]; co, *_ = np.linalg.lstsq(X, T_.r1.values, rcond=None); print('  r1 rise ~ %.2f*g0f + %.2f*g1f + %.1f' % tuple(co))
co0, *_ = np.linalg.lstsq(X, T_.r0.values, rcond=None); print('  r0 rise ~ %.2f*g0f + %.2f*g1f + %.1f' % tuple(co0))
for lo, hi in [(-40, -4), (-4, 0), (0, 4), (4, 9), (9, 60)]:
    s = T_[(T_.d > lo) & (T_.d <= hi)]
    if len(s): print(f"  train d in ({lo},{hi}] n={len(s):2d}: r1-g1f med {s.r1_m_g1.median():5.1f}  r1-g0f med {s.r1_m_g0.median():5.1f}  r0-g0f med {s.r0_m_g0.median():5.1f}  tilt@g0f med {s.tilt_g0.median():4.1f}  h1up@g0f med {s.h1up.median():5.1f} h0up {s.h0up.median():5.1f}  succ {s.succ.mean():.2f}")
print('target episodes with both grasps < 200:')
print(tm_tg[['seed', 'succ', 'g0f', 'g1f', 'd', 'r0', 'r1', 'r1_m_g1', 'r1_m_g0', 'r0_m_g0', 'tilt_g0', 'h1up', 'h0up']].round(1).to_string(index=False))
print('train twins:')
print(tm_tr[tm_tr.e.isin(seeds_tg)][['e', 'succ', 'g0f', 'g1f', 'd', 'r0', 'r1', 'r1_m_g1', 'r1_m_g0', 'r0_m_g0', 'tilt_g0', 'h1up', 'h0up']].round(1).to_string(index=False))
```