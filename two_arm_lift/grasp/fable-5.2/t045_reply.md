HYPOTHESIS: In the target environment robot0's gripper closes at half speed (set-point slew 0.1 instead of 0.2), so the finger-velocity signal that tells the network "fingers still travelling, keep approaching, do not lift" is half as strong, and robot0's arm lifts before its fingers have clamped handle0, giving missed or slipping grasps.

Run 44 confirms the target-side prediction again: with the edit and target-rate fingers, robot0's command while closing is (-31.1, -0.8, -10.8) mm/step against the training reference (-31.3, 0.0, -9.5), and early lift drops from 42% to 15% of states (reference 15%). In the training environment the edit over-reads, giving (-43, -6.6, -20.5): the arm never lifts early but pushes about 11 mm/step harder for the roughly 9 steps of closing, so I expect some loss there. The stopped-on-handle command is unchanged (+17.3) in all cases. The "over-read" count is mostly a threshold artefact, since twice the target closing speed sits right at the training closing speed. One mechanism I have not yet ruled out is asymmetry: in the target robot1's fingers finish in about 9 steps while robot0's need about 21. If robot1 starts lifting alone during that gap it could tilt the pot or pull handle0 away, which the edit would only fix if robot1's lift also waits for robot0's finger velocity. I will measure, per target episode and its training twin, when each robot starts closing, when its fingers stop, when its hand rises, and the pot tilt at that time.

```python
def first_seq(O, c, zi, pi, vi):
    # first closing attempt of a robot: close start, finger stop, hand rise
    z = O[:, zi]; gap = O[:, pi] - O[:, pi + 1]; v = np.abs(O[:, vi:vi + 2]).max(-1)
    dc = np.diff(c, prepend=c[0])
    st = np.where((dc > 1e-6))[0]
    if len(st) == 0: return None
    cs = st[0]
    stop = next((t for t in range(cs + 2, 499) if v[t] < 0.004 and v[t + 1] < 0.004 and c[t] > 0), -1)
    lo = max(cs - 5, 0); zmin_t = lo + int(np.argmin(z[lo:cs + 40])); zmin = z[zmin_t]
    rise = next((t for t in range(zmin_t, 500) if z[t] > zmin + 0.005), -1)
    return cs, stop, rise, gap[stop] if stop >= 0 else np.nan, c[rise] if rise >= 0 else np.nan
seeds_tg = tg['seed'].astype(int)
rows = []
for name, O_, c0_, c1_, eps, tilt_, succ_ in [('TARGET', obs_tg, c0_tg, c1_tg, range(20), tilt_tg, tg['success']), ('TRAIN twin', obs_tr, c0_tr, c1_tr, seeds_tg, tilt_tr, tr['success'])]:
    print(name, ' seed succ | r0: close stop rise c@rise gap@stop | r1: close stop rise c@rise gap@stop | r1rise-r0stop | tilt@r0stop | r0 rise-stop')
    for j, e in enumerate(eps):
        s0 = first_seq(O_[e], c0_[e], 56, 65, 67); s1 = first_seq(O_[e], c1_[e], 106, 115, 117)
        if s0 is None or s1 is None: print(seeds_tg[j], 'no close'); continue
        t0 = s0[1] if s0[1] >= 0 else 499
        print(f"  {seeds_tg[j]:3d} {int(succ_[e])} | {s0[0]:3d} {s0[1]:3d} {s0[2]:3d} {s0[4]:5.1f} {1000 * s0[3]:5.1f} | {s1[0]:3d} {s1[1]:3d} {s1[2]:3d} {s1[4]:5.1f} {1000 * s1[3]:5.1f} | {s1[2] - s0[1]:4d} | {tilt_[e, t0]:5.1f} | {s0[2] - s0[1]:4d}")
        rows.append((name, seeds_tg[j], int(succ_[e]), *s0, *s1))
```