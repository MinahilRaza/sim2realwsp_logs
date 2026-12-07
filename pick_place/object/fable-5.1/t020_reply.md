HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy is a velocity-state machine (joint velocities saturate at ±0.16 rad/s and act as its memory) whose approach descends open-loop and whose close fires on horizontal alignment, so the grasp height is set by the arm's stereotyped motion and lands ~2 cm too high on the shorter carton.

The whole-episode trace shows all joint velocities pinned at ±0.16 rad/s (the impedance controller's steady-state speed for a saturated 0.05 rad target offset), so each joint's velocity sign is a 1-bit memory of the previous action and the approach descent rate (~0.75 mm/step) is fixed by kinematics, not by the policy — confirming that perceptual edits of height cannot change it. Hand height at close is only weakly tied to the close step (r = −0.26), so other factors set the depth; to find a lever that already exists in the policy, I will look at the training episodes where the grasp ended deep (grip site 2-3 cm above the centre) versus shallow (5-7 cm), comparing carton distance, hand height at close, plunge duration (close → grasp onset) and plunge speed, to see which part of the sequence varies and could be strengthened.

```python
# per training close event: depth at grasp onset and plunge statistics
rows_c = []
for r in rec_tr:
    e, tc = int(r[0]), int(r[1]); o = TR['obs'][e]; g = TR['phase_first_step'][e][1]
    if g < 0: continue
    # lowest hand height within 15 steps after close
    seg = o[tc:tc+16, 51]; tmin = tc + int(np.argmin(seg))
    depth_g = o[g,51]-o[g,9]
    xy0 = np.linalg.norm(o[0,49:51]-o[0,7:9])
    rows_c.append((e, tc, g, g-tc, o[tc,51], o[tc,51]-o[tc,9], seg.min(), seg.min()-o[tc,9], tmin-tc, depth_g, xy0, TR['success'][e]))
rc = np.array(rows_c)
print('cols: ep, t_close, t_grasp, dt, eefz_close, rel_close, eefz_min, rel_min, t_min-t_close, depth_at_grasp, xy0, success')
order = np.argsort(rc[:,9])
for k in order: print(' '.join(f'{v:7.3f}' if (j not in (0,1,2,3,8,11)) else f'{int(v):7d}' for j,v in enumerate(rc[k])))
print('corr depth_at_grasp with: rel_close %.2f, dt %.2f, xy0 %.2f, eefz_close %.2f, t_close %.2f' % tuple(np.corrcoef(rc[:,9], rc[:,j])[0,1] for j in (5,3,10,4,1)))
print('plunge drop (eefz_close - eefz_min) pct:', np.percentile(rc[:,4]-rc[:,6],[10,50,90]))
```