HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with no dependence on hand height relative to the carton, so on the short carton it clamps the gable; in addition, the policy uses finger motion (gripper velocity) as its internal signal that the grasp phase has begun, so a fix that simply freezes the fingers open would leave the arm in approach mode.

The split is clear: zeroing the finger velocities alone changes the arm actions by 0.25-0.27 on average (joint 0 +0.45 to +0.54, joint 3 +0.25 to +0.33), whereas opening the fingers to 0.040 with the recorded velocities kept changes them by only 0.09. So moving fingers mean "grasp phase: descend in place" and still fingers mean "approach". The gate I saved would hold the fingers still and open for many steps, so I must either show that the approach mode is harmless at low heights or change the gate so that the fingers keep moving the way they do in the natural descents. First I need the dependence on the sign and size of the finger velocity: I will sweep finger velocity (closing and opening) at a fixed partial opening in the recorded descent states and read the arm action change and implied hand motion.

```python
def set_qv(qv, v):
    def f(D):
        D[:, 60] = qv; D[:, 61] = -qv; D[:, 62] = v; D[:, 63] = -v
        return D
    return f
print('recorded descent states: qvel0 percentiles [5,25,50,75,95] target', np.percentile(Dtg[:, 62], [5, 25, 50, 75, 95]).round(3), 'train', np.percentile(Dtr[:, 62], [5, 25, 50, 75, 95]).round(3))
print('   qvel1 percentiles target', np.percentile(Dtg[:, 63], [5, 25, 50, 75, 95]).round(3), ' corr(qvel0, qvel1)', np.corrcoef(Dtg[:, 62], Dtg[:, 63])[0, 1].round(2))
for nm, D in [('TARGET', Dtg), ('TRAIN', Dtr)]:
    print(nm)
    for qv in [0.031, 0.036]:
        for v in [-0.07, -0.035, -0.015, 0.0, 0.015, 0.035, 0.07]:
            m, da, dr, cl = arm_change(D, set_qv(qv, v))
            print(f'   q {qv:.3f} qvel0 {v:+.3f}: mean|d arm| {m:.3f} | d a0,a1,a3,a5 {da[[0, 1, 3, 5]].round(2)} | extra motion mm/step {dr.round(2)} | close frac {cl:.2f}')
# what does the arm do in recorded data as a function of recorded qvel0 (binned)? mean recorded per-step hand motion
for nm, D, idx, obs_ in [('TARGET', Dtg, idx_tg, obs_tg), ('TRAIN', Dtr, idx_tr, obs_tr)]:
    mv = np.array([obs_[e, t + 1, 49:52] - obs_[e, t, 49:52] for (e, t) in idx]) * 1000; v = D[:, 62]
    for lo, hi in [(-1, -0.04), (-0.04, -0.005), (-0.005, 0.005), (0.005, 0.04), (0.04, 1)]:
        m = (v >= lo) & (v < hi)
        print(f'   {nm} recorded qvel0 in [{lo},{hi}): n {m.sum():3d} mean hand motion mm/step {mv[m].mean(0).round(2) if m.sum() else None}')
```