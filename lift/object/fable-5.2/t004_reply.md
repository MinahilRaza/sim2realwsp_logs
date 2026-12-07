HYPOTHESIS: The target cube is larger (half side about 2.4-2.5 cm instead of 2.0-2.2 cm, and possibly heavier as a result), so the grasp is wider and the arm ends up holding the cube about 1 cm lower, leaving less margin above the 0.84 m success height and causing drops.

The resting cube height gives the half side directly: 1.98-2.17 cm in training against 2.38-2.48 cm in the target, and the offset is perfectly correlated with the training half size (the target range looks like a remapping of the same draw to a larger, narrower range). The observations are internally consistent, so this is a physical change and not a sensor offset. While lifted, the finger opening is 5.5 cm in the target against 4.2 cm in training, and both the end effector and the cube sit about 1 cm lower (cube 0.8525 against 0.8627 m). I do not yet know why the arm holds lower: it could be extra weight making the arm sag, or the policy reading the larger cube_z or wider fingers and commanding a different height. Next I will look at the time course of the failing and degraded target episodes (2, 10, 15, 1, 3, 18) next to their training twins: cube z, end-effector z, finger positions, gripper action and the arm actions during the hold. A slow sag with saturated upward actions would indicate a load problem; a stable but lower set point would indicate the policy's own height target shifting with its inputs.

```python
def summarize(o, a, s, label, ts):
    print(label)
    print('   t  cube_z  eef_z  g2c_x   g2c_y   g2c_z   |g2c|  fing0   fing1   open   a7    a[0:7]                                          lifted')
    for t in ts:
        print('  %3d  %.4f %.4f %+.4f %+.4f %+.4f %.4f %+.4f %+.4f %.4f %+.2f  %s  %d' % (
            t, o[t, 2], o[t, 47], o[t, 7], o[t, 8], o[t, 9], np.linalg.norm(o[t, 7:10]), o[t, 56], o[t, 57], o[t, 56] - o[t, 57], a[t, 7],
            np.array2string(a[t, :7], precision=2, floatmode='fixed', sign='+'), int(s[t])))

ts = [0, 20, 40, 60, 70, 80, 85, 90, 95, 100, 105, 110, 120, 130, 150, 180, 220, 260, 300, 350, 400, 450, 499]
for ep in [2, 10]:
    summarize(tr['obs'][ep], tr['actions'][ep], tr['is_success'][ep], '--- TRAIN ep %d (succ %d)' % (ep, tr['success'][ep]), ts)
    summarize(tg['obs'][ep], tg['actions'][ep], tg['is_success'][ep], '--- TARGET ep %d (succ %d)' % (ep, tg['success'][ep]), ts)
```