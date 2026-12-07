HYPOTHESIS: the target environment changes what happens after the grasp (the held cube ends lower and the fingers end wider apart in almost every target episode), which points to a heavier or more slippery cube or a weaker grip, rather than to a change in the approach phase.

Matched episodes start identically and stay nearly identical up to the lift (same closing time, same first-lift step in most pairs). The differences appear afterwards. The final cube height is lower in the target in almost every pair (for example 0.843 vs 0.854 in episode 1), and the final finger opening is larger by 1–5 mm. Episodes 0 and 8 lose the cube and re-lift it, and episodes 6, 15 and 16 never lift. I will now trace time series in matched pairs through the hold phase: cube height, gripper height, the cube's offset in the gripper, finger opening, tilt, and the commanded actions. A heavier cube should show as the arm sagging (gripper lower for the same commands) plus the cube slipping down in the fingers; lower friction should show as slip without arm sag; a weaker gripper as a wider opening from the moment of closure. I will also check the never-lift episodes around the grasp moment.

```python
def opening(O): return (O[..., 56] - O[..., 57]) * 1000
def tilt_deg(O):
    q = O[..., 3:7]
    # angle between cube z axis and world z: cos = 1 - 2(x^2+y^2)
    c = 1 - 2 * (q[..., 0]**2 + q[..., 1]**2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))

ts = [70, 80, 90, 100, 110, 120, 140, 170, 200, 250, 300, 400, 499]
for i in [1, 2, 9, 0]:
    print(f'\n=== episode {i} ===')
    for nm, O, A in (('train', To, Ta), ('target', Go, Ga)):
        print(nm)
        print('  t        ', ' '.join(f'{t:7d}' for t in ts))
        print('  cube z mm', ' '.join(f'{(O[i,t,2]-0.8)*1000:7.1f}' for t in ts))
        print('  eef z mm ', ' '.join(f'{(O[i,t,47]-0.8)*1000:7.1f}' for t in ts))
        print('  g2c z mm ', ' '.join(f'{O[i,t,9]*1000:7.1f}' for t in ts))
        print('  g2c xy mm', ' '.join(f'{np.linalg.norm(O[i,t,7:9])*1000:7.1f}' for t in ts))
        print('  opening  ', ' '.join(f'{opening(O[i,t]):7.1f}' for t in ts))
        print('  tilt deg ', ' '.join(f'{tilt_deg(O[i,t]):7.1f}' for t in ts))
        print('  a7       ', ' '.join(f'{A[i,t,7]:7.2f}' for t in ts))
        print('  |arm a|  ', ' '.join(f'{np.abs(A[i,t,:7]).mean():7.2f}' for t in ts))

# aggregate over the successful matched pairs: hold-phase statistics (t 200..499)
ok = [i for i in range(20) if tr['success'][i] and tg['success'][i] and Ts[i,200:].all() and Gs[i,200:].all()]
print('\npairs held throughout t>=200 in both:', ok)
for nm, O, A in (('train', To, Ta), ('target', Go, Ga)):
    h = O[ok][:, 200:]
    a = A[ok][:, 200:]
    print(nm, 'cube z', round(float((h[...,2]-0.8).mean()*1000),1), 'eef z', round(float((h[...,47]-0.8).mean()*1000),1),
          'g2c z', round(float(h[...,9].mean()*1000),1), 'opening', round(float(opening(h).mean()),1),
          'tilt', round(float(tilt_deg(h).mean()),1), 'a7 mean', round(float(a[...,7].mean()),2),
          'frac a7>0', round(float((a[...,7]>0).mean()),2), 'mean arm a', a[..., :7].mean(axis=(0,1)).round(3))
```