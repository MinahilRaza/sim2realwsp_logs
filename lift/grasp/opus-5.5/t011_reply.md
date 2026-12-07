HYPOTHESIS: The target cube interacts differently with the gripper (heavier and/or more slippery). Held cubes slip down/tilt in the fingers, and the arm sags slightly under the policy's proportional-like height control. In marginal cases the cube ends below 0.84 m or is dropped.

All observation identities hold equally in both datasets: gripper_to_cube_pos = cube − eef exactly, cos/sin consistent, velocities consistent. So no sensor corruption; the change is physical. Next I will compare the policy's mean arm actions during the lifted/held phase (t=200-499, cube above 0.835) per matched episode. With the target eef sitting lower, a heavier load should show as a sustained shift of the lifting-joint actions (j1, j3, j5) relative to training. The slip/tilt indicators (eef−cube offset, finger width) will also be compared over the same window. A consistent shift in lifting-joint actions would support extra payload weight. No shift but more slip would support reduced friction.

```python
rows=[]
for i in range(20):
    for nm,O,A in [('tr',Otr,Atr),('tg',Otg,Atg)]:
        m = O[i,200:,2]>0.835
        if m.sum()<30: rows.append((i,nm,None)); continue
        rows.append((i,nm,A[i,200:][m].mean(0), O[i,200:,47][m].mean(), (O[i,200:,47]-O[i,200:,2])[m].mean(), (O[i,200:,56]-O[i,200:,57])[m].mean(), m.sum()))
for r in rows:
    if r[2] is None: print(r[0], r[1], 'not lifted'); continue
    print(f"{r[0]:2d} {r[1]} n={r[6]:3d} ez={r[3]:.4f} off={r[4]:+.4f} w={r[5]:.4f} a=", ' '.join(f"{x:+.3f}" for x in r[2]))
both=[i for i in range(20) if rows[2*i][2] is not None and rows[2*i+1][2] is not None]
da = np.array([rows[2*i+1][2]-rows[2*i][2] for i in both])
print('mean target-train action diff over', len(both), 'eps', da.mean(0).round(3), 'se', (da.std(0)/np.sqrt(len(both))).round(3))
```