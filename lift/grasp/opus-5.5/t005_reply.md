HYPOTHESIS: The target changes the object/grasp physics (e.g. heavier cube or lower friction), so the cube sits lower and the grip is less secure. Some lifts fail (ep 6, 15) and others are delayed or lost.

Target episodes reach and grasp at nearly the same times as training, but the final cube height is systematically lower (e.g. ep 1 0.854→0.843, ep 2 0.856→0.844). Final gripper width is systematically larger, and episode 6 grasps at t=92 but never lifts above 0.833. Divergence beyond 1e-3 mostly starts around grasp time (t≈80-100), with a few earlier exceptions (eps 6, 15, 19 at t<12). So the change looks related to object interaction, though early divergences need a check. Now I will compare, over the held phase, eef z, cube z, their offset (slip), arm sag and gripper width in both environments. Matched eef heights with a lower cube would indicate slip/friction. A lower eef with a matched offset would indicate a heavier load dragging the arm down.

```python
def held_stats(O, t0=150):
    cz = O[:,t0:,2]; ez = O[:,t0:,47]; g = O[:,t0:,56]-O[:,t0:,57]
    return cz.mean(1), ez.mean(1), (ez-cz).mean(1), g.mean(1)
a = held_stats(Otr[:20]); b = held_stats(Otg)
print(' i | train cz ez ez-cz w || target cz ez ez-cz w')
for i in range(20):
    print(f"{i:2d} | {a[0][i]:.4f} {a[1][i]:.4f} {a[2][i]:+.4f} {a[3][i]:.4f} || {b[0][i]:.4f} {b[1][i]:.4f} {b[2][i]:+.4f} {b[3][i]:.4f}")
# ep 6 detail
i=6
for t in range(80,200,8):
    print(t, 'tr cz %.3f ez %.3f w %.4f a7 %.2f | tg cz %.3f ez %.3f w %.4f a7 %.2f r %.3f'%(Otr[i,t,2],Otr[i,t,47],Otr[i,t,56]-Otr[i,t,57],Atr[i,t,7], Otg[i,t,2],Otg[i,t,47],Otg[i,t,56]-Otg[i,t,57],Atg[i,t,7],Rtg[i,t]))
```