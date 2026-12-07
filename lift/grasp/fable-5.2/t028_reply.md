HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally and forward by a fixed fraction, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the heavy cube turns these into jams, stalls and pivot-out drops, and held cubes also sag under the extra load.

The step-by-step traces for far-side cubes (episodes 2 and 6, cube y = +23 mm) show the cost of the lateral expansion in the hand: at the first recorded steps with the fingers closed and the cube still on the table, the lift command with factor 1.3 is about -0.25 where the original gives about -0.5, and it reaches -0.7 to -1.0 two to three steps later; the gripper command stays positive. So the lift still starts but more gently, because the policy reads a residual lateral offset. The summary of the pre-lift states was cut off, and I need it as numbers, including the most extreme cube positions, to decide how large a factor is safe. I will recompute it compactly for several factors, for all cubes and for the far-side group, and add the worst case (cube y above 25 mm). The lateral edit is acceptable for a factor only if the pre-lift command for far-side cubes stays clearly beyond the heavy-cube load (about -0.07) on average and in the worst cases.

```python
def prelift_summary(Wn, label):
    a = np.clip(act_raw(Wn, PL), -1, 1)
    cyv = To[PLe, 0, 1]
    out = []
    for nm, m in [('all', np.ones(len(PL), bool)), ('cube y>15mm', cyv > 0.015), ('cube y>25mm', cyv > 0.025), ('cube y<-15mm', cyv < -0.015)]:
        out.append(f'{nm}: n={m.sum()} a1 mean {a[m,1].mean():+.3f} 90th pct {np.percentile(a[m,1], 90):+.3f} frac>-0.15 {(a[m,1] > -0.15).mean():.2f}')
    print(f' {label:10s} | ' + ' | '.join(out) + f' | a7>0 {(a[:,7]>0).mean():.3f}')

print('pre-lift states (fingers closed on cube, 3 steps before the cube leaves the table), n =', len(PL))
prelift_summary(W, 'orig')
for g in [1.15, 1.2, 1.25, 1.3, 1.4]:
    prelift_summary(remap_weights(W, *cube_remap(gy=g)), f'g_y={g}')

# what does the real lateral offset look like at these states, and the perceived one under the edit?
cyv = To[PLe, 0, 1]
print('\nreal g2c y at pre-lift states: mean %.1f mm sd %.1f; far-side (cube y>15mm) mean %.1f sd %.1f' % (PL[:, 8].mean()*1000, PL[:, 8].std()*1000, PL[cyv > 0.015, 8].mean()*1000, PL[cyv > 0.015, 8].std()*1000))
print('cube y at pre-lift states (has the cube been dragged already?): far-side mean %.1f mm (initial %.1f)' % (PL[cyv > 0.015, 1].mean()*1000, cyv[cyv > 0.015].mean()*1000))

# sensitivity of the pre-lift lift command to each lateral reading separately (which input carries the suppression?)
base = np.clip(act_raw(W, PL), -1, 1)[:, 1].mean()
for nm, idx in [('g2c y (obs 8) +10 mm', [8]), ('cube y (obs 1) +10 mm', [1]), ('eef y (obs 46) -10 mm', [46])]:
    V = PL.copy()
    for i in idx:
        V[:, i] += (-0.010 if i == 46 else 0.010)
    print(f'  {nm:26s}: mean a1 changes {np.clip(act_raw(W, V), -1, 1)[:, 1].mean() - base:+.3f}')
V = PL.copy(); V[:, 8] -= 0.010; print(f'  g2c y (obs 8) -10 mm        : mean a1 changes {np.clip(act_raw(W, V), -1, 1)[:, 1].mean() - base:+.3f}')
```