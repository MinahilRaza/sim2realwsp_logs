HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally and forward by a fixed fraction, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the heavy cube turns these into jams, stalls and pivot-out drops, and held cubes also sag under the extra load.

The last run shows the lateral expansion is benign once the cube is in the hand: held cubes are pulled to y of about -14 mm within a few steps of lifting (no early-hold state has cube y above +5 mm), which is the expansion's fixed point, so steady-hold actions change by less than 0.01 on joint 1 for a factor of 1.3; the gripper stays closed (fraction of positive a7 unchanged, sign flips 1%); and the lift onset on recorded far-side grasps comes about 3 steps later with nearly the same lift strength (-0.71 vs -0.74). A slightly later lift is acceptable for a heavy cube since the fingers have then finished closing. Three checks remain before I commit: the step-by-step lift command at the exact recorded grasp states for far-side cubes, to make sure the lift really starts while the cube is still on the table; the same in-hand tests for an expansion in x; and the hold-phase stiffness ratio (pull to the preferred position versus response to g2c), which must exceed the expansion factor minus one for the held position to stay stable. If any of these fails for a given factor, I will reduce the factor or drop that direction.

```python
# V1: far-side episodes, a1 time course around grasp on recorded states: original vs lateral expansion
first = aT.groupby('ep').first()
far_list = [e for e in first.index if To[e, 0, 1] > 0.02][:8]
Wy13 = remap_weights(W, *cube_remap(gy=1.3)); Wy14 = remap_weights(W, *cube_remap(gy=1.4))
for e in far_list[:4]:
    t0 = int(tc[e]); tl = int(first.t[e])
    S = To[e, t0:tl + 6]
    ao = np.clip(act_raw(W, S), -1, 1); a13 = np.clip(act_raw(Wy13, S), -1, 1); a14 = np.clip(act_raw(Wy14, S), -1, 1)
    print(f'ep {e}: cube y {To[e,0,1]*1000:+.1f} mm; closing start {t0}, lift-off (z>0.835) {tl}')
    print('  step      :', ' '.join(f'{t:6d}' for t in range(t0, tl + 6)))
    print('  cube z mm :', ' '.join(f'{(z-0.82)*1000:6.1f}' for z in S[:, 2]))
    print('  opening mm:', ' '.join(f'{(o[56]-o[57])*1000:6.1f}' for o in S))
    print('  g2c y mm  :', ' '.join(f'{v*1000:6.1f}' for v in S[:, 8]))
    print('  a1 orig   :', ' '.join(f'{v:+6.2f}' for v in ao[:, 1]))
    print('  a1 g=1.3  :', ' '.join(f'{v:+6.2f}' for v in a13[:, 1]))
    print('  a1 g=1.4  :', ' '.join(f'{v:+6.2f}' for v in a14[:, 1]))
    print('  a7 orig   :', ' '.join(f'{v:+6.2f}' for v in ao[:, 7]))
    print('  a7 g=1.3  :', ' '.join(f'{v:+6.2f}' for v in a13[:, 7]))

# states with fingers closed on the cube, cube still on the table, about to lift: the 3 recorded steps before cube z rises 1 mm
def pre_lift_states(O, attempts):
    first = attempts.groupby('ep').first(); S = []; E = []
    for e in first.index:
        z = O[e, :, 2]; t = int(first.t[e])
        rise = np.where(z[:t + 1] > z[20] + 0.001)[0]
        rise = rise[rise > 60]
        if len(rise) == 0: continue
        tr_ = rise[0]
        S.append(O[e, tr_ - 3:tr_]); E += [e] * 3
    return np.concatenate(S), np.array(E)
PL, PLe = pre_lift_states(To, aT)
print('\npre-lift states (3 steps before the cube leaves the table): n', len(PL))
for label, Wn in [('orig', W), ('g_y=1.3', Wy13), ('g_y=1.4', Wy14)]:
    a = np.clip(act_raw(Wn, PL), -1, 1)
    farm = To[PLe, 0, 1] > 0.015; nearm = To[PLe, 0, 1] < -0.015
    print(f' {label:8s}: mean a1 all {a[:,1].mean():+.3f} | far-side cubes {a[farm,1].mean():+.3f} (frac a1<-0.3: {(a[farm,1]<-0.3).mean():.2f}) | near-side {a[nearm,1].mean():+.3f} | a7>0 frac {(a[:,7]>0).mean():.3f}')
```