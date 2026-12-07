HYPOTHESIS: unknown. Candidates: pot heavier or more slippery in the target (drops after a lift), or a change in gripper or arm dynamics.

The matched comparison shows that most target failures had training twins that succeeded: seeds 53, 56, 65, 72, 73 and 79. Many of them lift and even reach success (seeds 73, 79 and 56 near step 80) but end in failure. So the pot gets lifted in the target and is then lost, and grasp0 tends to come late. Next I will build per-step time series for every target episode and its training twin: pot height, tilt, grasp flags, finger openings and gripper commands. That should show how the failures happen: slipping, dropping, tilting, or one arm letting go. If the pot falls while the gripper command stays at close, I would suspect physical gripping or weight; if the command itself flips, the cause is in the policy's computation.

```python
F = {str(n): OBS_FIELDS[str(n)] for n in OBS_FIELDS}
print(list(F.items())[:30])
def series(d, e):
    o = d['obs'][e]; a = d['actions'][e]; ph = d['phases'][e]
    z = o[:,2]; q = o[:,3:7]
    # tilt: up axis z-component of rotation of quat (x,y,z,w)
    x,y,zq,w = q.T
    upz = 1-2*(x**2+y**2)
    tilt = np.degrees(np.arccos(np.clip(upz,-1,1)))
    return z, tilt, ph, a, o
print('initial pot z train', tr['obs'][:5,0,2], 'target', tg['obs'][:5,0,2])
seeds_tg = tg['seed']
for e,s in enumerate(seeds_tg):
    z,tilt,ph,a,o = series(tg,e)
    zt,tiltt,pht,at,ot = series(tr,s)
    idx = [50,100,150,200,300,400,499]
    print(s, tg['success'][e], 'tgt z', np.round(z[idx]-z[0],3), 'tilt', np.round(tilt[idx],0), '| train z', np.round(zt[idx]-zt[0],3), 'tilt',np.round(tiltt[idx],0))
```