HYPOTHESIS: The target gripper's command integrator ramps ~5x slower (a ramp rate of ~0.05 per policy step instead of ~0.25, so ~0.002 m/step of gap). Both of the policy's gripper events, closing at grasp and opening at release, are timed for the fast ramp, so the fingers close ~10 steps too late at grasp and open ~10 steps too late at release.

Run 35 confirms the lift switch is spread over ~100 first-layer units driven mainly by joint velocity and acceleration. A "wait" can therefore only be added as a whole-layer override, which I'll keep as a fallback. The cause-level alternative is to make the gripper command anticipate the slower ramp, because a7 only drives the gripper and the arm depends on gripper state only weakly. Run 31 showed that at grasp the policy's drive to close ramps up over ~17 steps (so a positive offset closes earlier), and at release it ramps down at ~0.4 per step through zero (so a negative offset of ~4 would open ~10 steps earlier). The offsets need opposite signs at grasp and release, so they must depend on task phase. The carton's y position is a natural, physically meaningful phase signal: start bin (y < -0.08) versus crossing toward the target bin. I need the a7 pre-activation over the whole carry, from grasp to open command, against carton y. That shows whether a negative offset applied once the carton crosses into the target-bin side would open earlier without opening during the lift or early carry.

```python
rows=[]
for k in range(100):
    r=release_info(tr['obs'][k],tr['actions'][k],tr['phases'][k])
    g=grasp_on[k]
    if not r or g<0: continue
    t_open=r['open']
    rows.append((k,g,t_open))
print('n',len(rows), 'grasp->open steps median', np.median([t-g for k,g,t in rows]))
# a7_pre and milk_y vs steps before open
rel=np.arange(-40,6)
A=np.full((len(rows),len(rel)),np.nan); Y=np.full_like(A,np.nan); X=np.full_like(A,np.nan)
for n,(k,g,t) in enumerate(rows):
    for j,r_ in enumerate(rel):
        tt=t+r_
        if g<=tt<500: A[n,j]=pre_tr[k,tt,7]; Y[n,j]=tr['obs'][k,tt,8]; X[n,j]=tr['obs'][k,tt,7]
print('rel     ', rel[::3])
print('a7pre med', np.round(np.nanmedian(A,0)[::3],2))
print('a7pre p10', np.round(np.nanpercentile(A,10,axis=0)[::3],2))
print('milk_y med', np.round(np.nanmedian(Y,0)[::3],3))
print('milk_x med', np.round(np.nanmedian(X,0)[::3],3))
# a7pre as function of milk_y during held phase (grasped & before open)
H=[];
for k,g,t in rows:
    for tt in range(g,t): H.append((tr['obs'][k,tt,8], pre_tr[k,tt,7]))
H=np.array(H)
for lo,hi in [(-0.5,-0.2),(-0.2,-0.1),(-0.1,-0.05),(-0.05,0.0),(0.0,0.05),(0.05,0.1),(0.1,0.3)]:
    mm=(H[:,0]>=lo)&(H[:,0]<hi); print(f'held, milk_y in [{lo},{hi}): n={mm.sum()} a7pre median {np.median(H[mm,1]) if mm.any() else np.nan:.2f} p5 {np.percentile(H[mm,1],5) if mm.any() else np.nan:.2f}')
```