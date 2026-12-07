HYPOTHESIS: the stiff target contact makes wedged/asymmetric grasps persistent and the OOD quaternion after a loss freezes the policy; the policy's lateral centring is distributed over many inputs (cube_pos, joint angles, eef orientation), so there is no clean input-gain lever for precision, and the fix should target recovery: unfreezing (quaternion columns) plus a release-and-retry mechanism for wedged/asymmetric grasps.

The lateral-command sensitivity is spread over cube_pos x, joint angles/cos, eef orientation and gripper_to_cube x, so no single pathway can be rescaled to tighten the approach without side effects; I drop that direction. For a release mechanism I first look for one the policy already has: I will search the training rollouts for "abort" events — the gripper command turning negative for ≥3 consecutive steps while the fingers are partially closed and the cube is within 3 cm — and, if they exist, compare the observation at those events with the wedge/asymmetric states (finger asymmetry g0+g1, finger separation, cube z, eef z, distance) to see which cue the policy uses; I will also tabulate the finger asymmetry |g0+g1| in successful training holds versus the wedge states to judge whether asymmetry is a safe release cue.

```python
events=[]
for i in range(100):
    O=otr[i]; A=A_tr[i]; sep=O[:,56]-O[:,57]; d=np.linalg.norm(O[:,7:10],axis=1)
    neg = A[:,7]<0
    for t in range(60,497):
        if neg[t] and neg[t+1] and neg[t+2] and sep[t]<0.07 and sep[t]>0.005 and d[t]<0.03:
            events.append((i,t,round(sep[t],4),round(O[t,56]+O[t,57],4),round(d[t],3),round(O[t,2],3),round(O[t,47],3),round(tilt_of(O[t,3:7]),0)))
print('abort events (ep,t,sep,asym,d,cube z,eef z,tilt):', len(events)); print(events[:25])
# asymmetry stats
asym_hold = np.abs(Otr[Str,56]+Otr[Str,57]); print('train holds |g0+g1| percentiles 50/90/99/max:', np.percentile(asym_hold,[50,90,99,100]).round(4))
asym_hold_tg = np.abs(Otg[Stg,56]+Otg[Stg,57]); print('target holds |g0+g1| percentiles 50/90/99/max:', np.percentile(asym_hold_tg,[50,90,99,100]).round(4))
for k,(i,t0,t1) in {'tg ep16':(16,120,400),'tg ep18':(18,120,330),'tg ep6':(6,120,480),'tr ep16 wedge':(16,95,118),'tr ep18 wedge':(18,96,118)}.items():
    O=otr[i,t0:t1] if k.startswith('tr') else otg[i,t0:t1]
    print(k, '|g0+g1| mean', np.abs(O[:,56]+O[:,57]).mean().round(4), 'sep mean', (O[:,56]-O[:,57]).mean().round(4), 'tilt mean', np.mean([tilt_of(q) for q in O[:,3:7]]).round(0))
```