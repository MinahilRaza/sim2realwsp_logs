HYPOTHESIS: The target handle has an extra return torque (a spring, absent or much weaker in training) that pulls it back toward 0. The policy's turning motion progresses more slowly, the fingers slip off the lever before ~1.57 rad, and once released the handle snaps back so the door stalls.

In the target, a released handle (d > 6 cm) returns at −0.021 rad/step on average, against gravity. In training, the handle holds its angle when the gripper rests near it: ep 11 stays at 0.78 rad for 250 steps with d ≈ 0.042, and no training episode shows any return. Geometry and free-arm dynamics are unchanged. The target handle is therefore harder to turn and springs back.

Next I'll characterise the return law (velocity vs angle when released) and check how hard the policy pushes during turning. With target = q + 0.05·a and kp = 50, the static joint torque is capped by the action clip, so saturated actions would mean the policy can't push harder per step. Unsaturated actions would mean there is room to act more strongly. I'll compare action magnitudes and per-joint tracking error (0.05·a − Δq) in the turning phase between environments.

```python
jp=OBS_FIELDS['joint_pos']
def phase_stats(O,A,lo,hi,dmax=0.04):
    d = np.linalg.norm(O[...,10:13],axis=-1)
    m = (O[...,13]>lo)&(O[...,13]<hi)&(d<dmax)
    m[:,-1]=False
    dq = O[:,1:,jp]-O[:,:-1,jp]
    err = 0.05*A[:,:-1,:7]-dq
    mm = m[:,:-1]
    return m.sum(), np.abs(A[...,:7][m]).mean(0).round(2), (np.abs(A[...,:7][m])>0.99).mean(0).round(2), A[...,:7][m].mean(0).round(2), err[mm].mean(0).round(4), O[...,13+0][m].mean().round(2)
for lo,hi in [(0.05,0.5),(0.5,1.0),(1.0,1.5)]:
    for name,O,A in [('tr',O_tr[:20],A_tr[:20]),('tg',O_tg,A_tg)]:
        n,am,sat,mean,err,_ = phase_stats(O,A,lo,hi)
        print(name,(lo,hi),'n',n,'|a|',am,'sat',sat,'\n   mean a',mean,'track err',err)
```