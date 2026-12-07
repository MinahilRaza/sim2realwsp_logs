HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed. The original policy partly waits for the slow fingers in closed loop, so the uncorrected lag relative to the lift may be smaller than the 7-step absolute lag, and the anticipation amplitude must not over-correct.

The twin comparison breaks an assumption I had been relying on. Relative to pot rise, the original policy's real closure in the target is not consistently later than in its training twin. It is later in seeds 2, 4, 5, 9, 53, 56 and 72, but earlier in 6, 7 and 73, and about the same elsewhere. Yet the modelled absolute closing lag is about +7 steps in nearly every episode. Both can hold only if the pot rise itself is often delayed in the target, i.e. the arms already wait part of the time for robot0's fingers. If so, the recorded target trajectories overstate how early the edits close relative to the lift: with the edit the arms would stop waiting and the lift would also move earlier. They also overstate how late the original is. To quantify this, I will compare absolute timings between each target episode and its training twin: robot0 closure, robot1 closure, robot0's first upward arm motion, and pot rise. If pot rise and arm lift are delayed by a similar 4-7 steps in the target, the policy compensates partially by waiting and the edits' gain is mainly synchrony. If the lift is not delayed, the original account of an on-schedule lift with late fingers stands.

```python
def lift0_start(o, tclose):
    # first step after robot0 near-closure window start (t>=tclose-15) where eef z rises >2 mm over 3 steps
    z=o[:,56]
    for t in range(max(tclose-15,5), 480):
        if z[t+3]-z[t] > 0.002: return t
    return -1
def real_close1(o):
    g=o[:,115]-o[:,116]; op=np.where(g>0.07)[0]
    if len(op)==0: return -1
    c=np.where((g<0.042)&(np.arange(500)>op[0]))[0]; return c[0] if len(c) else -1
print('seed succ | close0 tw/tg (d) | close1 tw/tg (d) | lift0 tw/tg (d) | rise tw/tg (d)')
D=[]
for e in range(20):
    s=int(seeds_t[e]); otw=Otr_[s]; otg=Ot[e]
    c0w,c0g=real_close(otw),real_close(otg); c1w,c1g=real_close1(otw),real_close1(otg)
    l0w,l0g=lift0_start(otw,c0w),lift0_start(otg,c0g); rw,rg_=trise_tr[s],trise[e]
    D.append((c0g-c0w, c1g-c1w, l0g-l0w, rg_-rw))
    print(f'{s:3d} {int(succ_t[e])} | {c0w:3d}/{c0g:3d} ({c0g-c0w:+3d}) | {c1w:3d}/{c1g:3d} ({c1g-c1w:+3d}) | {l0w:3d}/{l0g:3d} ({l0g-l0w:+3d}) | {rw:3d}/{rg_:3d} ({rg_-rw:+3d})')
D=np.array(D); okD=np.all(np.abs(D)<60,1)
print('median delays (target - twin) close0, close1, lift0, rise:', np.median(D[okD],0), ' n', okD.sum())
```