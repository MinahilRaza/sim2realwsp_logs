HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias should centre the descent and avoid fingertip-on-cube collisions.

The predictor tail states are all single transient steps (the middle step of each window, likely joint-acceleration spikes), not steady-state properties, so I will summarise settle offsets by per-episode medians. The real remaining question about V1/L04 is the gripper command in hover: the mean a7 drops (target 0.37→0.30) and negative-step fraction rises (0.27→0.33), and there are negative runs of 34–40 steps in some target hover segments even for the base. Before judging whether this matters I need to check, from the recorded data, how the gripper actually responds to a7 (does the finger opening integrate sign(a7) step by step, and at what speed?), and where the long negative runs occur (episode, time, whether the cube stayed held).

```python
# 1) gripper mechanics from data: finger qpos change vs a7 sign during hover of recorded target episodes
Oall=otg.reshape(-1,60); Aall=atg.reshape(-1,8)
# next-step finger half-opening change vs a7 (within episodes)
qd = (otg[:,:,56]-otg[:,:,57])/2; dqd = qd[:,1:]-qd[:,:-1]; a7 = atg[:,:-1,7]
held = (otg[:,:-1,2]>0.835)
for lab,m in [('held, a7>0',held&(a7>0)),('held, a7<0',held&(a7<0)),('free fingers a7<0 (opening)',(qd[:,:-1]<0.035)&(~held)&(otg[:,:-1,9]<-0.04)&(a7<0))]:
    print('%-30s n=%5d  d(half-opening)/step mean %+.5f  p10 %+.5f p90 %+.5f' % (lab, m.sum(), dqd[m].mean(), np.percentile(dqd[m],10), np.percentile(dqd[m],90)))
# 2) where are the long negative runs (base weights) in target hover
for i in range(20):
    t=dtg.t[i]; s=int(t)+40; A2=act_w(Wbase,otg[i,s:500]); a=A2[:,7]
    # longest negative run and its position
    best=(0,0); cur=0
    for k,v in enumerate(a):
        cur = cur+1 if v<0 else 0
        if cur>best[0]: best=(cur,k)
    rec_a = atg[i,s:500,7]; bestr=(0,0); cur=0
    for k,v in enumerate(rec_a):
        cur = cur+1 if v<0 else 0
        if cur>bestr[0]: bestr=(cur,k)
    if best[0]>=15 or bestr[0]>=15:
        print('target ep %2d: base longest neg run %d ending at t=%d | recorded run %d ending t=%d | qd at that time %.4f -> %.4f | cube z %.3f' % (i,best[0],s+best[1],bestr[0],s+bestr[1], qd[i,s+bestr[1]-bestr[0]], qd[i,s+bestr[1]], otg[i,s+bestr[1],2]))
```