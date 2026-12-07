HYPOTHESIS: Robot0's gripper closes about twice as slowly in the target environment, so it clamps its handle late, after the arms have already started lifting. It then holds the handle in a poor position (eef about 1-2 cm above the handle centre, narrower finger gap), and that marginal grasp slips during the hold; grip weakness may contribute.

In the 10 target successes, the hold geometry and slip rate of robot0's handle match the training episodes almost exactly (e.g. -0.0006 vs -0.0005 and -0.0039 vs -0.0043 per 100 steps). So the grip itself is not uniformly too weak. In the slipping target failures (56, 72, 73, 79), the hold starts with the handle much lower relative to robot0's grip site than in the matched training episodes: about -0.009 to -0.019 m versus +0.003 to +0.011, except seed 73 at -0.008 in training. The finger gap is also narrower (0.021-0.022 vs 0.024-0.027), and slip is 2-50 times faster. That points to a bad grasp point caused by late closure. Next I will put the approach-and-grasp phase of target and training seeds 73 and 79 side by side:
- robot0's gripper command and finger gap;
- the relative handle position;
- both grip-site heights and the pot height.

This should show whether the arms move up before robot0's fingers have closed in the target.

```python
def side(i, ts):
    s=seeds[i]
    for nm,O,A,P in [('TG',tg['obs'][i],tg['actions'][i],tg['phases'][i]),('TR',tr['obs'][s],tr['actions'][s],tr['phases'][s])]:
        print(nm,'seed',s)
        for t in ts:
            print(f'  t{t:3d} a7 {A[t,7]:+.2f} gap0 {O[t,65]-O[t,66]:.3f} rel0 {O[t,13:16]} eef0z {O[t,56]:.3f} eef1z {O[t,106]:.3f} potz {O[t,2]-0.8:.3f} a15 {A[t,15]:+.2f} gap1 {O[t,115]-O[t,116]:.3f} g0{int(P[t,2])} g1{int(P[t,3])}')
side(18, range(20,70,3))
```