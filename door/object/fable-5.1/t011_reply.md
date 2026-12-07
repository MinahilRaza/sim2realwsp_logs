HYPOTHESIS: the target handle has a much stronger return (spring) torque than in training, so the lever fights the gripper: the gripper has to press lower/harder, slides outward along the lever, and the handle springs back to zero as soon as the grip slips (in training the handle stays where it is left).

In target ep2 the released handle returns from 0.89 to ~0 rad within ~40 steps, i.e. against gravity if the lever had been pushed down, which requires a restoring spring; in training a lifted handle relaxes only from -0.065 to -0.044 and then stays (friction, no strong spring), and the turned handle stays near 1.57 even when the hand drifts. I will measure the free dynamics of the handle in both environments: find steps where the gripper is clearly away from the handle (distance > 6 cm) with nonzero handle angle and estimate the return rate (Δhandle per step vs angle). If the target shows a strong angle-proportional return (spring) while training shows essentially none, the hypothesis is confirmed; this also quantifies how much extra pushing is required.

```python
def free_dyn(o, label, thr=0.06):
    hq=o[:,:,13]; d=np.linalg.norm(o[:,:,10:13],axis=2)
    m = (d[:,:-1]>thr)&(d[:,1:]>thr)&(np.abs(hq[:,:-1])>0.05)
    x=hq[:,:-1][m]; dx=(hq[:,1:]-hq[:,:-1])[m]
    print(label, "free steps:", m.sum())
    if m.sum()>5:
        for lo,hi in [(0.05,0.3),(0.3,0.6),(0.6,1.0),(1.0,1.6),(-0.3,-0.05)]:
            mm=(x>=lo)&(x<hi)
            if mm.sum()>0: print(f"  angle in [{lo},{hi}): n={mm.sum()}, mean dhq/step={dx[mm].mean():+.4f}, median={np.median(dx[mm]):+.4f}")
free_dyn(o_tr,'TRAIN'); free_dyn(o_tg,'TARGET')
# target: handle trajectories after slip for all failing episodes
for e in range(20):
    hq=o_tg[e,:,13]; pk=hq.argmax(); print(e, "peak", f"{hq[pk]:.2f}@{pk}", "after:", [f"{hq[min(pk+k,499)]:.2f}" for k in [10,20,40,60,100]], "final hinge", f"{o_tg[e,-1,6]:.2f}", "succ", tg['success'][e])
```