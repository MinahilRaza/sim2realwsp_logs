HYPOTHESIS: robot0's gripper command ramp in the target is about 0.4x as fast (about 0.1 instead of 0.25 control units per step). Its fingers take about 14-15 steps to reach the handle instead of about 8, while the actuator force is unchanged (after a slip the fingers snap shut at up to 0.007 m/step, faster than the 0.0039 m/step free-air speed). The policy's state-driven arm schedule therefore lifts before robot0's grasp is formed.

The lead analysis shows that a bias δ = 0.5 on robot0's a[7] pre-activation moves the close onset a median 5-6 steps earlier in both datasets. That matches the needed lead: about 6-7 extra closing steps × 0.09 pre-activation/step ≈ 0.55. But it is uneven (p90 lead 24-28 steps, where the ramp hovers near zero for a long time). It also causes about 4 spurious "close" steps per episode during the approach and turns about 6% of negative hold-phase commands positive. The slip observation also changes the physical picture: grip strength is not reduced, only closing and opening speed, so a timing (anticipation) fix fits better than a force-related one. Next I will print the a[7] pre-activation trajectories for target and training twins over the approach (steps 14-50) for seeds 53, 65, 72, 73, 79 and 3 (a success). That shows where a lead bias would move the crossing, and whether the long-lead cases are early approach plateaus that could close the fingers too soon.

```python
for s in [53,65,72,73,79,3]:
    e=list(seeds_tg).index(s)
    pt = preact(W,tg['obs'][e,:56])[:,7]; pr = preact(W,tr['obs'][s,:56])[:,7]
    print('seed',s,'target pa7 t14..55:', np.round(pt[14:56:2],2))
    print('        train  pa7 t14..55:', np.round(pr[14:56:2],2))
```