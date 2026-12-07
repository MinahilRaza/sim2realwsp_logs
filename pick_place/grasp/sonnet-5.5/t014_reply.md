HYPOTHESIS: The target gripper's finger speed is capped ~2.5x below training. The policy's grasp is a timed routine (close, then lift ~2-8 steps later, driven by its own arm momentum, barely checking the finger gap), so in the target it lifts or re-tries before the fingers reach the carton. A similar timing mismatch may affect the release at the place step.

Run 13 tabulated lift onsets (my detector misses some, e.g. seed 9 at step 70).
- Training: lifts start with the gap at 0.040-0.059 and contact within 0-3 steps.
- Target failures: lifts start with the gap at 0.053-0.076 and no contact follows. On later retries the fingers have often already closed past the carton width (gap 0.025-0.04), i.e. they closed on air.
- The target successes that grasp show contact 3-11 steps after lift onset (seeds 1, 11, 13, 15): the slow fingers caught up only because the carton stayed between them.

That accounts for 8 of the 10 target failures. Two failures (seeds 4 and 17) grasp, lift and carry but never place, so I'll examine them next: carton and hand position, gap, gripper command and contact around the carry/place period. This shows whether the release is also mistimed by the slow gripper, e.g. the hand leaves while the fingers are still closed and drags or drops the carton outside the compartment.

```python
def show2(i, t0, t1, step=5):
    o=obs_t[i]; a=act_t[i]; P=tg['phases'][i]
    print(f'seed {seeds[i]}: t | a7 gap | milk xyz | eef xyz | phases(reach,grasp,lift,carry,place)')
    for t in range(t0,t1,step):
        print(t, f'{a[t,7]:+.1f} {o[t,60]-o[t,61]:.3f}', np.round(o[t,7:10],3), np.round(o[t,49:52],3), P[t,:5].astype(int))
show2(seeds.index(4), 165, 300, 6)
```