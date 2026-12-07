HYPOTHESIS: The target executes every action (arm and gripper) 3 control steps (150 ms) late, and its joint controller is softer (kp about halved, still critically damped, so the cruise speed is about 0.72× and the lag longer). The policy closes its loop on stale states, probably overshoots or oscillates, and then misses or disturbs the grasp.

The delay fit is sharp: R² peaks at k=3 for every identifiable joint (0.99 to 0.9999) in the target and at k=0 in training. The gripper also first moves at step 4. The velocity decay changes from 0.44 to 0.56 per step and the DC gain from 0.155 to 0.113 rad/s. Read as rate ≈ kd and force ≈ kp·0.05, that gives kp ≈ 26 against ≈ 51, whereas a pure action-scale change would leave the decay alone. Next I need to see how this causes failures, so I will print a phase timeline for each target episode (distance, cube height, finger width, gripper command) and measure oscillation by action sign flips. Failures with oscillation around the cube would confirm the instability story. Grasps that form and then slip or fall would point to friction or mass instead.

```python
def timeline(D,e,ts):
    o=D['obs'][e];a=D['actions'][e]
    for t in ts:
        g=o[t,O['gripper_to_cube_pos']]
        print(f"t{t:3d} g2c {g*1000} d {np.linalg.norm(g)*1000:6.1f} cubez {o[t,2]:.4f} cubeXY {o[t,0:2]*1000} fing {o[t,56]:.4f} {o[t,57]:.4f} r {D['rewards'][e,t]:.3f} a {a[t]}")
for e in [1,4,2]:
    print('TARGET seed',seeds[e],tg['success'][e]); timeline(tg,e,list(range(0,120,8))+list(range(120,500,30)))
print('TRAIN seed 1'); timeline(tr,1,list(range(0,120,6))+[200,300,499])
```