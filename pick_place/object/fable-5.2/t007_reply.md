HYPOTHESIS: The target carton is a scaled-down carton (top at about 0.924 m instead of 0.962 m, and narrower); the policy starts closing the gripper at a fixed absolute hand height/time (hand at about 0.95 m and descending to about 0.93 m, identical timing to training within 1-2 steps), which on the shorter carton is at or above its top, so the first grasp attempt pinches the tip or nothing, and success then depends on an unreliable recovery that happens to bring the hand down to about 0.89 m.

The closing statistics show that the gripper command switches to close at the same step and the same absolute hand height in both environments (e.g. seed 0: step 71 vs 72, hand z 0.951 vs 0.949), so the policy does not adapt its closing height to the lower carton centre. In target successes the hand subsequently reaches a minimum height of 0.891 ± 0.003 m, in target failures only 0.904 ± 0.016 m, versus 0.930 m in training. I now want to see the detailed sequence of a target success versus failure between closing and grasp, to understand the recovery behaviour (what makes the hand go lower, whether the gripper reopens) and what it reads to do this.

```python
def timeline2(obs, act, ph, e, steps):
    print(' t   eef(x,y,z)            milk(x,y,z)           tilt  rel(gripper frame)     a_grip  qpos          ph   act[0:7]')
    for t in steps:
        o = obs[e, t]
        print(f'{t:4d} {o[49:52]} {o[7:10]} {tilt(o[10:14]):5.1f} {o[0:3]} {act[e, t, 7]:6.2f} {o[60:62]} {"".join(str(int(x)) for x in ph[e, t])} {np.clip(act[e, t, :7], -1, 1)}')
print('=== TARGET seed 0 (success)'); timeline2(obs_tg, act_tg, ph_tg, 0, range(64, 132, 3))
print('=== TRAIN seed 0 (success)'); timeline2(obs_tr, act_tr, ph_tr, 0, range(64, 110, 3))
```