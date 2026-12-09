HYPOTHESIS: The policy's base commands are clipped to ±0.15 and reach the real robot with 0.1-0.3 s extra latency (worst in lateral velocity). The policy therefore pushes the box through the goal and loses it again, which turns a 1 s hold into minutes of re-approaching and circling; pushing and turning is also slower and longer.

My laps function reproduces the recorded laps exactly. The split shows two problems. First, target push phases are much longer: 13-106 s vs a training median of 12.6 s, with laps of about 0.4-2.5 vs a median of 0.49. Second, in 7 of 16 target runs the box reaches the goal but does not stay. The settle phase then takes 34-311 s and 0.7-8.3 laps, while in training almost every run holds within 1 s of first reaching at_goal. Next I'll look at what happens right after the first at_goal in the worst target runs: corner_max over time, box speed, whether the robot is still in contact, the commanded vs measured base velocity, and the policy's raw velocity outputs. I'll compare with what the policy does at first at_goal in training. If the box leaves the goal while the robot keeps moving into it after the policy has started braking, latency-induced overshoot is confirmed. If the box sits still while the robot wanders off and circles, the issue is the policy's behaviour near the goal.

```python
def show(k, a, b, stride=25):
    p=P[k]; c=C[k]; o=G['obs'][k]; ph=G['phases'][k]
    av=cols(p,'act_vel',3); meas=np.c_[cols(c,'lin_vel_b',3)[:,:2], cols(c,'ang_vel_b',3)[:,2]]
    raw=cols(p,'raw',8)
    bs=np.r_[0,np.hypot(*np.diff(cols(p,'box_pos',3)[:,:2],axis=0).T)]/0.02
    for i in range(a,b,stride):
        print(f"{i:6d} cm={p.corner_max[i]:.3f} bspd={np.mean(bs[max(0,i-5):i+5]):.3f} near={int(ph[i,0])} ee={np.linalg.norm(o[i,19:21]):.2f} "
              f"raw={np.round(raw[i,:3],2)} meas={np.round(meas[i],2)} gd={p.goal_dist[i]:.3f} yerr={p.yaw_err_deg[i]:+.1f} rbd={p.robot_box_dist[i]:.2f}")
k=5; ag=G['phase_first_step'][k][2]; show(k, ag-150, ag+600, 20)
```