HYPOTHESIS: The ±0.15 clip and extra latency are confirmed; their direct radius distortion has only modest geometric effects (bearing drift 1-2.5 vs 3.8-5.1 °/s in the wide-radius bins). The main extra failure mode may instead be contact by a part other than the forearm, such as the hand, wrist or robot body. The box moves and keeps rotating without forearm proximity much more often in the target (box yaw change over 1 s during pinned circling 1.15° vs 0.16°; drift after contact 1-13° vs 0.4°).

The radius analysis shows the realized pinned circling (r ≈ 1) rotates the box about 7x more per second in the target than in training. But the bearing and distance responses differ only modestly, so the clip-induced radius change alone does not explain the box motion. A cleaner window is the start of target rollout 0: the box first moves at step 235, but the forearm point comes within 0.12 m only at step 515 (training rollout 0: near at 140, moving at 158). Something other than the forearm pushes the box. Next I'll trace steps 150-520 of target rollout 0 at 0.2 s resolution: box motion, robot distance and bearing, forearm offset ee_to_box, arm commands, and base commands. This shows which body part touches the box. If the robot body or hand runs into the box during the approach (small robot-box distance, forearm offset pointing away), the approach behaviour is part of the problem. That would raise the question of whether the slower, delayed base causes the policy to misjudge its approach.

```python
def trace2(k, a, b, stride=10):
    p=P[k]; ph=G['phases'][k]; raw=cols(p,'raw',8); o=G['obs'][k]
    bxy=cols(p,'box_pos',3)[:,:2]; bs=box_speed(bxy,p.t.to_numpy())
    bear,dist=bearing_dist(bxy,cols(p,'robot_pos',3)[:,:2],p.robot_yaw.to_numpy())
    meas=np.c_[cols(C[k],'lin_vel_b',3)[:,:2],cols(C[k],'ang_vel_b',3)[:,2]]
    for i in range(a,min(b,len(p)),stride):
        print(f"{i:4d} bspd={bs[i]:.3f} by={np.degrees(p.box_yaw[i]):+6.1f} dist={dist[i]:.2f} bear={np.degrees(bear[i]):+6.1f} near={int(ph[i,0])} ee={np.round(o[i,19:22],2)} "
              f"rawv={np.round(np.clip(raw[i,:3],-9,9),1)} meas={np.round(meas[i],2)} arm={np.round(np.clip(raw[i,3:],-1,1),2)} armq={np.round(o[i,9:14],2)}")
trace2(0,150,560,15)
```