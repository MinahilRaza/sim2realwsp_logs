HYPOTHESIS: The ±0.15 velocity clip, with the longer latency, distorts the policy's saturated twist commands. In training the policy pushes with a steady strafe-right/yaw-left circling motion (median vy ≈ -0.66, wz ≈ +0.80 raw); in the target this pattern breaks down into alternating repositioning, especially near the goal.

Sign switches of the velocity outputs are not much more frequent in the target (about 0.1-0.5/s in both), so fast latency-driven chattering is not the mechanism. What differs is the long-run pattern: training runs hold a steady strafe-right/yaw-left motion (vy mean -0.66, wz +0.80), while target means sit near zero, so the robot alternates between moving one way and the other around the box. To see why, I'll trace the worst settle phase (target rollout 8: 311 s, 8.3 laps after first reaching the goal) at 2 s resolution. I'll track the box errors (corner_max, goal_dist, yaw_err), the robot's bearing and distance in the box frame, whether the forearm is near, whether the box moves, and the policy's raw velocity outputs. If the robot repeatedly circles while the box barely moves and the residual error is small, the policy's fine-correction behaviour near the goal is broken. That would point to how the clipped commands interact with its contact approach.

```python
def trace(k, a, b, stride=100):
    p=P[k]; ph=G['phases'][k]; raw=cols(p,'raw',8); o=G['obs'][k]
    bx=cols(p,'box_pos',3)[:,:2]; by=p.box_yaw.to_numpy(); rx=cols(p,'robot_pos',3)[:,:2]
    ang=np.degrees(np.arctan2(rx[:,1]-bx[:,1],rx[:,0]-bx[:,0])-by); ang=(ang+180)%360-180
    for i in range(a,min(b,len(p)),stride):
        j=slice(max(0,i-25),i+25)
        bmv=np.hypot(*(bx[min(i+25,len(p)-1)]-bx[max(0,i-25)]))
        print(f"{i*0.02:6.1f}s cm={p.corner_max[i]:.3f} gd={p.goal_dist[i]:.3f} ye={p.yaw_err_deg[i]:+6.1f} bear={ang[i]:+5.0f} rbd={p.robot_box_dist[i]:.2f} "
              f"near={ph[j,0].mean():.2f} bmove1s={bmv:.3f} raw_v={np.round(np.clip(raw[i,:3],-9,9),2)} arm={np.round(np.clip(raw[i,3:],-1,1),2)} ee={np.round(o[i,19:22],2)}")
k=8; ag=G['phase_first_step'][k][2]; trace(k, ag-500, ag+4000, 100)
```