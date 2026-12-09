HYPOTHESIS: The main cause is the target controller's ±0.15 per-component velocity cap together with the real Spot's slower response, acting on a strongly self-latching policy. The policy releases latched pushes only at learned observation boundaries, so slower and distorted motion lets pushes overrun the goal.

The A vs A+B comparison shows that the velocity-reading rescaling never flips the sign of a base output (0 of all target and training steps) and only shifts magnitudes by about 1%. So B is a neutral consistency change and not a lever on the latch release. In target 15 the push held until e ≈ -24°, and the box kept turning after the forearm midpoint had left the near zone. That fits contact further along the arm and a slow release, not a misread velocity. Before concentrating on fixes, I want to rule out one more possible environment difference: observation latency in the motion-capture poses that feed ee_to_box, box_rot, goal_rel and the yaw features. I will estimate the lag between the mocap robot pose (used for the observation) and the robot's odometry and measured body velocity, by cross-correlating velocities derived from mocap with lin_vel_b and the odometry-derived ones. If mocap lags by more than about 2 steps, the geometry inputs are stale and add to the effective delay. If the lag is ≈ 0, the observation timing is fine and the delay sits entirely in the actuation path.

```python
lags=[]
for k in range(16):
    p=P[k]; c=C[k]; tt=p['t'].values
    rp=np.c_[p['robot_pos[0]'],p['robot_pos[1]']]; op=np.c_[p['odom_pos[0]'],p['odom_pos[1]']]
    yaw=p['robot_yaw'].values; oyaw=p['odom_yaw'].values
    def vel_body(pos,yw):
        v=np.gradient(pos,axis=0)/np.gradient(tt)[:,None]
        return np.c_[np.cos(yw)*v[:,0]+np.sin(yw)*v[:,1], -np.sin(yw)*v[:,0]+np.cos(yw)*v[:,1]]
    vm=vel_body(rp,yaw); vo=vel_body(op,oyaw); lv=np.c_[c['lin_vel_b[0]'],c['lin_vel_b[1]']]
    w=5; ker=np.ones(w)/w
    sm=lambda s: np.convolve(s,ker,'same')
    r=[]
    for j in range(2):
        r.append(lag_of(sm(lv[:,j]), sm(vm[:,j]),30)[0] if True else 0)
        r.append(lag_of(sm(vo[:,j]), sm(vm[:,j]),30)[0])
    # yaw rate
    wm=np.gradient(np.unwrap(yaw))/np.gradient(tt); r.append(lag_of(sm(c['ang_vel_b[2]'].values), sm(wm),30)[0])
    lags.append(r)
lags=np.array(lags); print('lag (steps) of mocap behind [linvel_x, odom_x, linvel_y, odom_y, angvel_z]:'); print(lags.T)
print('median', np.median(lags,0))
```