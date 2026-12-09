HYPOTHESIS: The confirmed differences are the ±0.15 velocity clip and extra command latency. Box motion in the target also looks faster and less often accompanied by forearm proximity, but this may be partly mocap noise, so observation-side differences (how the robot builds the 46 inputs) still need to be ruled out.

Box speeds from single-step mocap differences are noisy, so the higher 90th-percentile box speed (0.4-0.9 vs 0.31 m/s) and lower near-when-moving share (0.26-0.55 vs 0.75) in the target are not yet reliable. More importantly, I have not checked whether the observation on the robot is built the way it was in training. Next I'll check each observation field against the independently logged signals in the target: base_lin_vel vs lin_vel_b, base_ang_vel vs ang_vel_b, projected_gravity vs quat_wxyz, arm_q_rel/arm_qd vs arm_q/arm_qd minus the push pose, last_action vs the previous raw output, goal_yaw features vs yaw_err, and goal_rel vs goal_dx/dy rotated into the base frame. I'll do the same consistency checks on training data. Any field with an offset, scale, sign or frame mismatch in the target only would be an input-side cause. If all fields match, the gap is purely in actuation.

```python
PUSH = np.array([0,-0.14,1.74,0,0.1,0])
def quat_wxyz_to_R(q):
    w,x,y,z=q.T
    R=np.stack([np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],-1),
                np.stack([2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],-1),
                np.stack([2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1)],-2)
    return R
res=[]
for k,(p,c) in enumerate(zip(P,C)):
    o=G['obs'][k,:len(p)]
    lv=cols(c,'lin_vel_b',3); w=cols(c,'ang_vel_b',3); q=cols(c,'quat_wxyz',4); aq=cols(c,'arm_q',7); aqd=cols(c,'arm_qd',7)
    R=quat_wxyz_to_R(q); pg=np.einsum('nji,j->ni',R,np.array([0,0,-1.]))
    raw=cols(p,'raw',8)
    yaw=p.yaw_err.to_numpy()
    gx=p.goal_dx.to_numpy(); gy=p.goal_dy.to_numpy(); ry=p.robot_yaw.to_numpy()
    gb=np.c_[np.cos(ry)*gx+np.sin(ry)*gy, -np.sin(ry)*gx+np.cos(ry)*gy]
    def md(a,b): return np.nanmedian(np.abs(a-b))
    res.append(dict(k=k, linv=md(o[:,0:3],lv), angv=md(o[:,3:6],w), grav=md(o[:,6:9],pg),
                    armq=md(o[:,9:14],aq[:,:5]-PUSH[:5]), armqd=md(o[:,14:19],aqd[:,:5]),
                    lastact=md(o[1:,34:42],raw[:-1]), gyaw=md(o[:,44],np.sin(yaw)), gyaw2=md(o[:,42],np.sin(2*yaw)),
                    goalrel=md(o[:,31:33],gb)))
print(pd.DataFrame(res).round(4).to_string())
```