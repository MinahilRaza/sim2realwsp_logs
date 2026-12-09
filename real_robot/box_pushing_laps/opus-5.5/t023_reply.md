HYPOTHESIS: The ±0.15 per-axis velocity clip (training passes up to 0.3) removes the policy's control of its circling radius. The policy pushes and turns the box by strafing (vy saturated) while yawing, and steers the radius |vy|/|wz| by modulating wz between about 0.2 and 0.3 rad/s. On the robot both components clip to 0.15, so the radius is pinned at 1.0 m and the forearm loses contact; the extra latency adds to this.

The training trace shows the working push mode: continuous strafe-right (vy raw -3…-9, i.e. -0.3 m/s) with yaw-left (wz raw 0.65-3, i.e. 0.2-0.3 rad/s), forearm in contact (near ≈ 1, 10-20 N), robot about 1.0 m from the box, the box rotating steadily. The policy's fine steering is in the wz/vy ratio, which per-axis clipping at 0.15 removes whenever both components exceed 0.15. Next I'll test this directly. For circling steps (vy and wz of opposite sign, both non-trivial) I'll compute the commanded radius |vy_cmd|/|wz_cmd| that reached the robot, in training and in the target, and compare it with the actual robot-box distance. A broad training radius distribution centred near the robot-box distance, against a target radius pinned at 1.0 m with the robot drifting away from contact, would confirm the mechanism. That would make a uniform rescale of the velocity rows the cause-level fix.

```python
def circ_stats(cmd, rbd, near):
    m=(np.abs(cmd[:,1])>0.05)&(np.abs(cmd[:,2])>0.05)&(np.sign(cmd[:,1])!=np.sign(cmd[:,2]))
    r=np.abs(cmd[m,1])/np.abs(cmd[m,2])
    return m.mean(), np.percentile(r,[10,25,50,75,90]), np.mean(np.abs(r-1)<0.02), np.median(rbd[m]), near[m].mean()
out=[]
for e in range(100):
    n=int(T['length'][e]); cmd=T['vel_command'][e,:n]; rbd=np.hypot(*(T['robot_pose'][e,:n,:2]-T['box_pose'][e,:n,:2]).T)
    out.append(circ_stats(cmd,rbd,T['phases'][e,:n,0]))
fr=np.array([o[0] for o in out]); rp=np.array([o[1] for o in out]); pin=np.array([o[2] for o in out]); rb=np.array([o[3] for o in out]); nr=np.array([o[4] for o in out])
print('TRAIN circling frac %.2f radius pct(10..90) %s pinned@1.0 %.2f rbd %.2f near %.2f'%(np.median(fr),np.round(np.median(rp,0),2),np.median(pin),np.median(rb),np.median(nr)))
for k in range(16):
    n=len(P[k]); cmd=cols(C[k],'cmd_vel',3); intended=cols(P[k],'act_vel',3)
    f,rq,pi,rbm,nm=circ_stats(cmd,P[k].robot_box_dist.to_numpy(),G['phases'][k,:n,0])
    f2,rq2,pi2,_,_=circ_stats(intended,P[k].robot_box_dist.to_numpy(),G['phases'][k,:n,0])
    print(f'target {k:2d} circ {f:.2f} radius {np.round(rq,2)} pinned {pi:.2f} | intended radius {np.round(rq2,2)} | rbd {rbm:.2f} near {nm:.2f}')
```