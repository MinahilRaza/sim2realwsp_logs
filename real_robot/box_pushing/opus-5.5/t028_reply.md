HYPOTHESIS: The main target difference is the ±0.15 per-component velocity cap plus the longer base lag (Fix A, saved as /work/best_1, removes the cap's direction distortion). Forearm height is ruled out as a network-level cause, and a possible third difference is a constant ~5° box tilt in the target's mocap box orientation.

The forearm-height counterfactual is negative: shifting ee_to_box z by +0.074 m changes the clipped actions by at most 0.004, so the lower contact point is not read by the network. The tilt numbers are odd. In training the box tilt relative to the base (median 6°) is mostly the base's 5° nose-up pitch. In the target the base is level, yet box_rot still shows a ~5° tilt, and its bottom row (base z-axis in box coordinates ≈ (-0.038, -0.077, 0.996)) stays fixed in the box frame. That looks like a misaligned mocap rigid-body frame on the box (or a physically tilted box), not a real dynamic tilt. I will check the box's world-frame tilt from box_quat_xyzw (magnitude, its direction in the box frame, constancy over time and across rollouts). I will also run the counterfactual: replace the target box_rot with a tilt-free rotation (pure relative yaw plus the measured base tilt) and measure the change in actions. If the tilt is constant (std < 1°) and the action change is small, it is an irrelevant calibration artefact. If the actions change noticeably, the policy misreads the box orientation, and an input-bias correction would be justified.

```python
def q2R(q):  # xyzw
    x,y,z,w=q.T
    return np.stack([np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],-1),
                     np.stack([2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],-1),
                     np.stack([2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1)],-2)
for k in [0,5,8,15]:
    p=P[k]; Rb=q2R(arr(p,'box_quat_xyzw',4)); Rr=q2R(arr(p,'robot_quat_xyzw',4))
    zb=Rb[:,:,2]; tiltb=np.rad2deg(np.arccos(np.clip(zb[:,2],-1,1)))
    # world z expressed in box frame
    wz_in_box = Rb[:,2,:]   # row 2 = world z in box coords
    tiltr=np.rad2deg(np.arccos(np.clip(Rr[:,2,2],-1,1)))
    print(k,'box world tilt deg mean %.2f std %.2f'%(tiltb.mean(),tiltb.std()), ' world-z in box frame mean', wz_in_box.mean(0).round(3), 'std', wz_in_box.std(0).round(3), ' robot tilt %.2f'%tiltr.mean())
    # check obs box_rot = Rr^T Rb
    Rrel=np.einsum('nji,njk->nik',Rr,Rb).reshape(-1,9); o=arr(p,'obs',46)
    print('   obs box_rot vs Rr^T Rb max diff', np.abs(Rrel-o[:,22:31]).max().round(4))
# counterfactual: tilt-free box_rot on target obs
X=Otg[::5].copy(); b=np.clip(fwd(W_orig,X),-1,1)
R=X[:,22:31].reshape(-1,3,3); yaw=np.arctan2(R[:,1,0],R[:,0,0])
Rf=np.zeros_like(R); Rf[:,0,0]=np.cos(yaw); Rf[:,0,1]=-np.sin(yaw); Rf[:,1,0]=np.sin(yaw); Rf[:,1,1]=np.cos(yaw); Rf[:,2,2]=1
Xm=X.copy(); Xm[:,22:31]=Rf.reshape(-1,9); d=np.clip(fwd(W_orig,Xm),-1,1)-b
print('tilt-free box_rot: mean|d|', np.abs(d).mean(0).round(3), ' p90|d|', np.percentile(np.abs(d),90,axis=0).round(3))
```