HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm's velocity response is only ≈0.62× of training for the same commands (2-step dead time, half stiffness), so the cue fires too early and the coordination breaks.

The kinematic model is verified: joint positions integrate the velocities exactly by the trapezoid rule (q[t+1] = q[t] + 0.05·(v[t]+v[t+1])/2), and the Panda forward kinematics with the fitted base position (−0.5, −0.1, 0.912) and tool offset 0.0965 m reproduces the recorded grip-site position to 0.1 mm RMS. Next I fit and verify the orientation fields (eef_quat, eef_quat_site as fixed rotations of the FK flange frame) and the relative-position field milk_to_eef_pos = Rᵀ(milk − eef) with its one-step lag, plus the relative quaternion, so the surrogate can produce the full 64-d observation.

```python
def quat_to_R(q):  # x,y,z,w
    x,y,z,w=q; return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def R_to_quat(R):
    w=np.sqrt(max(0,1+R[0,0]+R[1,1]+R[2,2]))/2
    if w>1e-6:
        x=(R[2,1]-R[1,2])/(4*w); y=(R[0,2]-R[2,0])/(4*w); z=(R[1,0]-R[0,1])/(4*w)
    else:
        x=np.sqrt(max(0,1+R[0,0]-R[1,1]-R[2,2]))/2; y=(R[0,1]+R[1,0])/(4*x); z=(R[0,2]+R[2,0])/(4*x); w=(R[2,1]-R[1,2])/(4*x)
    return np.array([x,y,z,w])
# fit fixed offset rotations: R_obs = R_fl @ R_off  -> R_off = R_fl^T R_obs (average)
Qs = tr['obs'][:, :, 52:56].reshape(-1,4)[sel]; Qsite = tr['obs'][:, :, 56:60].reshape(-1,4)[sel]
Roff = np.mean([T[:3,:3].T@quat_to_R(q) for T,q in zip(Ts,Qs)],0); Roff_site = np.mean([T[:3,:3].T@quat_to_R(q) for T,q in zip(Ts,Qsite)],0)
u,s,vt=np.linalg.svd(Roff); Roff=u@vt; u,s,vt=np.linalg.svd(Roff_site); Roff_site=u@vt
print('R_off\n', np.round(Roff,3), '\nR_off_site\n', np.round(Roff_site,3))
err=[]; errs=[]
for T,q,qs in zip(Ts,Qs,Qsite):
    Rp = T[:3,:3]@Roff; err.append(np.abs(Rp-quat_to_R(q)).max()); errs.append(np.abs(T[:3,:3]@Roff_site-quat_to_R(qs)).max())
print('max rotation-matrix error eef_quat', np.round(np.max(err),4), 'site', np.round(np.max(errs),4))
# quaternion sign convention check: compare R_to_quat(Rp) with recorded q (sign)
signs=[np.sign(np.dot(R_to_quat(T[:3,:3]@Roff), q)) for T,q in zip(Ts[:200],Qs[:200])]; print('eef_quat sign agreement frac', np.mean(np.array(signs)>0), 'w>0 frac recorded', np.mean(Qs[:,3]>0))
signs=[np.sign(np.dot(R_to_quat(T[:3,:3]@Roff_site), q)) for T,q in zip(Ts[:200],Qsite[:200])]; print('site sign agreement frac', np.mean(np.array(signs)>0), 'w>0 frac', np.mean(Qsite[:,3]>0))
# milk_to_eef_pos check: obs[t,0:3] vs R(eef_quat[t-1])^T (milk[t-1]-eef[t-1])
e=0; errs=[]
for t in range(1,500):
    o=tr['obs'][e]; R=quat_to_R(o[t-1,52:56]); pred=R.T@(o[t-1,7:10]-o[t-1,49:52]); errs.append(np.abs(pred-o[t,0:3]).max())
print('milk_to_eef_pos lag-1 model max err', np.round(np.max(errs),5))
errs2=[]
for t in range(1,500):
    o=tr['obs'][e]; R=quat_to_R(o[t,52:56]); pred=R.T@(o[t,7:10]-o[t,49:52]); errs2.append(np.abs(pred-o[t,0:3]).max())
print('no-lag model max err', np.round(np.max(errs2),5))
```