HYPOTHESIS: the targeted gain reduction removes the delay-induced oscillation, but it may also slow the joints that perform a needed task (gripper yaw alignment to the randomly rotated cube), which would cost grasp quality.

The loop model reproduces the periods of the observed oscillation modes (7.8 and 13.7–17.6 steps vs observed 7.5 and 14.3) but does not reproduce the amplitude ratios (predicted wrist-velocity ratios 0.6–0.8 vs observed 1.7–1.9), so I take it as evidence for the mechanism, not as a quantitative predictor. Before committing, I need to check the side-effect risk: how much yaw correction the policy must do in the approach, which joints do it, and whether those joints' unclipped commands are large enough that a 0.6 scaling would slow alignment.

```python
def quat_yaw(q):   # q = (x,y,z,w) ; returns yaw about world z
    x,y,z,w=q[...,0],q[...,1],q[...,2],q[...,3]; return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
def wrap90(a): return (a+np.pi/4)%(np.pi/2)-np.pi/4
cy_tr=quat_yaw(O_tr[:,:,3:7]); ey_tr=quat_yaw(O_tr[:,:,48:52]); cy_tg=quat_yaw(O_tg[:,:,3:7]); ey_tg=quat_yaw(O_tg[:,:,48:52])
err_tr=wrap90(ey_tr-cy_tr); err_tg=wrap90(ey_tg-cy_tg)
print("yaw error (deg, mod 90) at t=0,40,80,120,160: train mean|err|",[round(float(np.degrees(np.abs(err_tr[:,t]).mean())),1) for t in (0,40,80,120,160)],"target",[round(float(np.degrees(np.abs(err_tg[:,t]).mean())),1) for t in (0,40,80,120,160)])
print("initial yaw error spread (deg, train):",np.degrees(err_tr[:,0]).std().round(1), "range",np.degrees(err_tr[:,0]).min().round(1),np.degrees(err_tr[:,0]).max().round(1))
# which joints respond to the initial yaw error? correlate mean unclipped action (t=0..60) with initial yaw error
A_unc_tr=act(Wd,O_tr[:, :, :].reshape(-1,60)).reshape(100,500,8)
for j in range(7):
    m=A_unc_tr[:,10:70,j].mean(1); print(f"joint {j}: corr(mean unclipped a over t=10-70, initial yaw err) {np.corrcoef(m,err_tr[:,0])[0,1]:+.2f}   slope {np.polyfit(err_tr[:,0],m,1)[0]:+.2f}  mean|a| {np.abs(A_unc_tr[:,10:70,j]).mean():.2f} frac |a_unc|>1.67: {np.mean(np.abs(A_unc_tr[:,10:70,j])>1.67):.2f}")
# alignment achieved at grasp (finger<0.03 first after t>40) vs yaw error: success relation in train
tg_idx=[]; 
for e in range(100):
    w=np.where((O_tr[e,:,56]<0.03)&(np.arange(500)>40))[0]; tg_idx.append(w[0] if len(w) else 499)
yaw_at_grasp=np.array([abs(np.degrees(err_tr[e,tg_idx[e]])) for e in range(100)])
print("yaw error at grasp (deg): train success mean %.1f, failures mean %.1f"%(yaw_at_grasp[tr['success']==1].mean(),yaw_at_grasp[tr['success']==0].mean()))
```