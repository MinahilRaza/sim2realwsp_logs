HYPOTHESIS: the target environment runs the same controller for a shorter physical time per policy step (or at lower gain), so the arm covers less distance per step; the policy's velocity-conditioned grasp timing (swapping joint_vel to training values drops a[7] from 0.68 to 0.32) then fires at the wrong height.

The counterfactual swap shows the close decision is strongly driven by joint_vel (and somewhat by joint_acc/eef_quat), not by the position fields. Strikingly, the plateau joint velocity during descent is 0.114 rad/s in both environments, yet the target arm moves less per step — this suggests the physical time per control step is shorter in the target (the velocity observation is per second, the displacement is per step). I will test this directly by comparing the finite-difference joint displacement per step with joint_vel·0.05 in both environments: if the target ratio is ≈0.7 while training is ≈1, the control period changed (e.g. 20→~28 Hz), which would also explain the uniformly slower gripper closing and the halved joint_acc (if acc is a finite difference over a different dt). This would refute the "lower kp" explanation and sharpen the fix: the policy must anticipate less motion per step.

```python
def dt_est(d, eps, tmax=150):
    obs=d['obs'][eps]
    jp=obs[:,:,10:17]; dq=jp[:,1:,:]-jp[:,:-1,:]
    jv=obs[:,:-1,31:38]; jv2=obs[:,1:,31:38]
    out=[]
    for j in range(7):
        x=jv[:,:tmax,j].ravel(); x2=jv2[:,:tmax,j].ravel(); y=dq[:,:tmax,j].ravel()
        m=np.abs(x)>0.02
        out.append(((y[m]/x[m]).median() if hasattr(y,'median') else np.median(y[m]/x[m]), np.median(y[m]/x2[m])))
    return np.array(out)
print('implied dt per joint (dq/jv_t, dq/jv_t+1): train\n', dt_est(tr, slice(0,100)).round(4))
print('target\n', dt_est(tg, slice(0,20)).round(4))
# gripper: dq_grip / gripper_qvel
def dt_grip(d, eps):
    obs=d['obs'][eps]; q=obs[:,:,56]; dq=q[:,1:]-q[:,:-1]; v=obs[:,:-1,58]; v2=obs[:,1:,58]
    m=np.abs(v)>0.01
    return np.median(dq[m]/v[m]), np.median(dq[m]/v2[m])
print('gripper implied dt train', np.round(dt_grip(tr, slice(0,100)),4), 'target', np.round(dt_grip(tg, slice(0,20)),4))
# joint acc vs finite diff of joint vel
def acc_check(d, eps, tmax=150):
    obs=d['obs'][eps]; jv=obs[:,:,31:38]; dv=jv[:,1:,:]-jv[:,:-1,:]; ja=obs[:,1:,38:45]
    m=np.abs(ja[:,:tmax])>0.1
    return np.median((dv[:,:tmax][m]/ja[:,:tmax][m]))
print('dv/acc implied dt: train', acc_check(tr, slice(0,100)).round(4), 'target', acc_check(tg, slice(0,20)).round(4))
# velocity time series joint 1 ep0
print('train jv1', tr['obs'][0,0:100:5,32].round(3))
print('target jv1', tg['obs'][0,0:100:5,32].round(3))
print('train dq1*20', (20*(tr['obs'][0,1:101:5,11]-tr['obs'][0,0:100:5,11])).round(3))
print('target dq1*20', (20*(tg['obs'][0,1:101:5,11]-tg['obs'][0,0:100:5,11])).round(3))
```