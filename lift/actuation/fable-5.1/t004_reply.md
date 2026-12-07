HYPOTHESIS: the target arm tracks joint-position commands more weakly (realised joint motion per command is ~0.65× that of training, and the gripper closes less), so the approach is slow and the grasp is late/weak.

The matched episode-0 trajectories show the target arm descending markedly slower (eef z 0.898 at step 80 vs 0.842 in training) with the same style of commands, and the gripper fingers in the target stall at qpos ≈0.029 instead of closing to ≈0.02 and below, so the realised motion per unit command is smaller for both arm and gripper. I will now quantify the tracking gain per joint more carefully (distribution of realised Δq / commanded Δq when the command is large), compare joint_vel/joint_acc observations, and measure the gripper closing speed under a[7]=+1 in free air in both environments. If the arm gain ratio is uniform across joints (~0.65) and the gripper also closes slower, the target likely has a weaker/more damped controller (e.g. lower kp or heavier load); the policy's fix would then be to command larger joint deltas (scale up the arm action outputs) and close the gripper harder/earlier.

```python
def ratios(d, eps, tmax=150, thr=0.3):
    obs = d['obs'][eps]; act = d['actions'][eps]
    jp = obs[:,:,10:17]
    dq = jp[:,1:,:] - jp[:,:-1,:]
    cmd = 0.05*act[:,:-1,:7]
    res=[]
    for j in range(7):
        m = np.abs(act[:,:-1,j][:,:tmax])>thr
        r = dq[:,:tmax,j][m]/cmd[:,:tmax,j][m]
        res.append((np.median(r), r.mean(), m.sum()))
    return res
print('joint: train median/mean/n | target median/mean/n')
rt = ratios(tr, slice(0,20)); rg = ratios(tg, slice(0,20))
for j in range(7):
    print(j, np.round(rt[j],3), np.round(rg[j],3))
# joint velocities magnitude
print('mean |joint_vel| train', np.abs(tr['obs'][:20,:150,31:38]).mean(axis=(0,1)).round(3))
print('mean |joint_vel| target', np.abs(tg['obs'][:20,:150,31:38]).mean(axis=(0,1)).round(3))
print('mean |joint_acc| train', np.abs(tr['obs'][:20,:150,38:45]).mean(axis=(0,1)).round(3))
print('mean |joint_acc| target', np.abs(tg['obs'][:20,:150,38:45]).mean(axis=(0,1)).round(3))
# gripper: closing speed when a7>0.9 and fingers free (qpos>0.03)
def grip_speed(d, eps):
    obs=d['obs'][eps]; act=d['actions'][eps]
    q=obs[:,:,56]; dq=q[:,1:]-q[:,:-1]; a=act[:,:-1,7]
    m=(a>0.9)&(q[:,:-1]>0.03)
    m2=(a<-0.9)&(q[:,:-1]<0.035)
    return dq[m].mean(), m.sum(), dq[m2].mean(), m2.sum()
print('grip close speed train', grip_speed(tr, slice(0,20)))
print('grip close speed target', grip_speed(tg, slice(0,20)))
```