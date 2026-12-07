HYPOTHESIS: the target arm (and gripper) respond more weakly to the same commands — realised joint motion per command is ~0.7× and joint accelerations ~0.45× of training — consistent with a lower controller gain or higher damping, so the approach is slow and the grasp is weaker/later, causing drops.

The tracking ratio dq/cmd for the main joints (1 and 3) falls from 0.16 to 0.11, joint accelerations halve, and the free-air gripper closing speed drops from 2.2 to 1.7 mm/step. For a critically damped joint PD with inertia decoupling the steady-state ratio is ≈ (kp/kd)·dt = sqrt(kp)/2·dt, so the target looks like kp≈20–25 instead of 50 (or equivalently a shorter effective time per step). Now I want to (a) fit a simple per-joint linear response model v_{t+1} = α v_t + β·cmd_t to both environments to pin down the change (gain vs. damping vs. timestep), (b) look at the failure episodes (2, 4, 15, 1) to see whether they fail by slow approach, by a slipping grasp, or by the gripper command flipping, and (c) measure how saturated the policy's arm actions are (if they are already at ±1 during approach, simply scaling outputs will not speed up the approach).

```python
def fit_resp(d, eps, tmax=200):
    obs=d['obs'][eps]; act=d['actions'][eps]
    jp=obs[:,:,10:17]; v=jp[:,1:,:]-jp[:,:-1,:]   # per-step displacement
    cmd=0.05*act[:,:,:7]
    res=[]
    for j in range(7):
        # v_{t+1} = alpha v_t + beta cmd_{t+1}   (cmd issued at step t+1 acts on displacement t+1->t+2)
        X=np.stack([v[:,:tmax-2,j].ravel(), cmd[:,1:tmax-1,j].ravel()],1); y=v[:,1:tmax-1,j].ravel()
        coef,_,_,_=np.linalg.lstsq(X,y,rcond=None)
        res.append(coef)
    return np.array(res)
ft=fit_resp(tr, slice(0,100)); fg=fit_resp(tg, slice(0,20))
print('joint  train alpha beta | target alpha beta | steady gain beta/(1-alpha)')
for j in range(7):
    print(j, ft[j].round(3), fg[j].round(3), (ft[j,1]/(1-ft[j,0])).round(3), (fg[j,1]/(1-fg[j,0])).round(3))
# saturation of arm actions during approach (before first lift)
A=tr['actions'][:20,:100,:7]; B=tg['actions'][:,:140,:7]
print('train frac |a|>0.95 per joint', (np.abs(A)>0.95).mean(axis=(0,1)).round(2))
print('target frac |a|>0.95 per joint', (np.abs(B)>0.95).mean(axis=(0,1)).round(2))
print('train mean |a| per joint', np.abs(A).mean(axis=(0,1)).round(2))
print('target mean |a| per joint', np.abs(B).mean(axis=(0,1)).round(2))
```