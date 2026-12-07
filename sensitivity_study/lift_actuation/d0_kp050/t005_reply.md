HYPOTHESIS: The joint controller has half the stiffness (kp about 25, critically damped), which makes the arm run about sqrt(2) slower in time; the gripper is not slowed, so it closes while the fingers are still too high on the cube (grip site 13-25 mm above the cube centre instead of 2-11 mm), and the cube is lifted low or slips out.

kp = 25 fits alpha and beta, and the held-phase unexplained acceleration on joint 1 is 0.065-0.067 rad/s^2 in both environments, so I see no sign of a heavier cube. The timelines show the real failure: gripper height at hold is similar to training (0.858-0.865 vs 0.870), but the grip site sits 13-27 mm from the cube centre, so the cube hangs lower by that amount and tends to slip. A critically damped controller with halved kp is the training dynamics with time stretched by sqrt(2), and the gripper is unchanged, so closing is relatively early. I will look at the window around the closing command in training and target (grip-site height, descent speed, action, finger gap), and measure how the action depends on the joint-velocity and joint-acceleration inputs, since these are the inputs a stretched time scale would distort. If the gripper closes at a larger height above the cube in the target while descent speed is lower, the hypothesis holds; if closing happens at the same relative height, the cause is elsewhere.

```python
def closing_stats(d, ii):
    R=[]
    for e in ii:
        o=d['obs'][e]; a=d['actions'][e]
        g=o[:,F['gripper_to_cube_pos']]; ez=o[:,F['eef_pos']][:,2]
        # first step at which gripper command is >0 while near the cube laterally and above
        near=(np.abs(o[:,F['gripper_to_cube_pos']]).max(1)<0.06)
        c=[t for t in range(1,499) if a[t,7]>0 and near[t]]
        if not c: R.append([np.nan]*8); continue
        t=c[0]
        R.append([t, ez[t]-o[t,2], o[t,F['joint_vel']][1], o[t,F['joint_vel']][3], a[t,1],a[t,3], o[t,F['gripper_qpos']][0]*2, ez[min(t+6,499)]-o[min(t+6,499),2]])
    return np.array(R)
ctr=closing_stats(tr,range(100)); ctg=closing_stats(tg,range(20))
cols='t_close, eefz-cubez at close, j1 vel, j3 vel, a1, a3, finger gap, eefz-cubez 6 steps later'
print(cols)
print('train median',np.nanmedian(ctr,0)); print('target median',np.nanmedian(ctg,0))
print('train matched to target seeds',np.nanmedian(ctr[idx],0))
print('target per episode (success then fail)')
for e in np.argsort(~tg['success']): print(int(tg['seed'][e]),bool(tg['success'][e]),np.round(ctg[e],4),'| TR',np.round(ctr[idx[e]],4))
# timeline of one failure and one success around closing
for e in (3,12,4):
    t=int(ctg[e][0]); o=tg['obs'][e]; a=tg['actions'][e]
    print('seed',tg['seed'][e],'tgt close step',t)
    for k in range(t-6,t+10,2):
        print('   t%3d relz %+.4f grip cmd %+.2f fingers %.4f  vel j1 %+.3f j3 %+.3f  a1 %+.2f a3 %+.2f  cubez %.4f'%(k,o[k,F['eef_pos']][2]-o[k,2],a[k,7],o[k,F['gripper_qpos']][0],o[k,F['joint_vel']][1],o[k,F['joint_vel']][3],a[k,1],a[k,3],o[k,2]))
# input standardisation for vel/acc, and column norms of W0 for them
mean=NORM['obs_mean'] if isinstance(NORM,dict) else None
print(type(NORM), list(NORM.keys()) if isinstance(NORM,dict) else '')
```