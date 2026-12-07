HYPOTHESIS: Something in the joint dynamics has changed (initial observations are identical and the policy reproduces recorded actions exactly), so the arm lifts less and more slowly: final cube height is about 1-2 cm lower in every target episode.

Recorded actions match the policy to 3e-8 and the initial observations are identical, so the observation and action logging is intact. The target final heights are 0.845-0.859 in successes against 0.854-0.869 in training, and failures sit just under 0.84, which suggests that the arm droops or under-tracks. Next I compare the single-step dynamics: for each joint, the response of joint_pos and joint_vel over one step against action and state, and steady-state sag (action at rest late in the episode). If it is a gain or load change, the velocity response per unit action will differ by joint; if it is a gravity or payload change, I expect a constant offset dependent on configuration; if it is friction, small actions should give no motion. I also check the first few steps, where matched episodes start from the same state with the same action.

```python
np.set_printoptions(precision=4, suppress=True, linewidth=180)
F=OBS_FIELDS
idx=np.array([int(np.where(tr['seed']==s)[0][0]) for s in tg['seed']])
print('env:', tr['env'], tg['env'])
# matched first steps: same state, same first action
for e in (0,3,10):
    print('seed',tg['seed'][e])
    for t in range(0,5):
        print(t,'a tr',tr['actions'][idx[e],t],'\n  a tg',tg['actions'][e,t])
        print('   qvel next tr',tr['obs'][idx[e],t+1,F['joint_vel']],'\n   qvel next tg',tg['obs'][e,t+1,F['joint_vel']])
# one-step regressions per joint: dq over a step vs (a, qvel, qvel of other joints..)
def onestep(d):
    q=d['obs'][:,:,F['joint_pos']]; v=d['obs'][:,:,F['joint_vel']]; a=d['actions'][:,:,:7]
    dq=(q[:,1:]-q[:,:-1]); dv=v[:,1:]-v[:,:-1]
    return q[:,:-1].reshape(-1,7),v[:,:-1].reshape(-1,7),a[:,:-1].reshape(-1,7),dq.reshape(-1,7),dv.reshape(-1,7)
for n,d in (('train',tr),('target',tg)):
    q,v,a,dq,dv=onestep(d)
    print(n)
    for j in range(7):
        X=np.c_[a[:,j],v[:,j],np.ones(len(a))]
        c,_,_,_=np.linalg.lstsq(X,dq[:,j],rcond=None); r=dq[:,j]-X@c
        print(j,'dq: per a %.4f per v %.4f const %.5f  resid sd %.5f  (dq sd %.5f)'%(c[0],c[1],c[2],r.std(),dq[:,j].std()))
# late steady state
for n,d,ii in (('train',tr,idx),('target',tg,np.arange(20))):
    o=d['obs'][ii,400:]; a=d['actions'][ii,400:]
    print(n,'late mean action',a.mean((0,1)),' late |qvel| mean',np.abs(o[:,:,F['joint_vel']]).mean((0,1)))
    print('   late q',o[:,:,F['joint_pos']].mean((0,1)), ' frac grip>0', (a[:,:,7]>0).mean(), 'fingers', o[:,:,F['gripper_qpos']].mean((0,1)))
```