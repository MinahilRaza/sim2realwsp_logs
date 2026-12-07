HYPOTHESIS: The target environment applies each action about 3 control steps (150 ms) late, with zero motion until t=3, and the arm also seems to respond about 20% more weakly; the PPO policy assumes immediate, full-strength response and reacts to stale state.

Run 2 showed that joint positions and velocities stay frozen for the first 3 steps in the target, while the gripper velocity is only -0.0007. At t=4 the motion looks like train t=1, which is the signature of a 3-step pure action delay. The joint velocity at t=4 is about 0.785 times the train t=1 value and roughly uniform across joints, yet the gripper velocity is not reduced. A fractional delay would have reduced both, so this hints at a lower arm gain, higher damping, friction, or lower command scale. I will now fit linear one-step models v_{t+1} from (v_t, a_{t-k}) for each lag k in train and target, and compare the best lag, the action coefficient, and the per-step velocity decay. I will also fit the free-space hold phase and the gripper response. A 3-step delay would give a best lag of 3 in target and 0 in train. A changed scale would lower the action coefficient only, whereas extra damping would change the decay.

```python
F = OBS_FIELDS
OTa, OGa = tr['obs'].astype(float), tg['obs'].astype(float)
ATa, AGa = tr['actions'].astype(float), tg['actions'].astype(float)
def fit(O,A,j,k,T0=0,T1=60):
    # v_{t+1} = c0 + c1 v_t + c2 a_{t-k}, only steps t>=max(k,T0)
    v=O[:,:,F['joint_vel']][:,:,j]; a=A[:,:,j]
    t=np.arange(max(k,T0),T1)
    X=np.stack([v[:,t].ravel(), a[:,t-k].ravel(), np.ones(v[:,t].size)],1); y=v[:,t+1].ravel()
    c,res,_,_=np.linalg.lstsq(X,y,rcond=None); r=y-X@c
    return c, 1-r.var()/y.var()
print('early phase t<60: R2 by lag k for each joint')
for j in range(7):
    print('joint',j,'train',[round(fit(OTa,ATa,j,k)[1],4) for k in range(6)],'target',[round(fit(OGa,AGa,j,k)[1],4) for k in range(8)])
print('coefs (vdecay, gain, const): train lag0 / target lag3')
for j in range(7):
    print(j, 'train', fit(OTa,ATa,j,0)[0], 'target', fit(OGa,AGa,j,3)[0])
# first response: v at t=1 (train) vs t=4 (target) vs a0, per joint regression slope through the episodes
print('slope of first response on a0 (train t=1, target t=4) and intercepts')
for j in range(7):
    a0=ATa[idx,0,j]; a0g=AGa[:,0,j]
    vt=OTa[idx,1][:,F['joint_vel']][:,j]; vg=OGa[:,4][:,F['joint_vel']][:,j]
    st=np.polyfit(a0,vt,1); sg=np.polyfit(a0g,vg,1)
    print(j,'train slope %.4f int %.4f'%tuple(st),'target slope %.4f int %.4f'%tuple(sg),'ratio %.3f'%(sg[0]/st[0]), 'spread a0 %.2f'%a0.std())
# is the t=3 hold exactly zero motion? gripper
print('max |dq| target t<=3', np.abs(OGa[:,3,F['joint_pos']]-OGa[:,0,F['joint_pos']]).max(), 'gripper qpos change', np.abs(OGa[:,3,F['gripper_qpos']]-OGa[:,0,F['gripper_qpos']]).max())
# gripper: finger velocity vs sign of a7
for nm,O,A,k in [('train',OTa,ATa,0),('target',OGa,AGa,3)]:
    q=O[:,:,56]; dq=np.diff(q,axis=1)
    s=np.sign(A[:,:,7])
    t=np.arange(10,40)
    print(nm,'gripper dq vs sign(a7_{t-k}) in t 10..40: open(-1) mean dq %.5f close(+1) mean dq %.5f'%(dq[:,t][s[:,t-k]<0].mean(), dq[:,t][s[:,t-k]>0].mean() if (s[:,t-k]>0).any() else np.nan))
```