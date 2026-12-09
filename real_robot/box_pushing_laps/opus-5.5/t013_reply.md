HYPOTHESIS: The observation is built correctly on the robot, so the gap is on the actuation side. Confirmed so far: the base velocity command is clipped to ±0.15 (training passes up to about 0.33) and reaches the robot with 2-4 times more latency; the arm's tracking still needs checking.

Every observation field I could reconstruct from the robot logs (base velocities, gravity, arm q/qd, last_action, yaw-error features, goal_rel in base frame) matches exactly, so the inputs are not the problem. Next I'll check arm actuation the same way as base velocity: lag and gain of measured arm_q against the commanded arm target per joint, target (act_arm → arm_q) vs training (arm_target_rel + stow → arm_q). I'll also look at whether the arm reaches the commanded range: the share of steps where arm targets differ from measured by more than 0.2 rad. If arm tracking matches training, the base velocity clip and latency are the whole actuation gap and the fix should focus on the policy's base-velocity outputs.

```python
# training arm targets relative to stow pose: need stow; infer offset from steady state arm_q - arm_target_rel
res=[]
for k,(p,c) in enumerate(zip(P,C)):
    tgt=cols(p,'act_arm',6); aq=cols(c,'arm_q',7)[:,:6]; ref=cols(c,'wrapper_out.arm_ref',7)[:,:6]
    r=dict(k=k)
    for j,nm in enumerate(['sh0','sh1','el0','el1','wr0']):
        L,g,rr=gain_lag(tgt[:,j]-np.nanmean(tgt[:,j]), aq[:,j]-np.nanmean(aq[:,j])); r[nm+'_lag']=L; r[nm+'_g']=round(g,2)
        r[nm+'_err']=round(np.nanmedian(np.abs(tgt[:,j]-aq[:,j])),3)
    res.append(r)
print(pd.DataFrame(res).to_string())
rt=[]
for e in range(100):
    n=int(T['length'][e]); at=T['arm_target_rel'][e,:n]; aq=T['arm_q'][e,:n]; a=np.clip(T['actions'][e,:n,3:8],-1,1)
    tgt=PUSH[:5]+a*np.array([0.6,0.6,0.8,0.8,0.6])
    r=dict(e=e)
    for j,nm in enumerate(['sh0','sh1','el0','el1','wr0']):
        L,g,rr=gain_lag(tgt[:,j]-tgt[:,j].mean(), aq[:,j]-aq[:,j].mean()); r[nm+'_lag']=L; r[nm+'_g']=g
        r[nm+'_err']=np.median(np.abs(tgt[:,j]-aq[:,j]))
    rt.append(r)
print(pd.DataFrame(rt).median().round(3).to_string())
print('arm_target_rel - target offset (train e0):', np.round(np.nanmedian(T['arm_target_rel'][0,:500,:5]-(PUSH[:5]+np.clip(T['actions'][0,:500,3:8],-1,1)*np.array([0.6,0.6,0.8,0.8,0.6])),axis=0),3))
```