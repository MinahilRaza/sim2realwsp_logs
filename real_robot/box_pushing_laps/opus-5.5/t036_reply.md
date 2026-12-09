HYPOTHESIS: Goal-yaw crossings in the target are not slow coasting. They are fast kicks: the box yaw rate averages about 49°/s at the crossing (−9° → +9° within about 0.5 s), far more than the base can turn at its 0.15 rad/s (8.6°/s) limit. So the kicks come from fast arm sweeps or hand contact. They probably happen more often or hit harder on the robot because the slow, delayed base keeps the policy longer in its arm-extended sweep mode, and perhaps because the real box slides more easily.

The crossing profile shows the policy's wz command barely changes around the crossing, and forearm proximity is only about 0.44. The box flips through the goal yaw within about 0.5 s at up to 49°/s, which only an arm sweep or hand strike can produce. Next I'll find kick events in both environments (box yaw rate > 30°/s or box speed > 0.25 m/s over 0.1 s) and compare their rate per minute. For each kick I'll record the arm joint speeds (sh0, el0, el1 from arm_qd), the arm and base commands, and whether the forearm point was near. If target kicks are much more frequent per minute and coincide with fast sh0/el0 swings while the base is saturated, the excess box disturbances come from the arm-sweep pathway. That would point the fix toward how strongly the policy swings the arm relative to how fast the base can follow.

```python
def kicks(yr_deg, bs, thr_y=30, thr_v=0.25):
    k=(np.abs(yr_deg)>thr_y)|(bs>thr_v)
    L,s,e=runs(k); return s[L>=2]
rows=[]; feats={'train':[], 'target':[]}
for e_ in range(100):
    n=int(T['length'][e_]); t=np.arange(n)*0.02
    yr=np.degrees(yaw_rate(T['box_pose'][e_,:n,2],t)); bs=box_speed(T['box_pose'][e_,:n,:2],t)
    ks=kicks(yr,bs); o=T['obs'][e_,:n]; a=np.clip(T['actions'][e_,:n],-1,1); near=T['phases'][e_,:n,0]
    rows.append(dict(env='train',kicks_per_min=len(ks)/(n*0.02/60)))
    for i in ks:
        j=max(0,i-10); feats['train'].append(np.r_[np.abs(o[j:i+1,14:19]).max(0), a[j,:], near[j:i+1].max(), np.abs(T['forearm_force'][e_,j:i+1]).max()])
for k in range(16):
    p=P[k]; n=len(p); t=p.t.to_numpy(); yr=np.degrees(yaw_rate(p.box_yaw.to_numpy(),t)); bs=box_speed(cols(p,'box_pos',3)[:,:2],t)
    ks=kicks(yr,bs); o=G['obs'][k,:n]; a=np.clip(G['actions'][k,:n],-1,1); near=G['phases'][k,:n,0]
    rows.append(dict(env='target',kicks_per_min=len(ks)/(n*0.02/60)))
    for i in ks:
        j=max(0,i-10); feats['target'].append(np.r_[np.abs(o[j:i+1,14:19]).max(0), a[j,:], near[j:i+1].max(), np.nan])
kr=pd.DataFrame(rows); print(kr.groupby('env').kicks_per_min.describe().round(2))
cn=['qd_sh0','qd_sh1','qd_el0','qd_el1','qd_wr0','a_vx','a_vy','a_wz','a_sh0','a_sh1','a_el0','a_el1','a_wr0','near','ff']
for env in feats:
    F=pd.DataFrame(np.array(feats[env]),columns=cn); print(env,'n kicks',len(F)); print(F.median().round(2).to_dict())
```