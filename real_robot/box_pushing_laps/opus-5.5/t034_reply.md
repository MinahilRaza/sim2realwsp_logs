HYPOTHESIS: The ±0.15 clip (with extra latency) erases the policy's braking. As the box approaches the goal pose, the policy lowers its yaw and strafe commands from 0.3 toward about 0.15-0.25, but on the robot everything above 0.15 is executed as 0.15, so the robot keeps turning and pushing at full (target) speed. It overshoots, as seen in the 3-11 yaw-error sign reversals and about 50% reverse circling. A uniform 0.5 rescale of the velocity outputs would restore proportional braking.

The rollout 0 trace shows a steady push mode (vx ≈ +0.3, wz saturated, arm extended left) rotating the box 37° in 6 s through hand or wrist contact while the robot holds 1.22 m. The policy is executing its learned pattern, so what matters is how its command magnitudes are realized. Next I'll test the braking mechanism. As a function of the remaining error (corner_max and |yaw_err| bins), I'll compute what fraction of the policy's intended |vy| and |wz| falls in the 0.15-0.3 band, where the clip flattens deceleration, versus ≤ 0.15 or saturated. I'll do this both in training and in the target. If near-goal commands sit largely in the 0.15-0.3 band, the clip removes the policy's deceleration exactly where overshoot happens. If near-goal commands are mostly saturated anyway, this mechanism is weak and latency or contact physics dominate.

```python
def band_table(intended, cm, ye_deg, label):
    rows=[]
    for lo,hi in [(0,0.1),(0.1,0.2),(0.2,0.4),(0.4,10)]:
        m=(cm>=lo)&(cm<hi)
        if m.sum()<50: continue
        r=dict(env=label,cm_bin=f'{lo}-{hi}',n=m.sum())
        for j,nm in [(0,'vx'),(1,'vy'),(2,'wz')]:
            a=np.abs(intended[m,j])
            r[nm+'<=.15']=np.mean(a<=0.15); r[nm+'.15-.3']=np.mean((a>0.15)&(a<0.299)); r[nm+'sat']=np.mean(a>=0.299)
        rows.append(r)
    return rows
rows=[]
I=[];CM=[];YE=[]
for e in range(100):
    n=int(T['length'][e]); I.append(0.3*np.clip(T['actions'][e,:n,:3],-1,1)); CM.append(T['corner_error'][e,:n].max(1))
rows+=band_table(np.concatenate(I),np.concatenate(CM),None,'train')
I=[];CM=[]
for k in range(16):
    I.append(cols(P[k],'act_vel',3)); CM.append(P[k].corner_max.to_numpy())
rows+=band_table(np.concatenate(I),np.concatenate(CM),None,'target')
print(pd.DataFrame(rows).round(2).to_string())
```