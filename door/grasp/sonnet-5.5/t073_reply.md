HYPOTHESIS: the training and target deadlock (hand wedged at h2e ≈ (+0.025, −0.027, +0.015) with fingers open) is decided earlier in the approach by how far the hand has advanced in y before its x alignment is done; if so it is a feature of the hand's approach path rather than of the finger state.

The unit decomposition shows that the far-approach closing drive in a7 is spread over dozens of saturated, bias-like units (top 10 sum 0.55, top 30 sum 1.18, individually ≤ 0.1), so there is no small set of units to retune for earlier opening. Opening wider or earlier is also not obviously safe: the six training deadlocks have fully open fingers (q0 = 0.04), so a wider gap may be part of the jam. I'm dropping the early-opening idea and will use the remaining checks on the deadlock itself, which is the biggest failure source in both environments (6/100 in training, 2/20 in the target). I'll record the state at the moment the hand's y error first falls below 2.7 cm (when the hand reaches the lever's y distance): h2e_x, h2e_z, finger openings and hand speed, for the jam episodes vs the passes, in both environments. If there is a clear separating feature (for example x not aligned by then), it identifies the cause.

```python
import numpy as np, pandas as pd
def ty_rows(O,A,tag,jam,succ):
    rows=[]
    for e in range(O.shape[0]):
        hy=O[e,:,11]; idx=np.where((hy>=-0.027)&(np.arange(500)>25))[0]
        if len(idx)==0: rows.append(dict(env=tag,ep=e,ty=-1,jam=int(e in jam),succ=int(succ[e]))); continue
        t=idx[0]; h=O[e,t,F['handle_to_eef_pos']]
        ep=O[e][:,F['eef_pos']]; sp=np.linalg.norm(ep[t]-ep[t-3])/3*1e3
        rows.append(dict(env=tag,ep=e,ty=t,hx=h[0],hz=h[2],q0=O[e,t,60],q1=O[e,t,61],speed=sp,a7=A[e,t,7],jam=int(e in jam),succ=int(succ[e]),
                         hx_t10=O[e,min(t+10,499),10],hy_t10=O[e,min(t+10,499),11],hz_t10=O[e,min(t+10,499),12]))
    return pd.DataFrame(rows)
Dtr=ty_rows(tr['obs'],tr['actions'],'train',[9,11,34,49,56,78],tr['success']); Dtg=ty_rows(O_tg,A_tg,'target',[5,14],tg['success'])
D=pd.concat([Dtr,Dtg]); print(D.groupby(['env','jam'])[['ty','hx','hz','q0','q1','speed','a7','hx_t10','hy_t10','hz_t10']].mean().round(4))
print('\njam rows:\n',D[D.jam==1].round(4).to_string())
d=D[(D.env=='train')&(D.ty>0)]
print('\ncorrelation with jam (train100):')
for c in ['ty','hx','hz','q0','q1','speed','a7','hx_t10','hz_t10']: print('  %-7s corr %+.3f | jam %.4f | pass %.4f'%(c,np.corrcoef(d[c],d.jam)[0,1],d[d.jam==1][c].mean(),d[d.jam==0][c].mean()))
# initial-state predictors: door placement/rotation and initial joint noise
init=lambda O,e: np.r_[O[e,0,F['door_pos']][:2],O[e,0,F['handle_pos']][:2],O[e,0,F['joint_pos']]]
Itr=np.array([init(tr['obs'],e) for e in range(100)]); jam=np.zeros(100); jam[[9,11,34,49,56,78]]=1
names_=['door_x','door_y','handle_x','handle_y']+['q%d'%i for i in range(7)]
print('\ninitial-state correlation with jam (train100):'); print({n:round(np.corrcoef(Itr[:,i],jam)[0,1],2) for i,n in enumerate(names_)})
rot=np.arctan2(Itr[:,3]-Itr[:,1],Itr[:,2]-Itr[:,0]); print('handle-door bearing corr with jam %.2f'%np.corrcoef(rot,jam)[0,1], ' jam eps bearing',rot[jam==1].round(3),' mean all',rot.mean().round(3))
```