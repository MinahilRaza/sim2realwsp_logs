HYPOTHESIS: the dominant failure mode in both environments is one jam. The hand reaches the handle area with a certain offset, the open-gripper hand is pressed against the lever (h2e ≈ (+0.02–0.03, −0.025–0.03, +0.016), commanded push of about 20 mm/step with the hand static), and the policy deadlocks with a7 negative; it occurs in 6/100 training episodes (all fail) and in target episodes 5 and 14, so a good fix should be about passing this region.

The stuck-window search is the clearest result so far. In training, six episodes (9, 11, 34, 49, 56, 78) show the same signature: fingers fully open, a7 ≈ −0.4, commanded push (+20, −21, +17) mm/step, hand speed about 0.1 mm/step. All six fail, which is exactly the 6% training failure rate. In the target, episodes 5 and 14 show it, but they are not the same episodes that deadlock in training, so which episode jams looks random, as if driven by small perturbations in the approach. Finger-0 lag is a secondary factor (ep 5 q0 = 0.022; ep 7 and 9 have q0 ≈ 0 for a while but recover). Next I'll compare the arrival state (first time the hand is within 4 cm of the handle after t=35) of the jammed episodes with the successful ones, using all 100 training and 20 target episodes. I'm looking for a feature (offset in y or z, speed, finger openings) that predicts the jam, which would tell me what the policy should do differently.

```python
import numpy as np, pandas as pd
rows=[]
def arrival_rows(O,A,tag,succ,jam_eps):
    for e in range(O.shape[0]):
        d=np.linalg.norm(O[e][:,F['handle_to_eef_pos']],axis=1)
        idx=np.where((d<0.04)&(np.arange(500)>=35))[0]
        if len(idx)==0: continue
        t=idx[0]; h=O[e,t,F['handle_to_eef_pos']]; v=np.linalg.norm(O[e,t,F['joint_vel']])
        ep=O[e][:,F['eef_pos']]; sp=np.linalg.norm(ep[t]-ep[t-1])*1e3
        rows.append(dict(env=tag,ep=e,t=t,hx=h[0],hy=h[1],hz=h[2],q0=O[e,t,60],q1=O[e,t,61],qv0=O[e,t,62],qv1=O[e,t,63],speed=sp,
                         jam=int(e in jam_eps),succ=int(succ[e]),hinge_door_rot=O[e,0,F['door_pos']][0]))
jam_tr=[9,11,34,49,56,78]; jam_tg=[5,14]
arrival_rows(tr['obs'],tr['actions'],'train',tr['success'],jam_tr); arrival_rows(O_tg,A_tg,'target',tg['success'],jam_tg)
df=pd.DataFrame(rows)
print(df.groupby(['env','jam'])[['t','hx','hy','hz','q0','q1','speed']].mean().round(4))
print('\njammed rows:\n',df[df.jam==1].round(4).to_string())
print('\ncorrelations of jam with arrival features (train100):')
d=df[df.env=='train']
for c in ['t','hx','hy','hz','q0','q1','qv0','qv1','speed']:
    print('  %-6s corr %.3f  jam mean %.4f  other mean %.4f'%(c,np.corrcoef(d[c],d.jam)[0,1],d[d.jam==1][c].mean(),d[d.jam==0][c].mean()))
# trajectory of h2e at later steps for jam vs non-jam: z and y path (mean) from arrival
def path(O,eps,t0s,K=(0,5,10,15,20,30)):
    out=[]
    for e,t0 in zip(eps,t0s):
        out.append([O[e,min(t0+k,499),F['handle_to_eef_pos']] for k in K])
    return np.array(out).mean(0)
dj=d[d.jam==1]; dn=d[d.jam==0]
print('\nmean h2e path from arrival (rows k=0,5,10,15,20,30) JAM:\n',path(tr['obs'],dj.ep.values,dj.t.values).round(3),'\nNON-JAM:\n',path(tr['obs'],dn.ep.values,dn.t.values).round(3))
```