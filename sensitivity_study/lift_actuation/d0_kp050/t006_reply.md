HYPOTHESIS: Halved joint stiffness (kp about 25) slows the arm by sqrt(2) while the gripper keeps its speed, and the slower joint velocities fed to the network also shift its closing decision: it closes about 4-7 mm higher and then descends less during closure, so the grasp is about 10 mm too high on the cube.

The closing step happens with the grip site 23 mm above the cube in the target versus 16-20 mm in training, and 6 steps later the gap is 16 mm versus 3-7 mm. Descent joint velocities are exactly 0.113 vs 0.158 rad/s (ratio 0.715 = 1/sqrt(2)), as a time-stretched plant predicts. The early closing itself must come from the network, since position, not velocity, is what differs in time, so I now test the velocity pathway with counterfactual inputs: feed target descent states with velocities multiplied by sqrt(2) (and accelerations by 2) and see whether the gripper command is delayed and how arm actions change. I also check this on training states by scaling velocities down by 1/sqrt(2): the prediction is that the gripper command rises earlier. If neither changes the gripper command, the early closing comes from position inputs or the joint angles and the velocity hypothesis is refuted.

```python
def cf(obs, sv=1.0, sa=1.0):
    o=np.array(obs,dtype=np.float64).copy()
    o[...,F['joint_vel']]*=sv; o[...,F['joint_acc']]*=sa
    return o
s2=np.sqrt(2)
rows=[]
for e in range(20):
    t=int(ctg[e][0])
    if np.isnan(t): continue
    for lab,sv,sa in (('orig',1,1),('v*s2',s2,1),('a*2',1,2),('both',s2,2)):
        W0=load_original('W0')
        ks=range(max(t-8,0),t+6)
        a7=[policy_act(W,cf(tg['obs'][e][k],sv,sa)[None])[0][7] for k in ks]
        # step at which command crosses 0
        c=next((i for i,x in enumerate(a7) if x>0),None)
        rows.append((int(tg['seed'][e]),lab,None if c is None else c-8, np.round(a7,2).tolist()))
import pandas as pd
df=pd.DataFrame(rows,columns=['seed','variant','cross_rel_close','a7(t-8..t+5)'])
print(df.groupby('variant')['cross_rel_close'].agg(lambda x: x.dropna().mean()))
for s in (3,4,12): 
    print(df[df.seed==s].to_string(index=False))
# training: scale vel down by 1/s2
rows=[]
for e in (0,1,2,5,10,20):
    t=int(ctr[e][0])
    for lab,sv in (('orig',1.0),('v/s2',1/s2)):
        a7=[policy_act(W,cf(tr['obs'][e][k],sv,1)[None])[0][7] for k in range(t-8,t+6)]
        c=next((i for i,x in enumerate(a7) if x>0),None); rows.append((e,lab,c-8 if c is not None else None))
print(pd.DataFrame(rows,columns=['ep','variant','cross'] ).pivot(index='ep',columns='variant',values='cross'))
```