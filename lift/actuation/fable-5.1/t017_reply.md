HYPOTHESIS: in the slow target arm the policy reaches the final-approach height with a different lateral alignment/posture and starts correcting with joints 2/6 (a[2] → −1) while still ~2 cm above the cube; the resulting negative joint-2 velocity is a cue the policy associates with the last alignment before grasping, so a[7] turns positive and the fingers close too high.

During the pure descent the velocity pattern is just 0.73× that of training for all joints, so the joint-2 velocity anomaly at the premature-close votes comes from the policy's own commands at the end of the descent (a[2] = −1 at t≈100–120 in target ep 0 vs ≈0 in training). I now compare the lateral gripper-to-cube errors (x, y) along the descent and at the first positive a[7] in both environments, and run the field-swap attribution for a[2] at the target states where it commands a[2] < −0.5 with fingers still open, to see what triggers that command (position pattern vs velocity). If the lateral error at a given height is systematically larger in the target, the slow arm leaves the approach misaligned and the lateral correction is the proximate trigger; the fix should then target the velocity cue the gripper decision relies on.

```python
def lateral_at(d,i,t): o=d['obs'][i,t]; return o[7],o[8]
print('ep: lateral g2c (x,y) at g2cz=-0.03 crossing  train | target ; at first a7>0 train|target')
def t_at_height(d,i,h=-0.03):
    o=d['obs'][i]
    for t in range(30,499):
        if o[t,9]>h: return t
    return -1
for i in range(20):
    t1=t_at_height(tr,i); t2=t_at_height(tg,i)
    f1=first_close_height(tr,i)[0]; f2=first_close_height(tg,i)[0]
    print(i, np.round(lateral_at(tr,i,t1),3), np.round(lateral_at(tg,i,t2),3), '|', np.round(lateral_at(tr,i,f1),3), np.round(lateral_at(tg,i,f2),3))
# a2 attribution at target states with a2<-0.5, fingers open, t in 60..200
st=[(i,t) for i in range(20) for t in range(60,200) if tg['obs'][i,t,56]>0.035 and tg['actions'][i,t,2]<-0.5]
print('n states', len(st))
pool2=[]; pool2_obs=[]
for i in range(100):
    o=tr['obs'][i]
    for t in range(40,200):
        if o[t,56]>0.035: pool2.append((i,t)); pool2_obs.append(o[t])
pool2_obs=np.array(pool2_obs)
O2=np.array([tg['obs'][i,t] for (i,t) in st]); M2=[]
for o in O2:
    j=np.argmin(np.linalg.norm(pool2_obs[:,7:10]-o[7:10],axis=1)); M2.append(pool2_obs[j])
M2=np.array(M2)
print('base a2 %.2f matched train a2 %.2f'%(policy_act(W,O2)[:,2].mean(), policy_act(W,M2)[:,2].mean()))
for f in fields:
    Oc=O2.copy(); Oc[:,OBS_FIELDS[f]]=M2[:,OBS_FIELDS[f]]
    print('%-20s swapped a2 %.2f'%(f, policy_act(W,Oc)[:,2].mean()))
```