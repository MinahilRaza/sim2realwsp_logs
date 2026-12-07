HYPOTHESIS: in the slow target arm the policy's gripper output a[7] turns positive 1–2 cm higher above the cube than in training (first a[7]>0 at mean g2c_z ≈ −0.027 vs −0.016), the integrating gripper then starts closing, and the policy's finger-state feedback stops the arm early; the premature positive a[7] is caused by target-specific descent features (lower joint velocities / different posture).

The data confirm that a[7]'s sign is what drives finger motion (closing per step is similar across |a[7]| bins) and that positive a[7] appears at higher g2c_z in the target (positive fraction 0.10/0.15/0.28 vs 0.03/0.04/0.16 in the −0.05…−0.02 bins). To find which inputs make a[7] go positive early, I now take every target descent step with a[7]>0 and g2c_z<−0.015 (premature close votes), find the training observation with the nearest g2c vector (where the training policy voted a[7]<0), and swap each field in turn; the field whose swap brings a[7] below zero in most cases is the responsible pathway. I will also check the pre-activation contribution of each input group to a[7] via the linearised path (W2·diag(1−h1²)·W1·diag(1−h0²)·W0) at these states, which gives the direction in input space that the policy uses.

```python
# collect premature close votes in target
votes=[]
for i in range(20):
    o=tg['obs'][i]; a=tg['actions'][i]
    for t in range(40,300):
        if o[t,56]>0.035 and a[t,7]>0 and o[t,9]<-0.015:
            votes.append((i,t))
print('n votes', len(votes))
# training pool: approach states (fingers open, t>40, t<200)
pool=[]; pool_obs=[]
for i in range(100):
    o=tr['obs'][i]; a=tr['actions'][i]
    for t in range(40,200):
        if o[t,56]>0.035 and a[t,7]<0:
            pool.append((i,t)); pool_obs.append(o[t])
pool_obs=np.array(pool_obs); print('pool size', len(pool))
res={f:[] for f in fields}; base=[]; matched=[]
for (i,t) in votes:
    o=tg['obs'][i,t]
    dist=np.linalg.norm(pool_obs[:,7:10]-o[7:10],axis=1)
    j=np.argmin(dist); ot=pool_obs[j]
    base.append(policy_act(W,o[None])[0,7]); matched.append(policy_act(W,ot[None])[0,7])
    for f in fields:
        oc=o.copy(); oc[OBS_FIELDS[f]]=ot[OBS_FIELDS[f]]
        res[f].append(policy_act(W,oc[None])[0,7])
base=np.array(base); matched=np.array(matched)
print('base mean a7 %.3f  matched-train mean a7 %.3f'%(base.mean(), matched.mean()))
for f in fields:
    r=np.array(res[f]); print('%-20s mean a7 %.3f  frac flipped negative %.2f'%(f, r.mean(), (r<0).mean()))
```