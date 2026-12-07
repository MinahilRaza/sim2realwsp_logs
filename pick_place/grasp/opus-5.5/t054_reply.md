HYPOTHESIS: The target gripper's ramp is about 3x slower in both directions. In the original policy the slowly closing fingers read as nearly stopped, so lift starts during closing. Fix A, the velocity recalibration, blocks this only in part: some premature lifts appear to come from a second trigger.

In run 52, at the step whose action started the observed lift, Fix A (k=3.05) gives dz<0 in 12 of 20 target episodes. The original gives 7 of 20. The result holds for k in 2-4, so it is not tied to the exact value. Some of the remaining positive cases are at contact width (≤0.053: seeds 2, 5, 11, 22), where lifting is legitimate. Seeds 3, 7, 8 and 9 still lift at widths of 0.063-0.071, with fingers closing at full target speed (perceived under Fix A as about -0.12 m/s, a training-like value). Something other than finger velocity starts these lifts.

I will localise it with temporal group swaps under Fix A. The previous step t-1 commanded a descent. For each feature group, I take its values from t-1 and put them into the state at t. A group whose swap flips dz back to negative is the trigger. If it is joint_vel or joint_acc, that is the self-sustaining arm momentum from the oscillating intent, not an environment effect. If it is gripper width or milk-relative pose, the policy may be reading "fingers nearly closed" from a width/time cue that the slow ramp also distorts.

```python
def dz_of(W, obs):
    a=acts(W,obs); Jb=jac_batch(obs[:,14:21].astype(np.float64))
    return np.einsum('nij,nj->ni',Jb,0.05*np.clip(a[:,:7],-1,1))[:,2]*1000
for s,t in [(3,148),(7,76),(8,60),(9,70),(22,80),(0,78),(10,62)]:
    e=int(np.where(seeds_tg==s)[0][0]); o=tg['obs'][e]
    base=dz_of(Wc,o[t:t+1])[0]; prev=dz_of(Wc,o[t-1:t])[0]
    out={'base':round(float(base),1),'prev':round(float(prev),1)}
    for g,idx in groups.items():
        oo=o[t].copy(); oo[idx]=o[t-1][idx]; out[g]=round(float(dz_of(Wc,oo[None])[0]),1)
    dv=np.round((o[t,35:42]-o[t-1,35:42]),2)
    print(s,t,out); print('    djv',dv.tolist(),'jv',np.round(o[t,35:42],2).tolist())
```