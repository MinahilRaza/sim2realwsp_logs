HYPOTHESIS: The carton is about 3.7 cm shorter (top at about 0.925 m instead of 0.961 m). The policy's gripper-close decision is tuned to the training carton's top, so in failed episodes the fingers commit to closing while the grip site is still at the top edge (rz about 0.06) and close on air. In successful episodes the gripper command happens to dither, the fingers stay partly open, and the hand keeps descending to rz about 0.03, where it grasps.

The step-by-step traces show the descent is not purely absolute: in training the hand stops at about 0.93 because the fingers make contact at rz about 0.052, 2.9 cm below the 16 cm carton's top. In target successes it keeps descending until contact at rz 0.028–0.032, which is again about 3 cm below the shorter carton's top. The decisive variable is when the gripper commits to closing. Next I will look at the failure moments (seeds 1, 4, 35, 37) frame by frame with the raw gripper pre-activation. I will test whether shifting the perceived carton centre down by 1.85 cm (a "virtual training carton" whose top matches the real top) flips those premature closes to "stay open". I will also check which input groups drive the gripper output at these frames. A grip pre-activation that goes negative under the shift at the premature-close frames would support an input-pathway fix. No change would mean the close decision is driven by proprioception or time-like features, and the fix has to target those.

```python
def pre_grip(obs): 
    x,p0,h0,p1,h1,out=policy_forward(W,obs); return out[...,7]
crit={1:(88,112),4:(92,112),35:(90,112),37:(None,None)}
for s in [1,4,35]:
    i=list(seeds_tg).index(s); t0,t1=crit[s]
    o=To[i,t0:t1]
    base=pre_grip(o); m1=pre_grip(cf(o,dz_milk=-0.0185)); m3=pre_grip(cf(o,dz_milk=-0.035)); p1=pre_grip(cf(o,dz_milk=+0.0185))
    print('seed',s)
    for k,t in enumerate(range(t0,t1,2)):
        kk=2*k
        print(f"  t{t} ez {o[kk,51]:.3f} rz {o[kk,51]-o[kk,9]:+.3f} fq {o[kk,60]:.3f} grip_out {base[kk]:+.2f} | milk-1.85 {m1[kk]:+.2f} | milk-3.5 {m3[kk]:+.2f} | milk+1.85 {p1[kk]:+.2f}")
# sensitivity of grip output to each field group at these critical frames: replace group by its value +/- 1 std (raw)
frames=np.concatenate([To[list(seeds_tg).index(s),95:108] for s in [1,4,35]])
sd=np.sqrt(NORM['obs_var']) if 'obs_var' in NORM else None
print(list(NORM.keys()))
```