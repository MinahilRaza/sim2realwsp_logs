HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. The policy descends to a learned grasp height (~5.3 cm above the carton centre) and holds there only while it senses fingers closing at training speed. In the target, the slow closing (≈-0.01 to -0.02 m/s) does not hold it, so it lifts at the grasp height ~2-3 steps earlier than in training, with the fingers still 0.065 m apart, and closes above the carton.

The side-by-side of seed 9 makes the mechanism concrete. Both environments stop descending at the same height (0.053-0.054). In training the fingers are still closing there at ~0.06 m/s, the policy's intent is strongly "descend" (dz -37 to -57 mm/step) so the hand holds, and it lifts once the fingers stop on the carton (step 73, w = 0.0505). In the target, at the same height (steps 69-72) the intent is already "lift" (dz +6 to +16), the hand rises 5 cm, and the fingers close in the air. Fix A should restore the training-like "descend/hold" intent at exactly these states, steps 66-72 of seed 9, before the trajectories diverge. I'll check that, and the same per-step comparison for the other grasp failures at the step where the hand first reaches grasp height with the fingers still open.

```python
e=int(np.where(tg_seed==9)[0][0])
for t in range(64,76):
    o=O_tg[e,[t,t+1]]
    dO,_=intent_of(o,W_orig); dA_,_=intent_of(o,WA)
    print(t,'w %.4f v %.4f'%(W_tg[e,t],O_tg[e,t,62]),'| orig dy %5.1f dz %5.1f | A dy %5.1f dz %5.1f'%(dO[0,1],dO[0,2],dA_[0,1],dA_[0,2]))
# generic: for each target episode, step where hand first stops descending at grasp height (vz>=0 after descent) while w>0.052
rows=[]
for e in range(20):
    t0=final_close(A_tg,e)
    for t in range(t0-5,t0+30):
        vz=(O_tg[e,t+1,51]-O_tg[e,t,51])*1000
        if vz>=0 and (O_tg[e,t,51]-O_tg[e,t,9])<0.075 and W_tg[e,t]>0.052:
            ts=[t-2,t-1,t]
            dO,_=intent_of(O_tg[e,ts],W_orig); dA_,_=intent_of(O_tg[e,ts],WA)
            rows.append((tg_seed[e],bool(tg['success'][e]),t,round(W_tg[e,t],4),round(O_tg[e,t,62],4),dO[:,2].mean().round(1),dA_[:,2].mean().round(1),dO[:,1].mean().round(1),dA_[:,1].mean().round(1)))
            break
print(pd.DataFrame(rows,columns=['seed','succ','t_stop','w','v','dz_orig','dz_A','dy_orig','dy_A']).to_string(index=False))
```