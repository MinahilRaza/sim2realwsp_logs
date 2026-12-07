HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. Grasp failures happen when the arm starts carrying while the fingers are still ~0.05-0.07 m apart; fix A (finger-velocity recalibration) suppresses part of this premature carry by restoring the policy's "fingers still moving → keep descending" reading.

The constructed sequences show the residual pre-contact carry under fix A is a slow drift (10-18 mm/step intended, about 2-3 mm/step actual) rather than the 35-65 mm/step full carry. Where the original policy carries hard early (seeds 7, 22: ~30 mm/step), fix A roughly halves it. Comparing target successes and failures, width at carry onset alone doesn't separate them (successes 0.046-0.064 m, grasp failures 0.050-0.071 m), so even a few steps' delay could rescue several episodes. I'll now measure, on the recorded target trajectories, whether fix A refuses the original carry at its onset. For each episode I'll take the two-step-averaged intent at the original carry onset and the two preceding steps, flag where the original commands carry (dy > 15) but fix A does not, and record the width there. Many episodes where fix A withholds the carry at w > 0.05 would support it; few or none would mean it is too weak.

```python
rows=[]
for e in range(20):
    f,c,wc,st,wst=classify(O_tg,A_tg,tg['phases'],e,otg_[e])
    if c is None: continue
    for t in [c-2,c-1,c,c+1]:
        dO,_=intent_of(O_tg[e,[t,t+1]],W_orig); dA_,_=intent_of(O_tg[e,[t,t+1]],WA)
        rows.append((tg_seed[e],bool(tg['success'][e]),t-c,round(W_tg[e,t],4),dO.mean(0)[1].round(1),dA_.mean(0)[1].round(1),dO.mean(0)[2].round(1),dA_.mean(0)[2].round(1)))
dfo=pd.DataFrame(rows,columns=['seed','succ','rel','w','dyO','dyA','dzO','dzA'])
print(dfo[dfo.rel.isin([-1,0])].to_string(index=False))
m=dfo.rel.isin([-1,0])
print('mean dy orig %.1f  A %.1f ; mean dz orig %.1f A %.1f'%(dfo[m].dyO.mean(),dfo[m].dyA.mean(),dfo[m].dzO.mean(),dfo[m].dzA.mean()))
print('frac states where orig carries (dy>15) but A does not:', ((dfo[m].dyO>15)&(dfo[m].dyA<=15)).mean().round(2), ' orig carries frac', (dfo[m].dyO>15).mean().round(2),' A carries frac',(dfo[m].dyA>15).mean().round(2))
```