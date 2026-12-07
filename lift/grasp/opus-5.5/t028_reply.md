HYPOTHESIS: The target cube is about 3× heavier. The policy's lift/hold commands include payload compensation sized for the light cube (so marginal lifts stall and holds sag), and its occasional "open" gripper commands during holds briefly loosen the grip, which lets a heavy cube creep down the fingers.

The gripper model is now clear: the finger target integrates sign(a7) in steps of about 0.2 of the full range per control step (sign-integrator with s = 0.2 fits free finger motion with R² = 0.975; direct mapping gives 0.42). Only the sign of a7 matters. While a7 stays positive the command saturates at fully closed (maximum squeeze). Each negative a7 step opens the finger target by ~4 mm and briefly cuts squeeze force, and it takes a positive step to restore it. Ep 15's lift had a7 positive throughout, so its grip was already maximal; grip firmness cannot explain that failure. It could still drive the slow creep in normal holds. I will reconstruct the gripper command c(t) (s = 0.2) for every hold and compare, between environments, the fraction of hold steps with a less-than-full grip and the creep rate (growth of eef−cube offset). If creep is faster where loosening steps are more frequent, a positive gripper bias while holding is a justified fix. If not, the grip is not the lever and I focus on payload compensation.

```python
def cmd_c(a7,s=0.2):
    c=0.0; out=np.zeros(len(a7))
    for t in range(len(a7)):
        c=np.clip(c+s*np.sign(a7[t]),-1,1); out[t]=c
    return out
rows=[]
for nm,O,A,n in [('train',Otr,Atr,100),('target',Otg,Atg,20)]:
    for i in range(n):
        cz=O[i,:,2]; up=np.where(cz>0.845)[0]
        if len(up)<200: continue
        t0=up[0]+20; seg=np.arange(t0,500)
        seg=seg[cz[seg]>0.84]
        if len(seg)<150: continue
        c=cmd_c(A[i,:,7]); off=O[i,:,47]-cz
        creep=np.polyfit(seg, off[seg],1)[0]*400*1000  # mm per 400 steps
        rows.append((nm,i,(A[i,seg,7]<0).mean(), (c[seg]<0.99).mean(), creep))
df=pd.DataFrame(rows,columns=['env','ep','frac_a7neg','frac_c_not_full','creep_mm_per400'])
print(df.groupby('env')[['frac_a7neg','frac_c_not_full','creep_mm_per400']].agg(['mean','std']).round(3))
for e in ['train','target']:
    d_=df[df.env==e]; print(e,'corr(frac_a7neg, creep) = %.2f'%np.corrcoef(d_.frac_a7neg,d_.creep_mm_per400)[0,1], 'n',len(d_))
print(df[df.env=='target'].round(3).to_string())
```