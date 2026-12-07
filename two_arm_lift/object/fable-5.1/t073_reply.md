HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

Arm0 with (joint1 −4.5, wrist5 +1.2) and arm1 with (joint1 −2.5, wrist5 +0.8) give fast, mostly vertical lift-offs (net up median +19 and +27 mm/step, 100%/98% above +5) with small outward motion; the large side intent for arm1 is the policy's own biased side servo already present in the original stall states (−19.8). Before fixing the band bottom I check the 4.5% of stall states with rel_up in −3.5…−3.0 cm (which arm/episode, where relative to the handle) to decide whether they must be covered (band bottom −3.6, slightly longer hops) or are a transient subset; then I build candidate 2 with G=4 (smaller off-state residual), run the standard checks and save it.

```python
m=(ups<-0.030)
print('stall states with rel_up<-3.0cm: n=%d'%m.sum())
for n in np.where(m)[0][:25]:
    i,t,which=stall[n]; r=relw(o_tg,i,t,which); rf=to_frame(o_tg,i,t,which,r)*1000
    print(f'  seed {seeds_tg[i]} t={t} arm{which} rel(out,side,up) mm {rf.round(0)} eef z {o_tg[i,t,56 if which==0 else 106]:.3f} grip qpos {o_tg[i,t,65 if which==0 else 115]:.3f}')
# distribution of stall rel_up per episode-arm (median)
from collections import defaultdict
dd=defaultdict(list)
for n,(i,t,which) in enumerate(stall): dd[(seeds_tg[i],which)].append(1000*ups[n])
print('median stall rel_up (mm) per (seed,arm):', {k:round(float(np.median(v)),0) for k,v in dd.items()})
```