HYPOTHESIS: the velocity-channel shear (policy reads finger 0's velocity in the finger-1 velocity slot) restores the policy's lag response exactly when finger 0 is pinned during the sweep, without touching symmetric opening or the hold phase.

The window check is encouraging. In normal target episodes, the x push and a7 barely change (e.g. −0.06 mm/step, a7 −0.002), while in the lag episodes where finger 0 is pinned during the sweep the edit reverses the push and opens harder (ep 7: x push +3.1 → −12.9 mm/step, a7 −0.19 → −0.84; ep 16: +9.0 → −2.9, a7 −0.24 → −0.84). Eps 5 and 14 are unaffected in this window (they stall later through a different route, partly handled by A). The cost is a mean joint action change of about 0.01 in normal episodes, small but non-zero. Before saving, I'll verify two things: (1) the physical premise that in lag episodes qvel0 ≈ 0 while qvel1 is still moving and in normal ones qvel0 ≈ −qvel1, and (2) that the velocity shear has negligible effect in the hold and pull phases and leaves the training free phases essentially unchanged, by phase for training and target.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
# (1) premise: velocities in the 15 steps after arrival
def vel_stats(O,eps):
    out=[]
    for e in eps:
        ta=arr_time(O,e); w=O[e,ta:ta+16]
        out.append([np.abs(w[:,62]).mean(),np.abs(w[:,63]).mean(),(w[:,62]+w[:,63]).mean()])
    return np.array(out)
print('window after arrival: mean|qvel0|, mean|qvel1|, mean(qvel0+qvel1)')
for e in [5,6,7,14,16]: print('  target lag ep',e,vel_stats(O_tg,[e])[0])
print('  target non-lag mean',vel_stats(O_tg,[0,1,2,3,4,8,10,11,12,13,15,17,18,19]).mean(0))
print('  train non-lag mean ',vel_stats(tr['obs'],nontr).mean(0),' train lag mean',vel_stats(tr['obs'],lagtr).mean(0))
# (2) phase-wise effect: A vs A+V relative to original
phases=[(0,30),(30,60),(60,100),(100,150),(150,260),(260,500)]
for nm,Obs in [('TRAIN100',tr['obs']),('TARGET20',O_tg)]:
    print(nm,' mean|da| joints / a7 / sign flips a7  for A | A+V')
    for lo,hi in phases:
        X=Obs[:,lo:hi].reshape(-1,64); a0=policy_act(W0,X); a1=policy_act(WA,X); a2=policy_act(WAV,X)
        print('  t %3d-%3d  A: %.4f %.4f %.3f | A+V: %.4f %.4f %.3f'%(lo,hi,np.abs(a1-a0)[:,:7].mean(),np.abs(a1-a0)[:,7].mean(),(np.sign(a1[:,7])!=np.sign(a0[:,7])).mean(),np.abs(a2-a0)[:,:7].mean(),np.abs(a2-a0)[:,7].mean(),(np.sign(a2[:,7])!=np.sign(a0[:,7])).mean()))
# (3) what A+V does at the distribution tails: largest per-step action change among non-lag train eps, window 30-80
X=tr['obs'][nontr][:,30:80].reshape(-1,64); d=np.abs(policy_act(WAV,X)-policy_act(WA,X))
print('V-induced change in non-lag train eps t30-80: mean %.4f  95th pct %.3f  max %.3f'%(d.mean(),np.quantile(d,0.95),d.max()))
```