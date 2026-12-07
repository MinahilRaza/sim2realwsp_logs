HYPOTHESIS: the target gripper's finger force limit is lower than in training. Large position errors (opening, closing hard, holding) saturate the drive, so finger 0 lags or stalls and the hold geometry changes, while the policy's sweep gating reads only finger 1 and so does not wait for finger 0.

The force-error table is consistent with this, though sparsely sampled. For |e| below about 0.0075 both environments have identical finger dynamics (ratios ≈1.0–1.1 in the same bins), while for e of 0.0075–0.015 the target's velocity gain collapses (finger 1: Δv 0.0064 and 0.0001 vs 0.0133 and 0.0046 in training). Together with the zero-difference alternating-sign episodes, a lower actuator force limit (saturating at about e ≈ 0.0075) is the simplest explanation. The policy cannot command more force, since a7 acts through sign only, but it can act on timing and what it reads. Before editing anything, I want to know whether the policy's arm motion is actually gated on finger opening. I'll estimate a local Cartesian Jacobian of the end effector from data (a model of the data, not of the weights), then do counterfactual forward passes on training observations during the approach (t=30–70) where finger 1's reading is shifted toward "less open" and see how the commanded hand motion and a7 change.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
# local Jacobian estimate: d eef_pos = J dq, fit on train100 over t in [25,70] (data model only)
Ot=tr['obs']
q=Ot[:,:,F['joint_pos']]; ep=Ot[:,:,F['eef_pos']]
dq=(q[:,26:71]-q[:,25:70]).reshape(-1,7); de=(ep[:,26:71]-ep[:,25:70]).reshape(-1,3)
Jt,_,_,_=np.linalg.lstsq(dq,de,rcond=None); J=Jt.T   # 3x7
r=de-dq@Jt; print('J fit R2 per axis',(1-r.var(0)/de.var(0)).round(3)); print('J (rows x,y,z):\n',J)
# counterfactual: shift finger readings and see commanded Cartesian motion change
sd_=np.sqrt(NORM['obs_var'])
def cart(a): return (0.05*a[:,:7])@J.T      # commanded eef displacement per step (m)
rows=[]
sel=[]
for e in range(Ot.shape[0]):
    for t in range(30,75): sel.append((e,t))
X=np.array([Ot[e,t] for e,t in sel]); tt=np.array([t for e,t in sel])
base=policy_act(W0,X)
print('q1 sd (m):',sd_[61].round(4),' qvel1 sd',sd_[63].round(4),' q0 sd',sd_[60].round(4))
for name,mods in [('q1 -> less open by +0.01 (q1+0.01)',{61:0.01}),('q1 less open +0.01, qvel1 0',{61:0.01,'v1zero':True}),('q0 more closed by -0.01',{60:-0.01}),('both fingers less open 0.01',{60:-0.01,61:0.01})]:
    Xp=X.copy()
    for k,v in mods.items():
        if k=='v1zero': Xp[:,63]=0
        else: Xp[:,k]+=v
    out=policy_act(W0,Xp); dc=cart(out)-cart(base)
    print('\n',name)
    for lo,hi in [(30,40),(40,50),(50,60),(60,75)]:
        m=(tt>=lo)&(tt<hi)
        print('  t %d-%d: mean d cart (mm/step) x,y,z = %s | d a7 = %+.3f | base cart %s | base a7 %+.3f'%(lo,hi,(dc[m].mean(0)*1e3).round(2),(out[m,7]-base[m,7]).mean(),(cart(base)[m].mean(0)*1e3).round(2),base[m,7].mean()))
```