HYPOTHESIS: the policy's a7 is a big positive "close" bias minus a velocity gate that is worth about -5 while the arm moves, so it closes only when the arm has slowed. The target arm is slower for the same commands (steady speed about 0.7x, 2 steps late), which weakens the gate and makes a7 hover around zero and chatter. The arm's own velocity feedback is a marginally stable loop in the target.

The decomposition makes the mechanism visible. In training ep 0 the velocity group contributes about -5.9 to a7 at t=60 while moving, rising through zero to +4.8 at t=80 as the arm stops and the grasp closes. The positional groups contribute little. In target ep 0 the same gate is worth about -4.9 at the same distances, and a7 hovers between -0.4 and +0.6 for 12 steps before closing, which is the chatter window. So rescaling the velocity reading (1.4x) restores the gate. But the arm outputs also read velocity, and scaling the reading raises the arm's loop gain, which is already marginal in the target (radius about 1.03). I need to know whether the velocity pathways to a7 and to the arm joints can be separated. I will check how the hidden units are shared: each layer-1 unit's sensitivity to the velocity group, against the sizes of its output weights to a7 and to the arm joints.

```python
import numpy as np
# Per-unit sensitivity to velocity group in h1 (and h0), using ablation on train obs sample
Osub=O_trall[:, 10:200].reshape(-1,64); idx=np.random.default_rng(1).choice(len(Osub),4000,replace=False); Osub=Osub[idx]
def hidden(Wd,O): 
    x,pre0,h0,pre1,h1,out=policy_forward(Wd,O); return h0,h1,out
h0,h1,out=hidden(W,Osub)
Ov=Osub.copy(); Ov[:,35:42]=OBS_MEAN[35:42]; Ov[:,42:49]=OBS_MEAN[42:49]
h0v,h1v,outv=hidden(W,Ov)
sens1=np.abs(h1-h1v).mean(0)          # per h1 unit sensitivity to vel+acc
sens0=np.abs(h0-h0v).mean(0)
W2=W['W2']; 
# contribution of each h1 unit to a7 / arm outputs caused by vel ablation
d_h1=(h1-h1v)                         # [N,256]
contrib_a7=(d_h1*W2[7]).mean(0)       # mean signed contribution of unit to a7 due to velocity
contrib_a7_abs=np.abs(d_h1*W2[7]).mean(0)
contrib_arm_abs=np.abs(d_h1[:,:,None]*W2[:7].T[None]).mean(0).sum(1)   # sum over arm joints of mean |contribution|
print('total |vel->a7| (sum over units of mean|contrib|):',contrib_a7_abs.sum().round(2),'  actual mean|a7pre change|:',np.abs(out[:,7]-outv[:,7]).mean().round(2))
order=np.argsort(-contrib_a7_abs)
cum=np.cumsum(contrib_a7_abs[order])/contrib_a7_abs.sum()
print('units needed for 50/80/90% of vel->a7 contribution:',[int(np.searchsorted(cum,q))+1 for q in (0.5,0.8,0.9)])
top=order[:20]
print('top-20 a7-velocity units: a7 contrib | arm contrib | |W2[7]| | mean|W2 arm| ')
for k in top: print(f' unit {k:3d}: {contrib_a7_abs[k]:.3f} | {contrib_arm_abs[k]:.3f} | {abs(W2[7,k]):.2f} | {np.abs(W2[:7,k]).mean():.2f}')
# ratio of arm vs a7 usage over units
rat=contrib_arm_abs/(contrib_a7_abs+1e-9)
print('fraction of top-20 a7 units with arm-contrib < 0.5x their a7 contrib:',(rat[top]<0.5).mean())
print('corr across units (a7 contrib vs arm contrib):',np.corrcoef(contrib_a7_abs,contrib_arm_abs)[0,1].round(2))
```