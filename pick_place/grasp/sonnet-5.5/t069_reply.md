HYPOTHESIS: The target gripper's command slews about 3x more slowly. Grasps fail because the arm moves during the longer closing (E1 restores the finger-velocity brake). Releases come about 10–15 steps late, so the arm carries the carton past the compartment edge. Unit 76 alone is not specific enough to supply the lead safely, because it also responds to carton height.

The spurious cases show the problem clearly. In training episodes 49, 57, 70, 83 and 93 the carton is lifted high early in the carry, so unit 76 saturates about 30 steps before the real release. With R76 the open command then comes at carton y ≈ −0.08 to +0.01, still between the bins, while the original a7 pre-activation there (1.56–1.92) is about as low as just before a real release. That would drop the carton short in about 5 of 67 training episodes, so R76 alone is unsafe. A position-specific second signal could fix this: the policy's own representation of "carton has crossed toward the compartment" (y > ~0.03). If each of the two readouts contributes about −1 when on, the a7 threshold acts as an AND. Only both together (high and over the compartment) would trigger the early open. I will search layer-1 units for a step-like dependence on carton y while the carton is held and lifted: low for y < −0.03, high for y > 0.05. I will check how sharp the transition is and whether these units are free of strong arm effects. A sharp y-selective unit would make the conjunctive release edit viable. Only graded or noisy y-encoding would mean I fall back to a weaker R76 or drop the release edit.

```python
O=tr['obs'].reshape(-1,64); Hall=policy_forward(W,O)[4]
G=tr['phases'][:,:,1].reshape(-1); my=O[:,8]; mz=O[:,9]
sel=G&(mz>0.92)
lo=sel&(my<-0.03); hi=sel&(my>0.05)&(my<0.25)
print('n lo',lo.sum(),'n hi',hi.sum())
dmean=Hall[hi].mean(0)-Hall[lo].mean(0)
spread=np.sqrt(0.5*(Hall[hi].var(0)+Hall[lo].var(0)))+1e-6
dprime=dmean/spread
idx=np.argsort(-np.abs(dprime))[:12]
print('unit | mean lo | mean hi | dprime | W2[7] | armeff | mean in approach/close (non-grasped)')
NG=~G
for u in idx:
    print(f"{u:3d} {Hall[lo,u].mean():+.2f} {Hall[hi,u].mean():+.2f} {dprime[u]:+.2f} {W2m[7,u]:+.3f} {armeff[u]:.3f} {Hall[NG,u].mean():+.2f}")
# step-shape for best unit: binned activation vs milk y on sel
for u in idx[:4]:
    bins=np.arange(-0.15,0.26,0.05); vals=[Hall[sel&(my>=b)&(my<b+0.05),u].mean() for b in bins]
    print('unit',u,'act by milk y bins',[f"{b:+.2f}:{v:+.2f}" for b,v in zip(bins,vals)])
```