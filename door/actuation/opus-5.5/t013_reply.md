HYPOTHESIS: The target environment delays actions by ~2 steps and halves the joint servo stiffness (kp≈25). Under the policy's roughly proportional feedback, the weaker servo produces larger steady-state tracking errors when pushing the lever: the arm drifts forward and below the handle during the turn, and at the latch (~1.1 rad) the push is too weak and badly directed, so the handle stalls.

The posture divergence is small at first contact (q1 0.139 vs 0.118 at hq>0.05) but grows steadily during the turn (q1 0.43 vs 0.39 at 0.6, 0.61 vs 0.52 at 0.85). The eef sinks below the handle in failures (h2e_z +0.007 vs ~0). This looks like a load-dependent steady-state error rather than a bad approach. If that is right, the policy should be commanding larger actions in the target during the turn: the same push needs about twice the action with half the stiffness. Next I'll compare mean signed and absolute arm actions and saturation rates during the turn phase (handle 0.2–1.0 rad) for training, target successes and target failures. I'll also estimate the commanded "push" kp·0.05·a in each case. Systematically larger and more saturated target actions would support the gain explanation and make output-gain compensation a principled fix.

```python
def phase_actions(D,eps,lo=0.2,hi=1.0):
    A=[];
    for e in eps:
        o=D['obs'][e]; a=D['actions'][e]
        m=(np.abs(o[:,13])>lo)&(np.abs(o[:,13])<hi)&(o[:,6]<0.1)
        A.append(a[m])
    A=np.concatenate(A); return A
for name,D,eps in [('train',tr,[e for e in range(100) if tr['success'][e]]),('tg_succ',tg,succ),('tg_fail',tg,fails)]:
    A=phase_actions(D,eps)
    print(name,'n',len(A),'mean',A.mean(0).round(2),'\n      |a|',np.abs(A).mean(0).round(2),'\n      sat',(np.abs(A)>=0.999).mean(0).round(2))
# stall phase in failures: hq>1.0
A=[];
for e in fails:
    o=tg['obs'][e]; a=tg['actions'][e]; m=(np.abs(o[:,13])>1.0)
    A.append(a[m])
A=np.concatenate(A); print('tg_fail stall mean',A.mean(0).round(2),'sat',(np.abs(A)>=0.999).mean(0).round(2))
A=[]
for e in [e for e in range(100) if tr['success'][e]]:
    o=tr['obs'][e]; a=tr['actions'][e]; m=(np.abs(o[:,13])>1.0)&(o[:,6]<0.1)
    A.append(a[m])
A=np.concatenate(A); print('train hq>1,hinge<0.1 mean',A.mean(0).round(2),'sat',(np.abs(A)>=0.999).mean(0).round(2))
```