HYPOTHESIS: in the target hold and pull phases the pinned finger geometry (q0 = 0.04, q1 = 0) is out of distribution for the policy, so its arm pull effort and a7 differ (target mean |a| for joints 2 and 3 is 0.57 and 0.79 vs 0.71 and 0.94 in training at t > 260). That could explain the slow or marginal door opening and the door falling back in some episodes.

The jam analysis shows the deadlock is a separate, pre-existing flaw (6% in training, same signature). It is not specific to the target and cannot be fixed by reading finger 0 alone. What differs systematically between the environments is the hold geometry, and the target's lower arm effort in the late phase. I'll test causally whether the pinned finger reading is responsible. I'll take successful target episodes at t ≥ 200 and replace only the gripper channels (q0, q1) with the training hold values (0.0242, −0.0072, the means from the saturated-close table), with finger velocity zero, and see whether the policy's arm actions and a7 move to the training values. I'll also rank which observation fields differ most in the hold phase between successful target and training episodes.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
succ_tg=[e for e in range(20) if tg['success'][e]]; succ_tr=[e for e in range(100) if tr['success'][e]]
def hold_obs(O,eps,lo=260,hi=500): return O[eps][:,lo:hi].reshape(-1,64)
Xtg=hold_obs(O_tg,succ_tg); Xtr=hold_obs(tr['obs'],succ_tr)
a_tg=policy_act(W0,Xtg); a_tr=policy_act(W0,Xtr)
print('hold phase t=260-500 mean action (joints 0..6, a7): train succ',a_tr.mean(0).round(3)); print('                                  target succ',a_tg.mean(0).round(3))
print('mean |a|: train',np.abs(a_tr).mean(0).round(3),' target',np.abs(a_tg).mean(0).round(3))
# counterfactual: set finger readings to training hold values
def cf(X,q0=0.0242,q1=-0.0072,v0=0.0,v1=0.0):
    Y=X.copy(); Y[:,60]=q0; Y[:,61]=q1; Y[:,62]=v0; Y[:,63]=v1; return Y
a_cf=policy_act(W0,cf(Xtg))
print('target obs with train-like finger readings: mean a',a_cf.mean(0).round(3),'\n   mean|a|',np.abs(a_cf).mean(0).round(3))
print('   frac of the gap (train-target) in mean a explained:', ((a_cf.mean(0)-a_tg.mean(0))/(a_tr.mean(0)-a_tg.mean(0)+1e-9)).round(2))
# only q1, only q0
for lab,kw in [('only q1->-0.0072',dict(q0=None,q1=-0.0072)),('only q0->0.0242',dict(q0=0.0242,q1=None))]:
    Y=Xtg.copy()
    if kw.get('q0') is not None: Y[:,60]=kw['q0']
    if kw.get('q1') is not None: Y[:,61]=kw['q1']
    a_=policy_act(W0,Y); print(lab,'mean a',a_.mean(0).round(3))
# ranking of fields by standardized difference (hold phase)
sd_all=np.sqrt(NORM['obs_var'])+1e-9
diff=(Xtg.mean(0)-Xtr.mean(0))/sd_all
order=np.argsort(-np.abs(diff))[:14]
names=np.empty(64,dtype=object)
for n,sl in F.items():
    for k,i in enumerate(range(sl.start,sl.stop)): names[i]='%s[%d]'%(n,k)
print('largest standardized differences (target succ - train succ), t=260-500:')
for i in order: print('  %-22s %+.2f sd   (train mean %+.4f, target mean %+.4f)'%(names[i],diff[i],Xtr[:,i].mean(),Xtg[:,i].mean()))
# hinge value in hold phase: fraction of time hinge at limit
print('mean hinge hold: train %.3f target %.3f'%(Xtr[:,6].mean(),Xtg[:,6].mean()))
```