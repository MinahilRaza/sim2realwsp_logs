HYPOTHESIS: the only target-specific hold-phase problem is that the pinned finger geometry reads to the policy as a nearly closed finger 1, which weakens a7 and the pull on joints 2 and 3; correcting the q1 slot for the lateral shear with γ ≈ 0.3 restores them.

Option A (q1' = q1 − 0.3·(q0 + q1), q0 unchanged) is clearly the best of the three designs. It reduces the summed gap to the training-intended hold actions from 0.678 to 0.430 (a7: 0.232 → 0.038, joint 3: 0.130 → 0.043, joint 2: 0.177 → 0.062) and changes training actions only mildly (mean |Δa| of 0.003 in t = 30–60 and 0.02–0.03 in the hold phases). The gap-only and equalise designs overshoot on joints 0, 1 and 6 (gap sums 0.80 and 0.79), so they are rejected. Before committing, I want to look at a target episode where the hold phase failed, ep 1 (door peaks at 0.303 and falls back to 0.271), and at the marginal ones (9, 10, 16), to see whether the pull weakness is actually visible there and what A would change at those exact moments.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
WA=make_edit2(0.3,0.0)
def trace(O,A,e,ts,tag):
    X=O[e,ts]; a1=policy_act(WA,X)
    print(tag,'ep',e)
    print('  t      ',np.array(ts))
    print('  hinge  ',O[e,ts,6]); print('  handle ',O[e,ts,13]); print('  q0     ',O[e,ts,60]); print('  q1     ',O[e,ts,61])
    print('  a7 orig',A[e,ts,7]); print('  a7 edit',a1[:,7])
    print('  j2 orig',A[e,ts,2]); print('  j2 edit',a1[:,2]); print('  j3 orig',A[e,ts,3]); print('  j3 edit',a1[:,3])
ts=[150,180,210,240,270,300,330,360,400,450,499]
trace(O_tg,A_tg,1,ts,'TARGET'); trace(O_tr,A_tr,1,ts,'TRAIN')
for e in [9,10,16]:
    trace(O_tg,A_tg,e,[200,250,300,350,400,450,499],'TARGET')
# hinge progress rate vs j3 action in the pulling phase: use all target+train successes: hinge velocity during opening (0.05<hinge<0.35) vs mean j2,j3 action
def open_rate(O,A,eps):
    out=[]
    for e in eps:
        h=O[e,:,6]; m=(h>0.05)&(h<0.35)
        if m.sum()>=5: out.append((np.diff(h)[m[:-1]].mean()*1e3, A[e,m,2].mean(), A[e,m,3].mean(), A[e,m,7].mean()))
    return np.array(out)
rt=open_rate(tr['obs'],tr['actions'],succ_tr); rg=open_rate(O_tg,A_tg,succ_tg)
print('\nopening phase (0.05<hinge<0.35): mean hinge rate (mrad/step), mean a_j2, a_j3, a7 : train',rt.mean(0).round(3),' target',rg.mean(0).round(3))
print('corr(rate, a_j3) train %.3f target %.3f'%(np.corrcoef(rt[:,0],rt[:,2])[0,1],np.corrcoef(rg[:,0],rg[:,2])[0,1]))
```