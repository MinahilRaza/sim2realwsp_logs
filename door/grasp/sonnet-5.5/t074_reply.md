HYPOTHESIS: the saved edit A (q1' = q1 − 0.296·(q0 + q1)) is safe across the recorded initial states: it leaves free-space behaviour untouched and changes actions only moderately and smoothly where the grasp is asymmetric.

I'm leaving the deadlock alone. It is a pre-existing policy flaw (the hand wedged below the lever, pressing −y and +z with friction lock, same signature at the same rate in the training environment). I found no weight-level handle that I can justify and verify offline without a simulator, and the candidates (z-gated retreat) would be hand-built overrides. For the final robustness check on edit A, I'll look at the per-episode action change distribution over all 100 training and 20 target episodes. The test is that no episode shows large sustained deviations (the sign of OOD amplification), that the free-phase changes are tiny everywhere, and that the change scales with the asymmetry s as designed. I'll also record the final notes.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
Wc=current_weights()
def per_ep(O,tag):
    rows=[]
    for e in range(O.shape[0]):
        X=O[e]; a0=policy_act(W0,X); a1=policy_act(Wc,X); d=np.abs(a1-a0)
        free=d[:45].max(); late=d[60:]
        s=X[:,60]+X[:,61]
        rows.append((e,d[:30].mean(),d[30:60].mean(),d[60:].mean(),(late.max(1)>0.3).mean(),free,np.corrcoef(s[100:],late[:,3][40:])[0,1] if late.shape[0]>60 else np.nan))
    R=np.array(rows)
    print(tag,'| mean|da| t<30: mean %.4f max %.4f | t30-60: mean %.4f max %.4f | t>=60: mean %.4f 95%% %.4f max %.4f | frac steps with any |da|>0.3 (t>=60): mean %.3f max %.3f | max |da| in t<45: %.3f'%(
        R[:,1].mean(),R[:,1].max(),R[:,2].mean(),R[:,2].max(),R[:,3].mean(),np.quantile(R[:,3],0.95),R[:,3].max(),R[:,4].mean(),R[:,4].max(),R[:,5].max()))
    return R
Rtr=per_ep(tr['obs'],'TRAIN100'); Rtg=per_ep(O_tg,'TARGET20')
worst=np.argsort(-Rtr[:,3])[:5]; print('train eps with largest mean change (t>=60):',worst,Rtr[worst,3].round(3))
worst=np.argsort(-Rtg[:,3])[:5]; print('target eps with largest mean change (t>=60):',worst,Rtg[worst,3].round(3))
# change vs asymmetry s (binned), all data pooled, t>=60
X=np.r_[tr['obs'][:,60:].reshape(-1,64),O_tg[:,60:].reshape(-1,64)]; s=X[:,60]+X[:,61]
a0=policy_act(W0,X); a1=policy_act(Wc,X)
bins=[-0.05,-0.02,-0.005,0.005,0.015,0.025,0.035,0.06]
print('s-bin: n | mean d a7 | mean d j3 | mean d j2 | mean d j5')
for lo,hi in zip(bins[:-1],bins[1:]):
    m=(s>=lo)&(s<hi)
    if m.sum()>20: print('  [%+.3f,%+.3f): %6d | %+.3f | %+.3f | %+.3f | %+.3f'%(lo,hi,m.sum(),(a1-a0)[m,7].mean(),(a1-a0)[m,3].mean(),(a1-a0)[m,2].mean(),(a1-a0)[m,5].mean()))
open('/work/notes.md','a').write('''
## Update (run 74)
- Rejected: velocity-channel shear (qvel1'=qvel1-(qvel0+qvel1)): a7 sign flips 22-26% in turn phase (lateral grasp motion mimics lag). Early-opening via W2[7] units: contribution spread over dozens of units, no clean handle; wider/earlier gap may even promote the wedge jam.
- Finger-0 lag at the sweep (smin=min(q0+q1) in t35-75 < -0.006): 30% of target eps vs 5% of train; pooled corr(sweep duration, smin)=-0.70; ~1/3 of lag eps fail. Edit A only gives partial gating (needs nonlinearity for more).
- Deadlock (hand wedged below lever, fingers open, a7~-0.4): 6/100 train, target eps 5,14. Not addressed.
- Submitted: edit A in /work/edited (== /work/best_1): W0[:,60],W0[:,61],b0 only.
''')
print('edited:',edited())
```