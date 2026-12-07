HYPOTHESIS: The target gripper's finger force limit is much lower, which makes the fingers open unevenly: finger 0, the one that meets the handle, stalls while finger 1 opens freely; the policy judges the gripper's opening almost entirely from finger 1, concludes it is open, and drives the arm forward, jamming finger 0 against the handle so the grasp never completes.

The per-phase sensitivities confirm the reading bias everywhere: opening finger 1 by 5 mm changes the advance by +3 to +6 mm/step and a[7] by +0.10 to +0.20, while the same change on finger 0 gives only +0.3 to +1.3 and about 0. The asymmetry statistics show why this fails only in the target: during entry the training fingers differ by at most about 1.6 mm at the 5th percentile, whereas target finger 0 lags finger 1 by up to 33 mm. They also show a constraint on the repair: in turn, pull and hold the asymmetry has the opposite sign (finger 0 is more open than finger 1, by 17 mm in training holds and 39 mm in target holds), so simply reading finger 0 everywhere would make the policy believe the gripper is wide open during the hold and could change its pulling. The reading should be corrected where finger 0 lags, not where it leads. I will now look at the first-layer units that carry the finger 1 signal: how concentrated the weight is, how each unit's sensitivity (1 - h0 squared) differs between the entry phase and the later phases, and how much of the advance response each unit mediates, to see whether the correction can be confined to units that are active mainly during entry.

```python
w60 = W['W0'][:,60]; w61 = W['W0'][:,61]; w62=W['W0'][:,62]; w63=W['W0'][:,63]
print('|W0[:,60]| sum', np.abs(w60).sum().round(2), ' |W0[:,61]| sum', np.abs(w61).sum().round(2), ' |W0[:,62]|', np.abs(w62).sum().round(2), ' |W0[:,63]|', np.abs(w63).sum().round(2),
      ' typical column abs-sum', np.abs(W['W0']).sum(0).mean().round(2))
print('corr(W0[:,60], W0[:,61]) =', np.corrcoef(w60,w61)[0,1].round(3), ' corr(W0[:,62],W0[:,63]) =', np.corrcoef(w62,w63)[0,1].round(3))
top = np.argsort(-np.abs(w61))[:20]
ph_tr = phases(To)
gain = {k: (1-h0_tr[m]**2).mean(0) for k,m in ph_tr.items()}
actm = {k: h0_tr[m].mean(0) for k,m in ph_tr.items()}
print('unit | W0[60] W0[61] W0[62] W0[63] | gain(1-h0^2): reach appr entry turn pull hold | mean h0: entry turn pull hold')
for j in top:
    print(f'{j:4d} | {w60[j]:+.2f} {w61[j]:+.2f} {w62[j]:+.2f} {w63[j]:+.2f} | '+' '.join(f'{gain[k][j]:.2f}' for k in ['reach t<25','approach 25-45','entry h<0.3,t45-90','turn .3<h<1.4','pull hinge .05-.3','hold hinge>.3'])
          +' | '+' '.join(f'{actm[k][j]:+.2f}' for k in ['entry h<0.3,t45-90','turn .3<h<1.4','pull hinge .05-.3','hold hinge>.3']))
# how concentrated: effective first-layer sensitivity to finger1 by phase, sum over units of |w61|*gain
for k in gain: print(f'{k:20s} sum |w61|*gain = {(np.abs(w61)*gain[k]).sum():.2f}   top20 share {(np.abs(w61[top])*gain[k][top]).sum()/(np.abs(w61)*gain[k]).sum():.2f}')
```