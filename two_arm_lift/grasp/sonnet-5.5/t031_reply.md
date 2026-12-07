HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy gates robot0's lift on robot0's finger velocity, so the slower closing reads as "almost done": robot0 rises, its own momentum keeps it rising, and it leaves the handle before clamping.

With robot0's arm momentum frozen at the start of each closing window, A and F are comparable. The mean positive lift during closing in the shift-related failures (53, 56, 65, 72, 73, 79) falls from 1.9 to 0.78 mm with A and to 0.9 with F. The momentum-frozen window sums under A (e.g. seed 65: -14.9, seed 72: -20.7) are in line with the training median (-9.3). So the input recalibration removes the lift trigger as well as the override does. It does so without deleting units and without F's 4.7% gripper-command flips. A sharper test of what matters is timing: the step where robot0's lift intent first exceeds +1 mm/step, relative to the step where robot0's fingers stop on the handle. I will compute that lag for:
- the original policy on training episodes (reference);
- the target episodes under the original, A and F.

The original policy on the target should lift several steps before the fingers stop. A good fix should bring the lag back to the training distribution.

```python
def onset_lag(d, eps, Wx, thr=1.0):
    lags=[]
    for e,t0,t1 in closing_windows(d,eps):
        O=d['obs'][e]
        gap_end=O[t1,65]-O[t1,66]
        if t1-t0<6: continue
        l0=lift_intent(policy_act(Wx,O[t0:min(t1+15,500)]))[0]
        on=np.where(l0>thr)[0]
        if len(on)==0: continue
        lags.append((e, on[0]-(t1-t0)))   # negative = lift intent before fingers stop
    return lags
lt=onset_lag(tr,range(100),Worig); print('train orig lag: median', np.median([l for _,l in lt]), 'p10/p90', np.percentile([l for _,l in lt],[10,90]), 'frac<=-4', np.mean([l<=-4 for _,l in lt]).round(2), 'n',len(lt))
for nm,Wx in WL:
    lg=onset_lag(tg,range(20),Wx); L=[l for _,l in lg]
    print('target',nm,'lags by seed', {int(seeds[e]):l for e,l in lg}, ' median', np.median(L), 'frac<=-4', np.mean([l<=-4 for l in L]).round(2))
for nm,Wx in [('A',WA),('F',WF)]:
    lt2=onset_lag(tr,range(100),Wx); print('train',nm,'median lag', np.median([l for _,l in lt2]), 'frac<=-4', np.mean([l<=-4 for _,l in lt2]).round(2))
```