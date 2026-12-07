HYPOTHESIS: The target's 2-step action latency interacts with the policy's strong velocity/acceleration feedback. With the target's half-stiffness servo (kp≈25) the loop sits near the edge of stability (the observed ~8-step oscillation). Restoring full torque by output scaling alone would make it clearly unstable. So the delay, not only the weak servo, must be addressed.

The first summary was dominated by slow, near-1 position modes, so it hid the fast modes. One result already stands out: the same policy Jacobians with a 2-step delay and the training stiffness (kp 50) give an unstable oscillation of period 7.9 steps in 74% of turn-phase states. That matches the period seen in the target data and implies that naive ×2 output-gain compensation would destabilize the loop. I'll refine the analysis to report, separately, the largest-modulus fast oscillatory mode (period 2–20 steps) and the slow modes. I'll compare four configurations: training (kp50, d0), target (kp25, d2), target with ×2 output gain, and target with ×1.4. Prediction: the target model has a fast mode with |λ| close to 1 and period ≈8 (lightly damped, matching the data), training has none, and gain ×2 pushes it beyond 1.

```python
def summarize2(eigs, pmin=2.0, pmax=20.0):
    fast=[];fper=[];slow=[]
    for ev in eigs:
        ang=np.abs(np.angle(ev)); per=np.where(ang>1e-9, 2*np.pi/np.maximum(ang,1e-9), np.inf)
        m=(per>=pmin)&(per<=pmax)
        if m.any():
            k=np.argmax(np.abs(ev[m])); fast.append(np.abs(ev[m][k])); fper.append(per[m][k])
        else: fast.append(0); fper.append(np.nan)
        slow.append(np.abs(ev[~m]).max() if (~m).any() else 0)
    fast=np.array(fast); return dict(fast_med=np.median(fast).round(3), fast_p90=np.percentile(fast,90).round(3), frac_fast_unst=np.mean(fast>1).round(2),
                                    period_med=np.nanmedian(fper).round(1), slow_med=np.median(slow).round(3), frac_slow_unst=np.mean(np.array(slow)>1.0005).round(2))
cfgs=[('train kp50 d0',50,14.14,0,1.0),('target kp25 d2',25,10,2,1.0),('target gain1.4',25,10,2,1.4),('target gain2',25,10,2,2.0),('kp50 d2',50,14.14,2,1.0),('target gain0.7',25,10,2,0.7)]
for name,kp,kd,d,g in cfgs:
    print(name, summarize2(closed_loop_eigs(Kq,Kv,Ka,kp,kd,d,g)))
# also reach-phase states
Xr=Otr[:,:-2][pm['reach']]; Xr=Xr[rng.choice(len(Xr),300,replace=False)]
Kq_r,Kv_r,Ka_r=policy_jac(Wo,Xr,ph='reach')
for name,kp,kd,d,g in cfgs[:4]:
    print('REACH',name, summarize2(closed_loop_eigs(Kq_r,Kv_r,Ka_r,kp,kd,d,g)))
```