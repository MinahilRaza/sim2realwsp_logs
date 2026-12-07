HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); due to per-step target re-anchoring, the under-damped arm runs ~1.8× faster under the policy's commands, overshoots and knocks/tilts the pot, which spoils both grasps.

c=2.5 matches speed, decay and pulse displacement of the training arm within ~5% on every joint in the model (c=2 within 10–14%), at the cost of a ~20% slower robot0 in the training environment, so I will raise c to 2.5. One caveat of the analysis: the damping is added before the ±1 clip, so where the policy's pre-clip output is far beyond ±1 the subtraction has no effect. I now measure, on approach-phase states of both environments, the distribution of robot0 pre-clip magnitudes and the fraction of the nominal damping that survives clipping; if a large share of fast-moving states are deeply saturated, I'd need to complement the damping with a reduction of the robot0 output rows (how strongly it acts), otherwise c=2.5 alone is adequate.

```python
WB25 = build_damping(np.full(7,2.5), alpha=1.5)
for name,d in [('train',tr),('target',tg)]:
    O = d['obs'].reshape(-1,119); X = normalize(O); P = np.concatenate([phase_of(d['phases'][i]) for i in range(d['obs'].shape[0])])
    sel = P==0  # approach
    pre = preclip_from_x(W, X[sel])[:,:7]; v = O[sel,40:47]
    nominal = -(2.5/1.5)*np.tanh(np.tanh(1.5*v))
    a_new = actions_from(WB25, X[sel])[:,:7]; a_old = actions_from(W, X[sel])[:,:7]
    realized = a_new - a_old
    fast = np.abs(v) > 0.12
    eff = np.abs(realized[fast]).sum()/np.abs(nominal[fast]).sum()
    print(f"{name} approach: |preclip| quantiles 50/75/90/95%: {np.quantile(np.abs(pre),[.5,.75,.9,.95]).round(2)}; frac |pre|>1.6: {(np.abs(pre)>1.6).mean():.2f}")
    print(f"   fast states (|v_j|>0.12 rad/s): n={fast.sum()}, realized/nominal damping = {eff:.2f}; frac where realized <50% of nominal: {(np.abs(realized[fast])<0.5*np.abs(nominal[fast])).mean():.2f}")
    # among fast states, is the pre-clip pushing in the direction of the velocity (accelerating) or against?
    same = np.sign(pre[fast])==np.sign(v[fast]); print(f"   fast states: frac pre-clip in direction of velocity {same.mean():.2f}; of those, frac |pre|>1.6: {(np.abs(pre[fast][same])>1.6).mean():.2f}")
```