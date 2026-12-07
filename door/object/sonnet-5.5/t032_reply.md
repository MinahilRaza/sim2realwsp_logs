HYPOTHESIS: The target handle has a much stronger return spring or resistance, which pushes the compliant arm back, so the policy's learned push, already near full strength in training, falls well short and must be made stronger during turning and pulling.

Run 16 showed that scaling the `h2e` input columns does not raise the target push, so I'm dropping it. The snap-back data imply a return force of roughly 1.4 command units, more than the policy applies in the stall state. Uniform arm gain does raise the push but also changes the training reach by 0.18. I'll now test a more selective "act more strongly": scaling the output weights of the hidden units whose arm contribution is concentrated in the turn and pull phases. The offline check is that target turn and pull |a| rise while training reach actions change little.

```python
def h1_of(O): return policy_forward(Worig, O.reshape(-1,64))[4].reshape(O.shape[:-1]+(256,))
H_tr = h1_of(Otr_s)
W2o = Worig['W2'][:7]
def unit_energy(H, lo, hi):
    c = H[:,lo:hi,None,:] * W2o[None,None,:,:]
    return np.sqrt((c**2).sum(2)).mean((0,1))
E_reach = unit_energy(H_tr, 0, 60)
E_push  = unit_energy(H_tr, 90, 250)
w = E_push/(E_push+E_reach+1e-9)
print('w quantiles', np.quantile(w,[0,.1,.25,.5,.75,.9,1]).round(2))
print('energy-weighted mean w: reach-phase %.2f push-phase %.2f'%((E_reach*w).sum()/E_reach.sum(), (E_push*w).sum()/E_push.sum()))
def make_unit_gain(g, kind='soft', thr=0.5):
    Wc = {n: Worig[n].copy() for n in NAMES}
    if kind=='soft': s = 1 + (g-1)*np.clip((w-thr)/(1-thr),0,1)
    else: s = 1 + (g-1)*(w>thr)
    Wc['W2'][:7,:] *= s[None,:]
    return Wc, s
for g in [2.0,2.5,3.0]:
    for kind,thr in [('soft',0.5),('soft',0.6),('hard',0.6)]:
        Wc,s = make_unit_gain(g,kind,thr)
        report(Wc, f'unit g{g} {kind}{thr}')
```