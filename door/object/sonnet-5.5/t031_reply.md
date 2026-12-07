Scaling the `h2e` inputs does not raise the target push: turn |a| goes 0.40→0.38 at x2 and 0.40 at x3. The policy's response to `h2e` in stall states is not simply a position-error gain, so that candidate fails and I'm dropping it. That leaves output strength. An estimate from the data: in the snap-back, the handle drives the arm backward at about 0.2 rad/s against a command of about 0.3. That implies a return force equal to roughly 1.4 command units, above what the policy applies there and near saturation. So the target handle needs much more push, and any fix has to make the policy act more strongly during turning and pulling. Uniform gain also speeds the reach, so I'll test a more selective version of "act more strongly": scale only the hidden units whose contribution to the arm output is concentrated in the turn and pull phases rather than in reach. The check is that target turn and pull |a| rise while the training reach actions change little.

```python
# per-unit contribution energy to arm outputs by phase (train successes)
def h1_of(O): return policy_forward(Worig, O.reshape(-1,64))[4].reshape(O.shape[:-1]+(256,))
H_tr = h1_of(Otr_s)
W2o = Worig['W2'][:7]
def unit_energy(H, lo, hi):
    c = H[:,lo:hi,None,:] * W2o[None,None,:,:]       # [E,T,7,256]
    return np.sqrt((c**2).sum(2)).mean((0,1))        # per unit RMS-ish contribution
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