HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so the outer finger lands on top of the bar (or the inner finger on the rim) about 5 cm inward. The policy then pushes down harder than outward and stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

E3 balances the stall forces as intended:

| Robot | Down / out before (mm/step) | Down / out after E3 |
|---|---|---|
| robot0 | -23 / +16 | -4.9 / +17.6 |
| robot1 | -19 / +9 | +1.2 / +10.9 |

It keeps the +2.1 cm hold raise and does not cause hovering in the model.

The cost of repurposing is not negligible, though. In training states the actions change by 0.055 on average while grasped but not yet lifted (95th percentile 0.19). Those phases also occur in the target, so this side effect hits the target too. It comes from mean-ablating the nine repurposed units (six h0, three h1), chosen by importance averaged over all states, which are dominated by the hold.

I will re-rank units by importance on a phase-stratified set: approach, grasped-not-lifted and lifted from training, plus target states. Then I'll rebuild the same edit (E4) on the least disruptive units. It improves on E3 if the grasp-phase change clearly drops (for example below 0.03) while the gate behaviour and stall forces stay the same.

```python
def strat_set(seed=0):
    rs = np.random.default_rng(seed); parts_=[]
    for D in (tr, tg):
        ph_ = D['phases']; O_ = D['obs']
        cs_ = [(np.arange(500)[None,:]<40)&~ph_[...,2]&~ph_[...,3], (ph_[...,2]|ph_[...,3])&~ph_[...,4], ph_[...,4], ~ph_[...,4]&(np.arange(500)[None,:]>=40)]
        for mm in cs_:
            Ox = O_[mm]; parts_.append(Ox[rs.choice(len(Ox), min(500,len(Ox)), replace=False)])
    return np.concatenate(parts_)
Ostr = strat_set()
x_,p0_,H0_,p1_,H1_,out_ = policy_forward(orig, Ostr); a_ref = np.clip(out_,-1,1)
imp0s = np.zeros(256); imp1s = np.zeros(256)
for k_ in range(256):
    H0m = H0_.copy(); H0m[:,k_] = H0_[:,k_].mean()   # mean over stratified set
    a_k = np.clip(np.tanh(H0m@orig['W1'].T+orig['b1'])@orig['W2'].T+orig['b2'],-1,1); imp0s[k_] = np.abs(a_k-a_ref).mean()
    imp1s[k_] = np.abs(np.clip(out_ + np.outer(H1_[:,k_].mean()-H1_[:,k_], orig['W2'][:,k_]),-1,1)-a_ref).mean()
o0s = np.argsort(imp0s); o1s = np.argsort(imp1s)
print('h0 best:', [(int(k_), round(imp0s[k_],4)) for k_ in o0s[:10]])
print('h1 best:', [(int(k_), round(imp1s[k_],4)) for k_ in o1s[:6]])
print('current units imp0:', {k_: round(imp0s[k_],4) for k_ in [7,20,17,144,88,230]}, 'imp1:', {k_: round(imp1s[k_],4) for k_ in [150,70,155]})
# cumulative ablation (mean over Ostr) of a unit set
def cum_abl(h0s, h1s):
    H0m = H0_.copy(); H0m[:, h0s] = H0_[:, h0s].mean(0)
    H1m = np.tanh(H0m@orig['W1'].T+orig['b1']); H1m[:, h1s] = H1_[:, h1s].mean(0)
    return np.abs(np.clip(H1m@orig['W2'].T+orig['b2'],-1,1)-a_ref).mean()
print('cum current', round(cum_abl([7,20,17,144,88,230],[150,70,155]),4), '| cum best', round(cum_abl(list(o0s[:6]), list(o1s[:3])),4))
```