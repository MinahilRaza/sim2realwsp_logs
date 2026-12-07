HYPOTHESIS: The target environment corrupts only the carton-position observation: milk_pos_obs = true + b + n_t and milk_to_eef_pos_obs = clean + R_t^T (b + n_t), with b ≈ (+1.49, +1.50, 0) cm constant, n_t ≈ 3 mm white noise, and R_t the current gripper rotation. The policy aims about 2.1 cm off the real carton.

Model A reproduces the target milk_to_eef_pos at rest steps essentially exactly (median error 2e-8 m, max 1.3e-4 m). So I now have an exact generative model of the target sensor and can apply it to the training rollouts as a counterfactual. One assumption remains unchecked: that b stays constant late in the episode, when the carton has been moved and its true position is unknown. I can test this with the ground-truth "over compartment" and "place" flags in the target rollouts. Near compartment boundaries, these flags should agree with the de-biased position (observed − b) better than with the raw observation. If b were transient or drifting, the raw observation would agree as well or better.

```python
lo = np.array([-0.095, 0.035]); hi = np.array([0.10, 0.28])
ph_names = list(tg['phase_names']); print(ph_names)
def over(p): return np.all((p[...,:2]>=lo)&(p[...,:2]<=hi),axis=-1)
def inside(p): return over(p) & (p[...,2]>0.80) & (p[...,2]<0.90)
# place flag after step t corresponds to obs at t+1
pl = tg['phases'][:,:-1,4]; mo = o_tg[:,1:,F['milk_pos']]
for name, p in [('raw',mo), ('debiased',mo-bias)]:
    a = (inside(p)==pl)
    print(name, 'place-flag agreement', a.mean().round(4), 'disagree', (~a).sum())
# restrict to late steps (t>150) to test constancy late
for name, p in [('raw',mo), ('debiased',mo-bias)]:
    a = (inside(p[:,150:])==pl[:,150:])
    print(name, 'late (t>150) disagree', (~a).sum(), 'of', a.size)
# same check on train for sanity (no bias)
pl_tr = tr['phases'][:,:-1,4]; mo_tr = tr['obs'][:,1:,F['milk_pos']]
print('train raw disagree', (inside(mo_tr)!=pl_tr).sum())
```