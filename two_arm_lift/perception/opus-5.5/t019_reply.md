HYPOTHESIS: The target's pot-position sensor adds a constant +0.0099 m world-x bias (plus σ≈2.9 mm white noise) to all 15 pot-derived inputs. The policy servos onto the biased handle positions and closes about 0.8 cm off, causing missed and insecure grasps and drops.

None of the five x columns of the pot-derived fields (0, 7, 10, 13, 16) is ever clipped in 120 000 recorded states. The only pot-derived clipping is g0h0 z (col 15, 13 states with the pot ~27 cm away, i.e. fallen). So a first-layer bias correction is mathematically identical to feeding the network bias-free observations. I will now build fix A: b0' = b0 − Σ_{c∈xcols} W0[:, c] · 0.0099 / sd_c, an edit of what the policy reads from its inputs. The offline check: on every recorded state, the edited policy must reproduce the original policy evaluated on obs − (0.0099, 0, 0) to float precision. I will also report the size and phase distribution of the action changes in the target data, and the change in the training data, where the edit introduces a -1 cm perceived offset. I will save the edit only if the equivalence holds.

```python
W_orig = {k: load_original(k) for k in NAMES}
xcols = np.array([0,7,10,13,16])
BIAS_X = 0.0099
b0_A = W_orig['b0'] - W_orig['W0'][:, xcols] @ (BIAS_X / sd[xcols])
W_A = dict(W_orig); W_A['b0'] = b0_A.astype(W_orig['b0'].dtype)
def shift_obs(obs, b):
    o = obs.copy()
    for c0 in [0,7,10,13,16]: o[..., c0:c0+3] -= b
    return o
bvec = np.array([BIAS_X,0,0])
Otg = tg['obs'].reshape(-1,119); Otr = tr['obs'].reshape(-1,119)
eq_tg = np.abs(policy_act(W_A, Otg) - policy_act(W_orig, shift_obs(Otg,bvec))).max()
eq_tr = np.abs(policy_act(W_A, Otr) - policy_act(W_orig, shift_obs(Otr,bvec))).max()
print('equivalence error target', eq_tg, 'train', eq_tr)
# action changes by phase in target
A_old = policy_act(W_orig, Otg); A_new = policy_act(W_A, Otg)
ph = tg['phases'].reshape(-1,6)
held = (ph[:,2]&ph[:,3]); pre = ~(ph[:,0]|ph[:,1]|ph[:,2]|ph[:,3])
for nm,m in [('all',np.ones(len(ph),bool)),('pre-reach',pre),('both grasped',held)]:
    d = A_new[m]-A_old[m]
    print(nm, 'n',m.sum(),'mean dA', d.mean(0).round(3)); print('     rms dA', np.sqrt((d**2).mean(0)).round(3))
save_edit('b0', W_A['b0'])
print(edited())
```