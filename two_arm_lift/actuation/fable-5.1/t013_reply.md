HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.5 vs 1); the policy's learned velocity-damping terms are tuned for the critically damped arm and are ~2 action-units/(rad/s) too weak per robot0 joint, so robot0 overshoots and knocks/tilts the pot.

There are no dead units, so adding an explicit damping pathway requires freeing low-influence units and paying a small, measurable cost. I'll rank units by their ablation effect (zero the outgoing weights and move the unit's mean contribution into the next bias) on all recorded states, for both layers, and check that freeing 7 units in each layer together changes the actions negligibly (mean |Δa| well below 0.02 — far smaller than the velocity-column rescale's collateral changes). If so, this gives a clean place to write the velocity-feedback term for robot0's seven joints; if the cheapest units are still costly, I'll reconsider amplifying the existing damping pathways instead.

```python
Xchk = X_all[::7]  # subsample of train+target states
def actions_from(Wc, X): return np.clip(preclip_from_x(Wc, X), -1, 1)
A_ref = actions_from(W, Xchk)
H0c = np.tanh(Xchk@W['W0'].T + W['b0']); H1c = np.tanh(H0c@W['W1'].T + W['b1'])
m0 = H0c.mean(0); m1 = H1c.mean(0)
# layer1 ablation cost (exact, since output is linear in h1 before clip): |W2[:,m]| * |h1_m - mean|
cost1 = np.array([np.abs(np.clip((H1c - m1[m])[:,None]*W['W2'][:,m][None,:] + (H1c@W['W2'].T + W['b2']) , -1,1) - A_ref).mean() for m in range(256)])
# careful: above adds; recompute properly
def abl1(m):
    Wc = {k: W[k].copy() for k in NAMES}; Wc['b2'] = Wc['b2'] + Wc['W2'][:,m]*m1[m]; Wc['W2'][:,m] = 0
    return np.abs(actions_from(Wc,Xchk)-A_ref).mean()
def abl0(k):
    Wc = {k2: W[k2].copy() for k2 in NAMES}; Wc['b1'] = Wc['b1'] + Wc['W1'][:,k]*m0[k]; Wc['W1'][:,k] = 0
    return np.abs(actions_from(Wc,Xchk)-A_ref).mean()
c1 = np.array([abl1(m) for m in range(256)]); c0 = np.array([abl0(k) for k in range(256)])
o1 = np.argsort(c1); o0 = np.argsort(c0)
print("layer1 cheapest units:", o1[:12], c1[o1[:12]].round(4), " median cost", np.median(c1).round(4))
print("layer0 cheapest units:", o0[:12], c0[o0[:12]].round(4), " median cost", np.median(c0).round(4))
free1 = o1[:7]; free0 = o0[:7]
Wc = {k: W[k].copy() for k in NAMES}
for m in free1: Wc['b2'] += Wc['W2'][:,m]*m1[m]; Wc['W2'][:,m]=0
for k in free0: Wc['b1'] += Wc['W1'][:,k]*m0[k]; Wc['W1'][:,k]=0
dA = actions_from(Wc,Xchk)-A_ref
print("combined 14-unit ablation: mean|dA| per action", np.abs(dA).mean(0).round(4), " max", np.abs(dA).max().round(3), " frac |dA|>0.1:", (np.abs(dA)>0.1).mean().round(4))
```