HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.5 vs 1); the policy's learned velocity-damping terms are tuned for the critically damped arm and are ~2 action-units/(rad/s) too weak per robot0 joint, so robot0 overshoots and knocks/tilts the pot.

That was just a broadcasting bug in a redundant line; I remove it and run the ablation ranking of units in both layers as planned (zero outgoing weights, move mean contribution into the next bias), then check the combined cost of freeing the 7 cheapest units in each layer.

```python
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