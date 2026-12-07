HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.5 vs 1); the policy's learned velocity-damping terms are tuned for the critically damped arm and are ~2 action-units/(rad/s) too weak per robot0 joint, so robot0 overshoots and knocks/tilts the pot.

The learned damping is spread over many units (the ten strongest units carry only about a third of it, and other units push the other way), and its slope is roughly constant across velocity bins, so no small set of existing units can be amplified surgically; an explicit added pathway is the cleaner alternative. Before freeing layer-0 units, I check whether any existing layer-0 unit is already essentially a detector of a single robot0 joint velocity (most of its pre-activation variance from one velocity input), which could be reused without any ablation cost; otherwise I free the 7 cheapest layer-0 units. Then I build the damping pathway (α=1.5 per rad/s in layer 0, identity in layer 1, gain −c/α into robot0 joint outputs) with c computed from the model, and check its effective slopes.

```python
pre0_all = X_all@W['W0'].T + W['b0']
var_pre = pre0_all.var(0)
expl = (W['W0'][:,40:47]**2) * X_all[:,40:47].var(0)   # [256,7]
frac = expl / var_pre[:,None]
print("max fraction of pre-activation variance from a single robot0 velocity input, per joint:", frac.max(0).round(3), " units:", frac.argmax(0))
frac_allv = expl.sum(1)/var_pre
print("units with >30% variance from all robot0 vel inputs:", np.sum(frac_allv>0.3), np.argsort(-frac_allv)[:10], np.sort(frac_allv)[::-1][:10].round(2))
```