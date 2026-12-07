HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim/handle-top level ~12 steps earlier than in training while still 4-8 cm inside the bar, and the downward push wedges the arm on the loop/rim.

The surrogate reproduces the recorded crossing statistics (train 16 mm vs target 47 mm inward at the bar+20 mm crossing) and shows that neither a plain lateral-gain increase (×3 → 30 mm median) nor slowing the shoulder (×0.25 → 35 mm, and 26% of training approaches become too slow) gives training-like approach geometry, because lateral joint speed and the open-loop descent rate are both saturated. A different, geometry-based perception edit is to make the policy aim at a point *outward of the handle in proportion to its height above it* — an approach ramp from outside-above — by mixing the g2h_z column into the g2h_y column of W0 (robot0: g2h_y' = g2h_y + c·g2h_z; robot1: g2h_y' = g2h_y − c·g2h_z, with the corresponding b0 correction; exact and linear in normalised inputs). The perceived shift vanishes at handle height, so the convergence point and the lift/hold phases are untouched. I will verify the weight implementation against an observation-level hook and evaluate c ∈ {0.5, 1, 1.5, 2} with the surrogate on target and training initial states.

```python
mean=NORM['obs_mean']; sd=std
def ramp_weights(c, base=None):
    Wn = {n: (load_original(n).copy() if base is None else base[n].copy()) for n in NAMES}
    # robot0: col14 (g2h0_y) gets + c * g2h0_z (col15); robot1: col17 gets - c * g2h1_z (col18)
    for (cy, cz, sign) in [(14,15,+1.0),(17,18,-1.0)]:
        Wn['W0'][:,cz] += sign*c*(sd[cz]/sd[cy])*Wn['W0'][:,cy]
        Wn['b0'] += sign*c*(mean[cz]/sd[cy])*Wn['W0'][:,cy]
    return Wn
def ramp_hook(c):
    def hook(o):
        o=o.copy(); o[14] = o[14] + c*o[15]; o[17] = o[17] - c*o[18]; return o
    return hook
Wr = ramp_weights(1.0)
o_test = O_tg[0,:30].astype(np.float64)
print('weights vs hook max |Δa|:', np.abs(policy_act(Wr, o_test) - policy_act(Wd, np.array([ramp_hook(1.0)(o) for o in o_test]))).max())
for c in [0.5,1.0,1.5,2.0]:
    evaluate(ramp_weights(c), f'ramp c={c}')
```