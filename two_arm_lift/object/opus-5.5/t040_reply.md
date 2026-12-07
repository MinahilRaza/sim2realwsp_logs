HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The policy's feedforward approach is driven by a saturated shoulder (joint 1 pre-activation ≈ 3) and stopped only by contact. In target it reaches bar-contact height after ~15 steps while still ~5 cm inboard (training: step ~25, ~1.8 cm inboard), so the fingertips land on the handle bars and jam. The lift also stops at about the training absolute height, leaving the bottom marginal.

The new metric, outward position at bar-contact height, separates the environments cleanly. Training crosses at −1.8/−2.2 cm around step 25. Both target successes and failures cross at −4.7…−5.5 cm around step 14–16, so even the successes jam first and recover later. The model reproduces this (−4.8 cm). An additive Cartesian "up" correction on the pre-clip actions did not help, because the shoulder pre-activation (≈ 3) stays saturated. Any effective approach edit must bring the shoulder drive into its linear range during the approach. I'll measure how far shoulder-row scaling by 0.3/0.2/0.15/0.1 moves the crossing point for target starts (wanted: ≈ −2 cm at step ~25) and what it does to training starts (wanted: little change). This tests whether "how strongly the shoulder acts" is a sufficient lever.

```python
for c in [1.0, 0.3, 0.2, 0.15, 0.1]:
    Wc = scaled_shoulder(Wo, c)
    tT,_ = rollout_fn(lambda o: policy_act(Wc, o), To[:,0], 50); tR,_ = rollout_fn(lambda o: policy_act(Wc, o), Ro[:,0], 50)
    rs = []
    for traj in [tT, tR]:
        for r in [0,1]:
            o_, i_ = crossing_out(traj, r, smax=50)
            rs.append((np.nanmedian(o_).round(2), int(np.median(i_[i_>=0])) if (i_>=0).any() else -1, np.isnan(o_).mean().round(2)))
    print(f'c={c}: TARGET crossing (out, step, frac never) r0 {rs[0]} r1 {rs[1]} | TRAIN r0 {rs[2]} r1 {rs[3]}')
```