HYPOTHESIS: The target environment does not move the carton. It corrupts the carton-position sensor: observed milk_pos = true + (+0.015, +0.015, 0) m plus white noise of std ≈ 3 mm. Fitting the true position from reward-derived distances recovers exactly the training position. milk_to_eef_pos is probably derived from the corrupted value, so the policy's estimate of where the carton sits relative to the hand is off by about 2 cm.

In training, the reward-implied distance matches the observed distance exactly (max error 0.0). In target, a static carton position fitted from the reward-implied true distances equals the training position to within a millimetre. The observation sits at obs − true ≈ (0.0150, 0.0153, −0.0002) in every seed, with std ≈ 3 mm noise around it. This confirms a sensor bias plus noise, not a real displacement. Next I need to know how milk_to_eef_pos (the gripper-frame relative position) is corrupted. I will rotate the target m2e back to world frame with the previous step's eef_quat and subtract the true relative position. I will also check whether the residual equals the same bias, and whether its noise matches the milk_pos noise of step t−1 (derived) or is independent. I will also look at the normalisation std of these fields, to judge how large 1.5 cm and 3 mm are in the network's input units.

```python
# true carton position per target episode (static period) from reward fit
true_pos = {}
for e in range(20):
    s = seeds[e]
    _,_,p,_ = analyze(tgo[e], tg['rewards'][e], tg['phases'][e], s, 'tg')
    true_pos[e]=p
print('obs-true offsets all eps:', np.array([tgo[e,1:40,7:10].mean(0)-true_pos[e] for e in range(20)]).mean(0))
# m2e residual in world frame over static period steps 1..40
for e in range(4):
    o = tgo[e]; p = true_pos[e]
    t = np.arange(1, 40)
    R = Rot.from_quat(o[t-1,52:56])
    m2e_world = R.apply(o[t,0:3])
    true_rel = p - o[t-1,49:52]
    resid = m2e_world - true_rel
    milk_noise_prev = o[t-1,7:10]-p
    milk_noise_cur = o[t,7:10]-p
    print(seeds[e], 'm2e world resid mean', resid.mean(0), 'std', resid.std(0))
    print('   corr with milk err prev', [np.corrcoef(resid[:,k], milk_noise_prev[:,k])[0,1].round(3) for k in range(3)],
          'cur', [np.corrcoef(resid[:,k], milk_noise_cur[:,k])[0,1].round(3) for k in range(3)],
          'max|resid - milkerr_prev|', np.abs(resid-milk_noise_prev).max().round(5))
nm = NORM['obs_mean']; nv = NORM['obs_var']; eps = NORM['epsilon']; print('eps', eps, 'clip', NORM['clip_obs'])
sd = np.sqrt(nv+eps)
print('m2e mean/sd', nm[0:3], sd[0:3]); print('milk_pos mean/sd', nm[7:10], sd[7:10]); print('eef mean/sd', nm[49:52], sd[49:52])
```