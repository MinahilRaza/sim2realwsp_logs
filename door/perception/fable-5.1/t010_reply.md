HYPOTHESIS: the target's handle-position sensor is biased by +1 cm in world x (and has 3 mm noise); the policy aims to open its fingers ~2 cm beyond the lever tip, so the bias moves the opening point 1 cm toward the bar and the door-side finger collides with the lever tip and jams.

The single-step trace confirms the mechanism: in training ep 7 the fingers open at t≈38–44 with the eef at x≈0.035–0.042 relative to the door (true tip at 0.062, ≈2 cm clearance; the lever extends from a pivot at x≈0.168 toward −x, verified from the arc at hq=0.73), whereas in the target the policy already commands open at t=30 with the eef at x≈0.050–0.055 (observed h2e x = 0.0166 ≈ training's value 1 cm later), and finger 1 never opens (stuck at 0.000) while finger 2 reaches only −0.017: the lever tip blocks it. Now I will (1) verify the bias is a fixed world-frame offset also late in the episodes and uncorrelated with door yaw, and (2) quantify by forward passes on clean training observations how much the +1 cm bias alone, and the 3 mm noise alone, change the actions during the approach phase, to decide whether correcting only the bias suffices or the noise sensitivity also needs reducing.

```python
W = current_weights()
mean, std = NORM['obs_mean'], np.sqrt(NORM['obs_var']+NORM['epsilon'])
print("std of handle_pos / h2e channels:", std[3:6], std[10:13], " door_pos", std[0:3], " door_to_eef", std[7:10])
# bias vs yaw: yaw proxy = training offset angle minus its mean
yaw = ang_tr - ang_tr.mean()
print("corr(y-bias, yaw) =", np.corrcoef(bias[:,1], yaw)[0,1], " slope", np.polyfit(yaw, bias[:,1],1)[0], " (physical door-frame shift would give slope ~0.01)")
# late-episode bias check: episodes where both succeeded, last 50 steps
both = [e for e in range(20) if tr['success'][e] and tg['success'][e]]
late = np.array([ (off_tg[e,-50:].mean(0) - off_tr[e,-50:].mean(0)) for e in both])
print("late bias (last 50 steps, successes):\n", late.round(4)); print("hq last step tr/tg", f(o_tr,'handle_qpos')[both,-1,0].round(2), f(o_tg,'handle_qpos')[both,-1,0].round(2))
# action sensitivity on clean training obs (approach phase t<80)
O = tr['obs'][:, :80].reshape(-1,64)
a_clean = policy_act(W, O)
Ob = O.copy(); Ob[:,3]+=0.01; Ob[:,10]+=0.01
a_bias = policy_act(W, Ob)
rng = np.random.default_rng(0)
On = O.copy(); On[:,[3,4,5,10,11,12]] += rng.normal(0,0.003,size=(len(O),6))
a_noise = policy_act(W, On)
print("RMS action change due to bias:", np.sqrt(((a_bias-a_clean)**2).mean(0)).round(3))
print("RMS action change due to noise:", np.sqrt(((a_noise-a_clean)**2).mean(0)).round(3))
print("RMS action step-to-step change (clean):", np.sqrt((np.diff(tr['actions'][:, :80],axis=1)**2).mean((0,1))).round(3))
```