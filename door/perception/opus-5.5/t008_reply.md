HYPOTHESIS: The constant +1 cm world-x bias (plus 3 mm noise) on handle_pos makes the policy misjudge its position relative to the handle near the end of the approach. It then never commands the gripper-open/straddle manoeuvre that precedes turning: a[7] dithers and the fingers stay closed. The closed fingers jam against the handle, with a[2] saturated at −1, and the arm sits in a stall about 4–5 cm from the handle.

The matched episode 5 diverges right where the approach ends (t≈30–42). In training, the gripper opens (a[7]=−1, finger qpos 0.007→0.038) as the eef moves +x and −y onto the handle. Then it turns the handle with open fingers. In the target, from almost the same true state, the observed x error is 1 cm larger. The gripper stays closed (qpos ≈ 0.006), a[7] alternates between about +0.9 and −0.65, a[2] stays at −1, and the eef freezes at true error (0.011, −0.049, 0.015) for the rest of the episode. Next I'll check that policy_forward reproduces the recorded actions. Then I'll run the key counterfactual: on the target observations, subtract the 1 cm x bias from handle_pos and handle_to_eef[0], optionally also smooth the noise, and see whether the actions at stall states move toward what the policy did in training at the same true states (gripper open, arm moving +x/−y). If correcting the bias in the input turns the stall-state actions into training-like approach actions, the bias is causal and the fix belongs in the input pathway.

```python
W = {k: load_original(k) for k in NAMES}
x, p0, h0, p1, h1, out = policy_forward(W, o_tr[0])
print('reproduce train actions max err', np.abs(np.clip(out,-1,1)-tr['actions'][0]).max())
x, p0, h0, p1, h1, out = policy_forward(W, o_tg[5])
print('reproduce target actions max err', np.abs(np.clip(out,-1,1)-tg['actions'][5]).max())
print('NORM keys', NORM.keys() if hasattr(NORM,'keys') else type(NORM))
std = np.sqrt(NORM['obs_var']+NORM['epsilon']); mu=NORM['obs_mean']
print('obs std handle_pos', std[3:6].round(4), 'handle_to_eef', std[10:13].round(4), 'door_pos', std[0:3].round(4), 'eef', std[49:52].round(4))
print('clip_obs', NORM['clip_obs'])
def corrected(o, bx=0.01):
    o2 = o.copy(); o2[...,3]-=bx; o2[...,10]-=bx; return o2
# counterfactual at target ep5 stall states
a_orig = policy_act(W, o_tg[5,30:130:6]); a_corr = policy_act(W, corrected(o_tg[5,30:130:6]))
print(np.c_[np.arange(30,130,6), a_orig.round(2), a_corr.round(2)])
```