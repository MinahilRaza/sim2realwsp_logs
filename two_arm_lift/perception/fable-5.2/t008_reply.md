HYPOTHESIS: The target environment corrupts only the pot-position measurement (constant +0.0098 m world-x bias and iid ≈3 mm per-axis noise in pot_pos, handle0/1_xpos, gripper0/1_to_handle); because the policy aims its grippers 1 cm off in x, robot0's finger lands on top of handle0 instead of straddling it, so robot0 stays stuck 2-3 cm above the handle with its gripper open and never grasps.

Run 7 showed the behavioural mechanism in seeds 7, 37, 43: in training robot0's gripper descends to handle height by step 30 (gripper-to-handle z goes from −0.028 to ≈0) and closes; in the target it stops at z ≈ −0.02 to −0.03 (still above the handle), keeps the gripper open (command negative) and stays there for the rest of the episode, while robot1 grasps alone and only drags/rotates the pot. That is what a blocked descent from a lateral aiming error looks like, not gripper chatter. The cause-level repair is to subtract the measured bias where the network reads it: the five x-columns (0, 7, 10, 13, 16) of W0, compensated through b0, which is exact as long as input clipping is inactive. Before saving anything I will (1) check the normalisation scales and clipping for the 15 pot-related inputs, (2) build this candidate in memory and verify it reproduces the original policy on de-biased observations, (3) check at t=0 (identical true state) that it brings the target actions back to the training actions, and (4) measure how strongly bias and noise each move the action on clean training states by phase, to see whether noise needs separate treatment.

```python
W = {n: load_original(n) for n in NAMES}
print('NAMES', NAMES); print('NORM keys', list(NORM.keys()))
mean, var, eps, clipv = [np.asarray(NORM[k]) for k in ('obs_mean', 'obs_var', 'epsilon', 'clip_obs')]
std = np.sqrt(var + eps)
pot_cols = list(range(0, 3)) + list(range(7, 19))
xcols = [0, 7, 10, 13, 16]; ycols = [1, 8, 11, 14, 17]; zcols = [2, 9, 12, 15, 18]
print('clip_obs', clipv, ' std of pot-related inputs:')
for c in pot_cols:
    print('  col %2d  mean %.4f std %.4f   3mm noise = %.3f normalised;  1cm bias = %.3f' % (c, mean[c], std[c], 0.003/std[c], 0.0098/std[c]))
xn_tr = normalize(obs_tr.reshape(-1, 119)); xn_tg = normalize(obs_tg.reshape(-1, 119))
print('fraction of normalised inputs at clip: train %.5f target %.5f; pot cols: train %.5f target %.5f' % (
    (np.abs(xn_tr) >= clipv).mean(), (np.abs(xn_tg) >= clipv).mean(), (np.abs(xn_tr[:, pot_cols]) >= clipv).mean(), (np.abs(xn_tg[:, pot_cols]) >= clipv).mean()))
print('max |normalised| pot cols: train', np.round(np.abs(xn_tr[:, pot_cols]).max(0), 2), '\n target', np.round(np.abs(xn_tg[:, pot_cols]).max(0), 2))

# candidate A (in memory only)
bx = 0.0098
WA = {k: v.copy() for k, v in W.items()}
WA['b0'] = W['b0'] - W['W0'][:, xcols] @ (bx / std[xcols])

# check 1: equivalence with original policy on de-biased observations
O = obs_tg.reshape(-1, 119).astype(np.float64)
O_deb = O.copy(); O_deb[:, xcols] -= bx
aA = policy_act(WA, O); a_deb = policy_act(W, O_deb); a_or = policy_act(W, O)
print('check 1: max |act_A(obs) - act_orig(obs - bias)| =', np.abs(aA - a_deb).max(), '; mean |act_orig(obs) - act_orig(obs-bias)| =', np.abs(a_or - a_deb).mean())

# check 3: t=0 actions (same true state as train)
a_tr0 = act_tr[jm][:, 0]
a_or0 = policy_act(W, obs_tg[:, 0]); a_A0 = policy_act(WA, obs_tg[:, 0])
print('check 3 (t=0): rms(act_orig(target obs) - train act) = %.4f ; rms(act_A(target obs) - train act) = %.4f' % (
    np.sqrt(((a_or0 - a_tr0) ** 2).mean()), np.sqrt(((a_A0 - a_tr0) ** 2).mean())))
print('  recorded target action == act_orig(target obs)? max diff', np.abs(act_tg.reshape(-1, 16) - a_or).max(), ' train:', np.abs(policy_act(W, obs_tr.reshape(-1, 119)) - act_tr.reshape(-1, 16)).max())

# check 4: effect of bias and noise on actions for clean training states, by task stage
rng = np.random.default_rng(0)
Otr = obs_tr.reshape(-1, 119).astype(np.float64)
a0 = policy_act(W, Otr)
Ob = Otr.copy(); Ob[:, xcols] += bx
ab = policy_act(W, Ob)
nz = rng.normal(0, 0.003, size=(Otr.shape[0], 3))
On = Otr.copy()
for k, cols in enumerate((xcols, ycols, zcols)): On[:, cols] += nz[:, [k]]
an = policy_act(W, On)
tt = np.tile(np.arange(500), obs_tr.shape[0])
labels = ['j0', 'j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'grip']
for lo, hi in ((0, 20), (20, 45), (45, 100), (100, 500)):
    m = (tt >= lo) & (tt < hi)
    print(f'steps {lo}-{hi}:')
    print('   mean action shift from +x bias  r0:', np.round((ab - a0)[m, :8].mean(0), 3), '\n                                   r1:', np.round((ab - a0)[m, 8:].mean(0), 3))
    print('   rms action change from noise    r0:', np.round(np.sqrt(((an - a0)[m, :8] ** 2).mean(0)), 3), '\n                                   r1:', np.round(np.sqrt(((an - a0)[m, 8:] ** 2).mean(0)), 3))
    print('   std of clean action             r0:', np.round(a0[m, :8].std(0), 3), '\n                                   r1:', np.round(a0[m, 8:].std(0), 3))
```