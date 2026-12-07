HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white Gaussian noise of 3 mm std per axis; both errors pass unchanged into handle_to_eef_pos, shifting 256 first-layer pre-activations by a fixed vector, so the policy positions the gripper about 1 cm off and is blocked short of the handle in about a third of episodes.

Run 11 localises the fault and confirms it causally. The bias adds a fixed shift to the first-layer pre-activations (mean magnitude 0.059, largest 0.24), about two thirds of it through the handle_to_eef_pos x column and one third through the handle_pos x column. Subtracting that shift from b0 at full strength reproduces the original policy on bias-removed observations to within 2e-6, and the error against the intended action has a clear minimum at strength 1.0 (0.033, down from 0.097), rising symmetrically at 0.75 and 1.25. The effect is spread across the layer: correcting only the 10 most-shifted units leaves 0.079 and the top 100 still leave 0.036, so no small set of units can be patched instead. The residual 0.033 at full strength is the noise-only effect. Next I will record these findings in the notes file and compare this first-layer correction against fundamentally different alternatives, with numbers for both environments: compensating the average effect deeper in the network (b1 or b2), and re-reading the handle x position from the clean door sensors instead of the faulty one.

```python
notes = r"""# NOTES (door-opening policy repair)

## Diagnosis (runs 1-10)
- Target success 14/20 (train matched 18/20; train overall 94/100). Mean return 254.5 vs 346.5.
- ONLY handle_pos (obs 3-5) differs at t=0; handle_to_eef_pos (obs 10-12) = handle_pos - eef_pos still holds, so it inherits the error.
- Kinematic model of true handle site fitted on clean train data (door_pos, hinge, handle_qpos, per-episode yaw): rms 0.02 mm, max 0.2 mm.
- Target sensor error = observed - model: constant bias (+0.0100, 0.0000, 0.0000) m in WORLD frame (per-episode spread 0.1 mm, constant over the episode,
  door-frame spread 0.7 mm -> world-frame offset), plus white Gaussian noise std 3.0 mm per axis (lag-1 autocorr ~0, kurtosis ~0).
- Rewards in target match the MODEL handle position (rms 3e-5), not the observed one (rms 9.3e-3) -> handle is physically unchanged; it is a sensor fault.
- No other field noisy (second differences equal), arm dynamics unchanged in early free-space steps.
- Failure signature: gripper blocked ~4-5 cm short of handle along world y, handle never turned (eps 5,7,9,11,19), ep 12 stalls at hq 0.51, eps 0,8,16 slow (t_turn 243-286 vs ~90).
  Engaged episodes sit ~0.8 cm further +x relative to true handle than matched train -> policy regulates the biased reading.
- Noise alone: action jitter std <= 0.08/step, mean shift < 0.003, eef high-freq jitter 0.170 mm vs 0.166 mm train -> filtered by arm. Bias is the cause.

## Localisation (run 11)
- Bias shifts first-layer pre-activations by dpre = W0[:,3]*0.01/sd[3] + W0[:,10]*0.01/sd[10] (0.2804 and 0.5640 normalised units). mean|dpre| 0.059, max 0.24.
- Handle inputs never near clip (max |x| 4.8 vs clip 10) -> b0 correction is exact.
- Strength sweep b0 - s*dpre: rms vs intended action 0.097 (s=0), 0.057 (0.5), 0.033 (1.0, min), 0.058 (1.5), 0.101 (2.0). At s=1 identical to original on bias-removed obs (2e-6).
- Distributed: top 10 units -> 0.079, top 100 -> 0.036, all 256 -> 0.033. handle_to_eef-x column alone -> 0.0415, handle_pos-x alone -> 0.078.

## Candidate fix A (current best, not yet saved): b0 <- b0 - dpre
"""
open('/work/notes.md', 'w').write(notes)

# precise bias estimate with standard error
est = res.reshape(-1, 3).mean(0); se = res.reshape(-1, 3).std(0) / np.sqrt(res.shape[0] * res.shape[1])
print('bias estimate (m):', est, ' standard error:', se)
print('per-episode bias vs yaw / door xy correlations (x-bias):', np.corrcoef(yaw, res.mean(1)[:, 0])[0, 1], np.corrcoef(dpT[:, 0, 0], res.mean(1)[:, 0])[0, 1], np.corrcoef(dpT[:, 0, 1], res.mean(1)[:, 0])[0, 1])

# ---------- alternatives ----------
W1, b1, W2, b2 = (W[k].astype(np.float64) for k in ('W1', 'b1', 'W2', 'b2'))
Otr_all = O_tr.reshape(-1, 64); a_tr_orig = policy_act(W, Otr_all)
x_, pre0_c, h0_c, pre1_c, h1_c, out_c = policy_forward(W, O_clean.reshape(-1, 64))      # clean target obs
x_, pre0_b, h0_b, pre1_b, h1_b, out_b = policy_forward(W, O_nonoise.reshape(-1, 64))    # biased, noise-free
cands = {}
cands['orig'] = dict(W)
cands['A: b0 -= dpre (input reading)'] = act_with(b0 - dpre)
WB1 = dict(W); WB1['b1'] = (b1 - (pre1_b - pre1_c).mean(0)).astype(np.float32); cands['B1: b1 -= mean shift of layer-2 input'] = WB1
WB2 = dict(W); WB2['b2'] = (b2 - (out_b - out_c).mean(0)).astype(np.float32); cands['B2: b2 -= mean action shift'] = WB2
# C: stop reading handle x; substitute door-based estimate with the train-mean offset (clean, unbiased in both envs, loses yaw/hinge/handle-angle dependence in x)
relx_mean = float((fld(O_tr, 'handle_pos')[..., 0] - fld(O_tr, 'door_pos')[..., 0]).mean())
W0c = W0.copy(); b0c = b0.copy()
# handle_x_norm = (door_x + relx - mu3)/sd3 = door_x_norm*sd0/sd3 + (mu0 + relx - mu3)/sd3
W0c[:, 0] += W0[:, 3] * sd[0] / sd[3]; b0c += W0[:, 3] * (mu[0] + relx_mean - mu[3]) / sd[3]; W0c[:, 3] = 0
# handle_to_eef_x_norm = (door_to_eef_x + relx - mu10)/sd10
W0c[:, 7] += W0[:, 10] * sd[7] / sd[10]; b0c += W0[:, 10] * (mu[7] + relx_mean - mu[10]) / sd[10]; W0c[:, 10] = 0
cands['C: read handle x from door sensors'] = act_with(b0c, W0c)
print('\n%-42s | target: rms vs intended (all / J4 / grip) | train: rms change vs original (all / J4 / grip)' % 'candidate')
for nm, Wc in cands.items():
    at = policy_act(Wc, Otg); ar = policy_act(Wc, Otr_all)
    et, er = rms(at, a_int), rms(ar, a_tr_orig)
    print(f'{nm:42s} | {np.sqrt(((at - a_int) ** 2).mean()):.4f} / {et[3]:.4f} / {et[7]:.4f}                | {np.sqrt(((ar - a_tr_orig) ** 2).mean()):.4f} / {er[3]:.4f} / {er[7]:.4f}')
```