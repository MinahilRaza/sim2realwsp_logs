HYPOTHESIS: The policy's phase/progress cue is a posture coordinate s (eef tilt + shoulder/elbow swivel) that tracks task progress in training; in the target, compliant/latent actuation drives s to ≈ +8 during the handle turn, so the policy behaves as if the door were open and stops pushing the handle before the latch releases.

The comparison confirms the alternatives do not address the recorded failures: output gain ×1.25/×1.5 leaves the stall a[1] at 0.11-0.12 (all it does is amplify the already-saturated pattern), velocity-lead compensation leaves it at 0.11 and does not even reduce the mismatch to the policy's action on the true 2-steps-later state (0.177 vs 0.174), and quaternion attenuation only partly restores a[1] (0.63) while perturbing training actions 2-3× more than the re-route; the re-route is insensitive to which failing episodes define d̂ (cos = 1.0000). Remaining checks before finalising: the distribution (not just mean) of action changes in training, especially the first 60 steps and the grasp moment, and the hidden-layer effect (pre-activation shifts, saturation) to make sure no unit is pushed into permanent saturation.

```python
Wc = current_weights()
A_new = np.stack([policy_act(Wc, O_tr[e]) for e in range(100)]); A_old = np.stack([policy_act(W, O_tr[e]) for e in range(100)])
d = np.abs(A_new - A_old)
print('training all steps: mean |Δa| %.3f, 95th pct %.3f, 99th pct %.3f, frac |Δa|>0.5: %.4f' % (d.mean(), np.percentile(d, 95), np.percentile(d, 99), (d > 0.5).mean()))
print('steps 0-20: mean |Δa| %.3f max %.3f' % (d[:, :20].mean(), d[:, :20].max()))
print('steps 20-60: mean |Δa| %.3f 99pct %.3f' % (d[:, 20:60].mean(), np.percentile(d[:, 20:60], 99)))
grasp = (np.linalg.norm(O_tr[:, :, 10:13], axis=-1) < 0.07) & (O_tr[:, :, 13] < 0.05)
print('grasp moment (dist<0.07, handle<0.05): mean |Δa| %.3f per action %s' % (d[grasp].mean(), d[grasp].mean(0).round(3)))
# per-phase 95th percentiles
for k in ['approach', 'turn', 'release', 'open']:
    print(f'{k}: mean {d[pm_tr[k]].mean():.3f} 95pct {np.percentile(d[pm_tr[k]], 95):.3f} per-action mean {d[pm_tr[k]].mean(0).round(3)}')
# hidden layer effect on training data
Osub = O_tr.reshape(-1, 64)[sub]
_, p0o, h0o, _, h1o, _ = policy_forward(W, Osub); _, p0n, h0n, _, h1n, _ = policy_forward(Wc, Osub)
dp = p0n - p0o
print('pre0 shift: mean |Δ| %.3f, 99pct %.3f; typical |pre0| %.2f' % (np.abs(dp).mean(), np.percentile(np.abs(dp), 99), np.abs(p0o).mean()))
print('h0 saturation (|h0|>0.99) frac: orig %.3f new %.3f ; h1: orig %.3f new %.3f' % ((np.abs(h0o) > 0.99).mean(), (np.abs(h0n) > 0.99).mean(), (np.abs(h1o) > 0.99).mean(), (np.abs(h1n) > 0.99).mean()))
print('units always saturated same sign on training (orig/new):', ((np.abs(h0o) > 0.99).all(0)).sum(), ((np.abs(h0n) > 0.99).all(0)).sum())
# target: pre-activation shift at stall for the top-gain units (should be ~ -g*8.4)
_, p0s_o, _, _, _, _ = policy_forward(W, Ost); _, p0s_n, _, _, _, _ = policy_forward(Wc, Ost)
print('stall pre0 shift top units', (p0s_n - p0s_o).mean(0)[top].round(2))
```