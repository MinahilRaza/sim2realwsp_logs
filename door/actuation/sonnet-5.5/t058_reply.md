HYPOTHESIS: The target controller is about 0.56× as stiff with a 2-step action delay, so handle turning is slow and force-limited. The arm then drifts in its redundant joints into a pull-looking posture, and the posture-keyed policy stops pushing with j1 while the handle is still at about 1.1 rad.

The turn-rate model showed the push is capped by j1 (saturated in 82% of turn-phase frames), so a pure gain increase would add only 1–3% turn rate. What matters is that j1 keeps pushing until the handle is really turned, and the policy currently ignores `handle_qpos` for that decision. I'm resending the layer-0 unit ablation. It replaces each unit's activation on the stalled target frames with its mean on matched training push-phase frames (a forward-pass counterfactual only), then ablates the top-k units together. If a modest set of units restores j1 from −0.2 to about +1.2, the switch is localized enough to gate it with the handle angle through W0's `handle_qpos` column. If recovery needs most of the 256 units, the phase representation is distributed and I should look at a different route.

```python
Wc = {n: load(n) for n in NAMES}
Sx = S.copy()               # stalled target frames (350)
Rx = R.copy()               # matched train push-phase mean (tiled)
def fwd_from_h0(h0, W=Wc):
    h1 = np.tanh(h0 @ W['W1'].T + W['b1'])
    return h1 @ W['W2'].T + W['b2']
_, pre0_S, h0_S, _, h1_S, out_S = policy_forward(Wc, Sx)
_, pre0_R, h0_R, _, h1_R, out_R = policy_forward(Wc, Rx)
h0_S, h0_R = np.asarray(h0_S), np.asarray(h0_R)
out_S, out_R = np.asarray(out_S), np.asarray(out_R)
print('check recompute:', np.abs(fwd_from_h0(h0_S)-out_S).max().round(6))
dh0 = (h0_R - h0_S).mean(0)               # per-unit mean activation shift stall->push-phase
print('units with |mean shift|>0.5:', int((np.abs(dh0)>0.5).sum()), ' >0.2:', int((np.abs(dh0)>0.2).sum()), ' of 256')
# single-unit ablation: set unit u to its push-phase mean in the stalled frames
base_out = out_S.mean(0)
eff = np.zeros((256, 8))
hR_mean = h0_R.mean(0)
for u in range(256):
    H = h0_S.copy(); H[:, u] = hR_mean[u]
    eff[u] = fwd_from_h0(H).mean(0) - base_out
tot = out_R.mean(0) - base_out
print('total stall->push shift (pre-clip, mean):', np.round(tot,2))
order = np.argsort(-np.abs(eff[:,1]))
print('top-15 units by |effect on j1|:')
for u in order[:15]:
    print(f' u{u:3d} h0 stall {h0_S[:,u].mean():+.2f} -> push {hR_mean[u]:+.2f} | d out j0..j3 {np.round(eff[u,:4],3)}')
# cumulative ablation of top-k units (by j1 effect, sign-aligned with needed shift)
need = np.sign(tot[1])
cand = np.argsort(-(eff[:,1]*need))
print('\ncumulative joint ablation of top-k units: mean pre-clip output j0..j6')
for k in [1,3,5,10,20,40,80,128,256]:
    H = h0_S.copy(); idx = cand[:k]; H[:, idx] = hR_mean[idx]
    print(f' k={k:3d}', np.round(fwd_from_h0(H).mean(0)[:7],2))
print(' target(push)', np.round(out_R.mean(0)[:7],2), ' stall', np.round(base_out[:7],2))
```