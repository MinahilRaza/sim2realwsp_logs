The turn-rate model says gain scaling would not help much on its own. The handle turn rate is dominated by j1 (β ≈ 0.011–0.013 per unit action) and j1 is saturated in 82% of turn-phase frames. The fitted coefficients are 0.86× in the target for j1 but only about 0.5× for j5 and j6. Scaling joints 0–6 by g from 1 to 3 therefore raises the predicted turn rate by only 1–3%, and the push is capped by j1's saturated torque.

So I need the policy to keep pushing with j1 until the handle is really turned, instead of switching to the pull pattern when the arm drifts into the pull-looking posture. Next I'll find where that switch lives. For each layer-0 unit I'll replace its activation on the stalled target frames by its mean on matched training push-phase frames (h in 1.0–1.2) and read the change in the output. These are forward passes only, with no derivatives. I'll then ablate the top-k units together to see how many are needed to restore the push pattern (j1 from −0.2 toward +1.2).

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