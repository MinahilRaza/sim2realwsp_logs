HYPOTHESIS: the cube is about three times heavier in the target environment; it is clamped off-centre between asymmetric fingers (a configuration absent from training), and the policy's extrapolated responses to both the off-centre cube reading and the asymmetric finger readings press the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

With the constant corrected, the builder passes all identity checks: it reproduces the saved edit exactly when the symmetric-finger option is off or when the fingers are symmetric, and it makes the policy invariant (to 2e-7) to sliding cube and fingers together along the finger axis, where the original changes its actions by up to 1.6. The behaviour numbers improve where they should and nowhere else:

| State group | Saved edit | With symmetric finger reading |
|---|---|---|
| Stall drive | +0.221 | +0.342 |
| Stall settling height (heavy cube) | 47.5 mm | 55.6 mm |
| Tilted jam (episode 16) drive | +0.261 | +0.458 |
| Other jam (episode 18) drive | -0.015 | +0.113 |

Training holds differ from the saved edit by 0.006, the approach by 0.0002, and pre-contact actions differ from the original by 0.0005 on average.

I will now save this version (finger-midpoint reading plus symmetric finger reading, tilt removal, load feed-forward). I re-verify from the saved files, run the time-window and per-episode change summary over all 120 recorded episodes as the robustness check, keep a copy in /work/best_2 (the earlier version stays in /work/best_1), and record it in the notes.

```python
W2c = build2(W)
for k in ('W0', 'b0', 'W2', 'b2'):
    save_edit(k, W2c[k])
Wsaved2 = current_weights()
print('edited tensors:', edited(), '| saved == candidate:', all(np.allclose(Wsaved2[k], W2c[k], atol=1e-7) for k in ('W0', 'b0', 'W1', 'b1', 'W2', 'b2')))
print('changed: W0 columns', np.unique(np.argwhere(Wsaved2['W0'] != W['W0'])[:, 1]).tolist(), '| W2 entries', np.argwhere(Wsaved2['W2'] != W['W2']).tolist(), '| b2 idx', np.argwhere(Wsaved2['b2'] != W['b2']).ravel().tolist())
print('size of changes: |dW0 col56|/|col56| %.2f, |dW0 col57|/|col57| %.2f, max |db0| %.3f, dW2 %s, db2 %s' % (
    np.linalg.norm(Wsaved2['W0'][:, 56] - W['W0'][:, 56]) / np.linalg.norm(W['W0'][:, 56]), np.linalg.norm(Wsaved2['W0'][:, 57] - W['W0'][:, 57]) / np.linalg.norm(W['W0'][:, 57]),
    np.abs(Wsaved2['b0'] - W['b0']).max(), (Wsaved2['W2'] - W['W2'])[[1, 3, 5], 125].round(4).tolist(), (Wsaved2['b2'] - W['b2'])[[1, 3, 5]].round(4).tolist()))

for nm, O in (('train (100 eps)', To), ('target (20 eps)', Go)):
    aB = policy_act(W, O.reshape(-1, 60)).reshape(O.shape[0], 500, 8); aN = policy_act(Wsaved2, O.reshape(-1, 60)).reshape(O.shape[0], 500, 8)
    dA = np.abs(aN[..., :7] - aB[..., :7]).mean(-1); fl = np.sign(aN[..., 7]) != np.sign(aB[..., 7])
    wins = [(0, 60), (60, 78), (78, 86), (86, 100), (100, 130), (130, 250), (250, 500)]
    print(f'{nm}: mean |d arm a| by window ' + ', '.join(f'{lo}-{hi}: {dA[:, lo:hi].mean():.3f}' for lo, hi in wins))
    print(f'{"":17s}a7 sign flips       ' + ', '.join(f'{lo}-{hi}: {fl[:, lo:hi].mean():.3f}' for lo, hi in wins))
    per_ep = dA[:, 86:].mean(1)
    print(f'{"":17s}largest post-contact change (episode, mean |d arm a|):', [(int(i), round(float(per_ep[i]), 3)) for i in np.argsort(-per_ep)[:8]], '| median episode', round(float(np.median(per_ep)), 3))

os.makedirs('/work/best_2', exist_ok=True)
for f in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', f), os.path.join('/work/best_2', f))
open('/work/notes.md', 'a').write(r"""
## Run 71-74: finger asymmetry reading (S1) added
- Even with G1, the policy responds to finger asymmetry itself: imposed finger midpoint -10 mm on training holds (cube still between fingers) -> drive -0.12 (= -6 mm).
  Training fingers are symmetric to 0.7 mm (target holds 2.9 mm, stall/jam ~10 mm), so this is extrapolation.
- S1: finger columns read only the half-opening: W0[:,56] = k*sd56, W0[:,57] = -k*sd57, k = 0.5*(w56/sd56 - w57/sd57), b0 += k*(mu56-mu57) - w56*mu56/sd56 - w57*mu57/sd57; then G1 terms added.
  G1+S1 makes the first layer invariant to sliding cube+fingers along the finger axis (checked: 2e-7; original up to 1.6 action change per 10 mm).
- build2(W) = G1 + S1 + E1 + F2. Identity checks: == best_1 when sym=0 and on symmetric fingers.
- SAVED run 74 -> /work/edited and /work/best_2 (best_1 = version without S1).
  Predicted: stall drive +0.342, settles 55.6 mm (heavy cube); jam16 +0.458; jam18 +0.113; frozen +0.093; holds +0.104 target (+1.8 mm), +0.060 train (+2.0 mm);
  pre-contact mean action change 0.0005; train hold |d arm a| vs best_1 0.006.
- Early closing in target ep6/ep18 is triggered by joint velocity/acceleration readings (hand stopped by heavy cube): not edited.
""")
print('saved copy: /work/best_2', sorted(os.listdir('/work/best_2')))
```