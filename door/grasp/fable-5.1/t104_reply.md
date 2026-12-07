HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and the eef reaching the lever; the policy's gripper command oscillates in sign during its own opening window, so a decisive "open" readout from the network's open-window detector units restores the margin while leaving the arm in distribution.

The 136+250 readout edit does what I predicted in the matched episodes: the edited a7 is negative at every step of the opening window (tg5: t30–60 all ≤ −0.2 instead of flipping to +0.43/+0.41/+0.31; tg14: t30–60 all negative instead of +0.31/+0.18/+0.23/+0.84), it leaves the turning phase mean unchanged (−0.03→+0.01) and reverts at contact (tr0 t60: −0.08 with fingers at 0.035). Its side effect is a more consistent initial close (t<25 mean a7 +0.34→+0.72) coming from unit 250's far-phase activity. I will now compare far-neutral alternatives built from units that are silent in the far phase (136, 173, 63) so the initial close is untouched, scoring far/pre-open/turn/pull/done sign fractions, window decisiveness and the quantiles of the added term Δ in the far phase; the best candidate is the one with high window decisiveness and the smallest change outside the window.

```python
def delta_stats(cw):
    W7 = W['W2'][7].copy()
    for u, v in cw.items(): W7[u] = v
    dW = W7 - W['W2'][7]
    for nm, Xo in [('train', otr), ('target', otg)]:
        X_ = Xo.reshape(-1, 64); _, _, _, _, h1o, outo = policy_forward(W, X_); ph = window_masks(X_, 500)
        delta = h1o @ dW; a7o = np.clip(outo[:, 7], -1, 1); a7n = np.clip(outo[:, 7] + delta, -1, 1)
        s = ' '.join(f"{p}: Δ[{np.quantile(delta[m], 0.1):+.2f},{np.median(delta[m]):+.2f},{np.quantile(delta[m], 0.9):+.2f}] open {(a7o[m] < 0).mean():.2f}->{(a7n[m] < 0).mean():.2f}" for p, m in ph.items() if p in ['far', 'preopen', 'turn', 'pull'])
        m = ph['openwin']
        print(f'  {nm}: {s} | win Δmed {np.median(delta[m]):+.2f} decisive {(a7o[m] < -0.3).mean():.2f}->{(a7n[m] < -0.3).mean():.2f}')
for u in [173, 63, 136, 250]:
    print(u, 'mean h1 per phase', {p: round(float(h1[m, u].mean()), 2) for p, m in ph_tr.items()}, 'w7', W['W2'][7, u].round(3))
s173 = -np.sign(h1[opn, 173].mean()); s63 = -np.sign(h1[opn, 63].mean())
cands = {'A 136+250': {136: -0.6, 250: 0.6},
         'B 136+173+63': {136: -0.5, 173: s173 * 0.5, 63: s63 * 0.5},
         'C 136+173': {136: -0.6, 173: s173 * 0.6},
         'D 136+173+63+250(0.2)': {136: -0.45, 173: s173 * 0.45, 63: s63 * 0.45, 250: 0.2}}
for name, cw in cands.items():
    print(name); delta_stats(cw)
```