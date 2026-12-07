HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and the eef reaching the lever; the policy's gripper command oscillates in sign during its own opening window, so a decisive "open" readout from the network's open-window detector units (136, 250, 202, 4) restores the margin while leaving the arm in distribution.

With total readout gain 1.2 over the four units, the fraction of decisive open commands (a7 < −0.3) in the opening window rises from 0.43→0.82 (train) and 0.39→0.78 (target), turning gets slightly more closing (0.55→0.46 open), pulling becomes a firm hold (0.36→0.01 open), the done phase is unchanged; the one side effect is a more consistent initial close in the far phase (open 0.18→0.03), which would run the arm's finger "clock" slightly faster. I now compare sub-combinations (136 alone is far-neutral on average but noisy; 250/202/4 add a far-phase close bias) to find the combination with the smallest far/pre-open change, and I print the step-by-step a7 (original vs edited) with distance and finger position for the failing target episodes 5 and 14 and a normal training episode, to verify the new command is consistently negative exactly while the fingers open (t≈30–50) and reverts to the original behaviour afterwards.

```python
def a7_new_for(Xo, W7):
    _, _, _, _, h1o, outo = policy_forward(W, Xo); return np.clip(outo[:, 7], -1, 1), np.clip(h1o @ W7 + W['b2'][7], -1, 1)
def far_profile(W7):
    out = []
    for nm, Xo in [('train', otr), ('target', otg)]:
        X_ = Xo.reshape(-1, 64); a7o, a7n = a7_new_for(X_, W7); ph = window_masks(X_, 500)
        tt = np.tile(np.arange(500), len(Xo))
        early = tt < 25
        out.append(f"{nm}: t<25 mean a7 {a7o[early].mean():+.2f}->{a7n[early].mean():+.2f} open-frac {(a7o[early] < 0).mean():.2f}->{(a7n[early] < 0).mean():.2f}; preopen mean {a7o[ph['preopen']].mean():+.2f}->{a7n[ph['preopen']].mean():+.2f}; turn mean {a7o[ph['turn']].mean():+.2f}->{a7n[ph['turn']].mean():+.2f}; openwin decisive {(a7o[ph['openwin']] < -0.3).mean():.2f}->{(a7n[ph['openwin']] < -0.3).mean():.2f}")
    return out
combos = {'136+250': {136: -0.6, 250: 0.6}, '136+202': {136: -0.6, 202: -0.6}, '136+250+202': {136: -0.4, 250: 0.4, 202: -0.4}, 'all4': {136: -0.3, 250: 0.3, 202: -0.3, 4: 0.3}, '136+250 (0.8)': {136: -0.4, 250: 0.4}}
for name, cw in combos.items():
    W7 = W['W2'][7].copy()
    for u, v in cw.items(): W7[u] = v
    print(name); [print('   ', s) for s in far_profile(W7)]
W7c = W['W2'][7].copy(); W7c[136] = -0.6; W7c[250] = 0.6
for lab, Xo, e, rng in [('tg5', otg, 5, range(26, 62, 2)), ('tg14', otg, 14, range(26, 62, 2)), ('tr0', otr, 0, range(26, 62, 2))]:
    a7o, a7n = a7_new_for(Xo[e], W7c); d = np.linalg.norm(Xo[e][:, 10:13], axis=-1); g0 = Xo[e][:, 60]
    print(lab, ' '.join(f'{t}:d{d[t]:.3f} g{g0[t]:.3f} {a7o[t]:+.2f}>{a7n[t]:+.2f}' for t in rng))
```