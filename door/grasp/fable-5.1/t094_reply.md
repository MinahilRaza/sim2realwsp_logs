HYPOTHESIS: the slower target gripper removes the thin timing margin between finger opening and eef arrival at the lever, so a half-open finger jams on the lever; making the policy open the fingers earlier in the approach (a gripper-output-pathway edit) restores the margin.

The close→open switch at d≈6.5 cm is distributed over many h1 units (largest single contribution ≈0.13) that are saturated at ±1 during the whole approach (far and pre-open look identical to them) and flip only on contact; so no single unit can be rescaled to open earlier. I will therefore look for a *direction* in h1 (class-mean contrast) that separates the approach phases from the contact phases, and evaluate two variants: (A) a direction active only in the pre-open window (6.5–12 cm) → "open earlier", and (B) a direction active in the whole approach (d>6.5 cm) → "never close initially". The test is separability: the projection should be clearly on one side for the targeted phase and on the other side for turn/pull/done, in both training and target data; good separation means an edit W2[7] += k·v, b2[7] += k·b gives a7<0 in the targeted window without disturbing the gripper behaviour later.

```python
def eval_dir(v, c, label, Xs):
    for nm, Xo in Xs:
        _, _, _, _, h1o, outo = policy_forward(W, Xo.reshape(-1, 64))
        do = np.linalg.norm(Xo.reshape(-1, 64)[:, 10:13], axis=-1); hqo = Xo.reshape(-1, 64)[:, 13]; hgo = Xo.reshape(-1, 64)[:, 6]
        ph = {'far': do > 0.12, 'preopen': (do > 0.065) & (do <= 0.12), 'open': (do > 0.04) & (do <= 0.065),
              'turn': (do <= 0.04) & (hqo < 1.4) & (hgo < 0.05), 'pull': (hqo >= 1.4) & (hgo < 0.3), 'done': hgo >= 0.3}
        proj = h1o @ v + c
        print(label, nm, ' '.join(f"{p}: mean {proj[m].mean():+.2f} q05 {np.quantile(proj[m], 0.05):+.2f} q95 {np.quantile(proj[m], 0.95):+.2f} |" for p, m in ph.items()))
Xs = [('train', otr), ('target', otg)]
# direction B: approach (far+preopen) vs rest
mA = phases['far'] | phases['preopen']; mR = phases['open'] | phases['turn'] | phases['pull'] | phases['done']
vB = h1[mA].mean(0) - h1[mR].mean(0); vB /= np.linalg.norm(vB)
cB = -0.5 * (h1[mA].mean(0) @ vB + h1[mR].mean(0) @ vB)
eval_dir(vB, cB, 'B', Xs)
# direction A: preopen vs rest (incl far)
mP = phases['preopen']; mR2 = phases['far'] | mR
vA = h1[mP].mean(0) - h1[mR2].mean(0); vA /= np.linalg.norm(vA)
cA = -0.5 * (h1[mP].mean(0) @ vA + h1[mR2].mean(0) @ vA)
eval_dir(vA, cA, 'A', Xs)
print('pre-clip a7 quantiles in far phase (train):', np.quantile(out[phases['far'], 7], [0.05, 0.5, 0.95]).round(2), ' preopen:', np.quantile(out[phases['preopen'], 7], [0.05, 0.5, 0.95]).round(2))
```