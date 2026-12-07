HYPOTHESIS: the slower target gripper removes the thin timing margin between finger opening and eef arrival at the lever (half-open finger jams); making the gripper pathway open during the whole approach and close once in contact removes this hazard and also speeds turning (handle turns faster with more closed fingers, corr −0.74) and door holding.

Closing during turning is not harmful but helpful: in training, episodes whose fingers stayed wider open turned the handle more slowly (0.013 rad/step at 0.036–0.041 vs 0.017 at 0.015–0.025; the slowest turners incl. failure ep11 had fingers ≈0.038), and fingers do respond to a7 during turning. So a gripper-output edit "a7 += k·(vB·h1 + cB)" (open while approaching, close in contact) is consistent with everything observed. The remaining risk is that fingers staying open during the far approach is partly outside the training distribution for the arm pathway; I now quantify (i) the predicted a7 sign per phase for several k on training and target data, and (ii) how much the arm actions in the approach would change if the fingers were open (0.04) instead of closed, including whether saturated actions stay saturated and how the change compares to typical action magnitudes.

```python
def a7_edit_stats(k, Xo, label):
    X_ = Xo.reshape(-1, 64)
    _, _, _, _, h1o, outo = policy_forward(W, X_)
    do = np.linalg.norm(X_[:, 10:13], axis=-1); hqo = X_[:, 13]; hgo = X_[:, 6]
    ph = {'far': do > 0.12, 'preopen': (do > 0.065) & (do <= 0.12), 'open': (do > 0.04) & (do <= 0.065),
          'turn': (do <= 0.04) & (hqo < 1.4) & (hgo < 0.05), 'pull': (hqo >= 1.4) & (hgo < 0.3), 'done': hgo >= 0.3}
    a7n = np.clip(outo[:, 7] + k * (h1o @ vB + cB), -1, 1); a7o = np.clip(outo[:, 7], -1, 1)
    print(f'k={k:.2f} {label}: ' + ' '.join(f"{p}: open-frac {(a7o[m] < 0).mean():.2f}->{(a7n[m] < 0).mean():.2f}" for p, m in ph.items()))
for k in [0.0, 0.05, 0.1, 0.15, 0.2]:
    a7_edit_stats(k, otr, 'train'); a7_edit_stats(k, otg, 'target')
# arm sensitivity in approach to finger state
m = (d_all > 0.065)
ob = otr[m]; ob_cf = ob.copy(); ob_cf[:, 60] = 0.04; ob_cf[:, 61] = -0.04; ob_cf[:, 62:64] = 0.0
a_o = policy_act(W, ob); a_c = policy_act(W, ob_cf)
sat = np.abs(a_o[:, :7]) > 0.99
print('approach n', len(ob), 'frac saturated arm actions', sat.mean().round(2), ' of those, frac still saturated same sign after cf', ((np.abs(a_c[:, :7]) > 0.99) & (np.sign(a_c[:, :7]) == np.sign(a_o[:, :7])))[sat].mean().round(3))
print('non-saturated: mean|da| per joint', np.abs(a_c[:, :7] - a_o[:, :7])[~sat].mean().round(3), ' mean|a| per joint', np.abs(a_o[:, :7])[~sat].mean().round(3), ' sign flips frac', (np.sign(a_c[:, :7]) != np.sign(a_o[:, :7]))[~sat].mean().round(3))
for lo, hi in [(0.2, 0.3), (0.12, 0.2), (0.065, 0.12)]:
    mm = (np.linalg.norm(ob[:, 10:13], axis=-1) > lo) & (np.linalg.norm(ob[:, 10:13], axis=-1) <= hi)
    print(f'd in ({lo},{hi}]: mean |da| arm {np.abs(a_c[mm, :7] - a_o[mm, :7]).mean():.3f}, mean da per joint {(a_c[mm, :7] - a_o[mm, :7]).mean(0).round(2)}')
```