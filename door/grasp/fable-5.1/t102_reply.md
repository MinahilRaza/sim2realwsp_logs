HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and the eef reaching the lever; the policy's gripper command oscillates in sign during its own opening window, so making the gripper readout open decisively there (via the network's own open-window detector units) restores the margin without pushing the arm out of distribution.

The specificity scan found units whose h1 profile is almost exactly the desired gate: unit 136 (far −0.04, pre-open +0.31, open window −0.76, turn +0.06, pull +1.0, done +1.0 after sign choice), and similarly 250, 202 and 4 — negative only in the opening window, ≈0 during turning, positive (close) in pull/done. Their current readout weights into a7 are tiny (|w7| ≤ 0.04). Reading them into a7 with a total gain ≈1.2–1.4 should make a7 consistently negative in the window while adding a "close/hold" bias in pull/done and leaving turning untouched. I now evaluate this family with a precise definition of the approach-opening window (t<100, handle untouched, fingers not yet open) and inspect the step-by-step Δa7 time course in the matched episodes 5 and 14, where the fix must produce decisive opening at t≈32–50 and no spurious opening later.

```python
def window_masks(X_, T):
    do = np.linalg.norm(X_[:, 10:13], axis=-1); hqo = X_[:, 13]; hgo = X_[:, 6]; g0 = X_[:, 60]
    tt = np.tile(np.arange(T), len(X_) // T)
    base = phase_masks(X_)
    base['openwin'] = (do > 0.04) & (do <= 0.07) & (tt < 100) & (hqo < 0.3) & (g0 < 0.036)
    return base
def eval_edit2(newW7, label=''):
    W7 = W['W2'][7].copy()
    for u, v in newW7.items(): W7[u] = v
    print(label)
    for nm, Xo in [('train', otr), ('target', otg)]:
        X_ = Xo.reshape(-1, 64); _, _, _, _, h1o, outo = policy_forward(W, X_); ph = window_masks(X_, 500)
        a7n = np.clip(h1o @ W7 + W['b2'][7], -1, 1); a7o = np.clip(outo[:, 7], -1, 1)
        s = ' '.join(f"{p}:{(a7o[m] < 0).mean():.2f}->{(a7n[m] < 0).mean():.2f}" for p, m in ph.items() if p != 'openwin')
        m = ph['openwin']
        print(f"  {nm}: {s} | openwin n={m.sum()} open-frac {(a7o[m] < 0).mean():.2f}->{(a7n[m] < 0).mean():.2f} decisive(<-0.3) {(a7o[m] < -0.3).mean():.2f}->{(a7n[m] < -0.3).mean():.2f} mean a7 {a7o[m].mean():+.2f}->{a7n[m].mean():+.2f}")
    return W7
units = {136: -1, 250: -1, 202: -1, 4: -1}
sgn = {u: -np.sign(h1[opn, u].mean()) for u in units}
print('signs', sgn, 'current w7', {u: W['W2'][7, u].round(3) for u in units})
for ktot in [0.8, 1.2, 1.6]:
    eval_edit2({u: sgn[u] * ktot / 4 for u in units}, label=f'4 units, total gain {ktot}')
eval_edit2({136: sgn[136] * 1.2}, label='unit 136 alone, gain 1.2')
```