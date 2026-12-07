HYPOTHESIS: The policy's phase/progress cue is a posture coordinate s (eef tilt + shoulder/elbow swivel) that tracks task progress in training; in the target, compliant/latent actuation drives s to ≈ +8 during the handle turn (beyond the open-door value +3.6), so the policy behaves as if the door were already open and stops pushing the handle before the latch releases.

The re-routing edit (remove first-layer sensitivity along d̂, inject the equivalent progress signal from handle_qpos and hinge_qpos) behaves as intended offline: training per-phase actions are almost unchanged (MAE 0.04-0.06; open-phase a[1] stays at −0.12 so the door-holding behaviour is preserved), the successful target episodes' turn actions change by only 0.027, and at the stall the output becomes the training turning pattern (a[0] 0.98, a[1] 0.92). Now I check robustness: (i) the time course of a[1] in the failing episodes before and during the stall (it should stay ≈ 0.9 instead of decaying), (ii) release/open-phase actions in the successful target episodes (should be nearly unchanged), (iii) how much of the target posture deviation d̂ leaves unexplained (residual norms), and (iv) which hidden units carry the largest gain along d̂, to describe the mechanism.

```python
# (i) time course of a1 in failing eps: original vs rerouted
for e in [2, 5, 12, 14]:
    a_o = policy_act(W, O_tg[e]); a_r = policy_act(W_rr, O_tg[e])
    ts = [100, 140, 180, 200, 220, 240, 260, 300, 400]
    print(f'ep {e} handle@t', O_tg[e, ts, 13].round(2), '\n   a1 orig  ', a_o[ts, 1].round(2), '\n   a1 rerout', a_r[ts, 1].round(2), '\n   a0 orig  ', a_o[ts, 0].round(2), '\n   a0 rerout', a_r[ts, 0].round(2))
# (ii) succ-only release/open MAE in target
for k in ['release', 'open']:
    m = pm_tg[k] & succ[:, None]
    print(f'target succ-only {k}: MAE {np.abs(policy_act(W_rr, O_tg[m]) - policy_act(W, O_tg[m])).mean():.3f}; mean orig {policy_act(W, O_tg[m]).mean(0).round(2)} rerouted {policy_act(W_rr, O_tg[m]).mean(0).round(2)}')
# (iii) residual posture deviation after removing d̂ component, target eps at stall / late turn
dn = d_fail / np.linalg.norm(d_fail)
for e in range(20):
    m = m_tg[e]
    if m.sum() == 0: continue
    v = normalize(O_tg[e, m])[:, post_cols].mean(0) - mu_ref
    resid = v - (v @ dn) * dn
    print(f'ep {e} succ={int(succ[e])} |dev| {np.linalg.norm(v):.1f}  along d̂ {v @ dn:+.1f}  residual {np.linalg.norm(resid):.1f}', end=' | ')
print()
# (iv) units with largest |gain| along d̂
g = W['W0'][:, post_cols] @ dn
top = np.argsort(-np.abs(g))[:10]
print('top h0 units by |gain along d̂|:', top, g[top].round(2), ' median |g| %.3f' % np.median(np.abs(g)))
print('h0 unit pre-activation shift at stall (g*8.4) for top units:', (g[top] * 8.4).round(1))
```