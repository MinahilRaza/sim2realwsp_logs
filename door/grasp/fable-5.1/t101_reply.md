HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and the eef reaching the lever; the policy's own gripper command oscillates in sign during the opening window, so making the gripper readout open decisively (consistently negative a7) once the policy's own opening begins restores the margin without pushing the arm out of its training distribution.

The onset of finger opening in training is at d = 0.043–0.081 m (median 0.057), so any opening before ~7 cm is outside what the arm has seen, and the arm pathway reacts to moderately open fingers there with changes 2–3× the natural spread (joint 3: 0.42 vs std 0.25; joint 5: 0.53 vs 0.16) while the gripper servo would fight it (+0.67). I therefore drop "open earlier" and go for "open decisively in the policy's own opening window (4–6.5 cm) and keep closing elsewhere". I now score every h1 unit for window specificity (strong in the open window, ≈0 during turning, same-or-opposite sign in pre-open/far/pull/done, i.e. not causing opening there), using full distributions, and evaluate a few two-unit readout edits (W2 row 7 only) by the fraction of open-window steps with decisive a7 < −0.3 and the open fractions in the other phases, on both training and target data.

```python
ph_tr = phases
def phase_masks(X_):
    do = np.linalg.norm(X_[:, 10:13], axis=-1); hqo = X_[:, 13]; hgo = X_[:, 6]
    return {'far': do > 0.12, 'preopen': (do > 0.065) & (do <= 0.12), 'open': (do > 0.04) & (do <= 0.065),
            'turn': (do <= 0.04) & (hqo < 1.4) & (hgo < 0.05), 'pull': (hqo >= 1.4) & (hgo < 0.3), 'done': hgo >= 0.3}
# unit specificity score: want |mean open| large, turn small, and the "open-direction" sign not present in far/pre/pull/done
rows = []
for u in range(256):
    mo = h1[opn, u].mean(); s = -np.sign(mo)  # weight sign s*|k| makes Δ negative in open window
    leak = max(0, (s * h1[far, u]).mean() * -1 if False else 0)
    # Δ/|k| per phase if weight = s
    dl = {p: s * h1[m, u].mean() for p, m in ph_tr.items()}
    rows.append((u, dl['far'], dl['preopen'], dl['open'], dl['turn'], dl['pull'], dl['done'], W['W2'][7, u]))
dfu = pd.DataFrame(rows, columns=['u', 'far', 'pre', 'open', 'turn', 'pull', 'done', 'w7'])
dfu['score'] = -dfu['open'] - np.abs(dfu['turn']) - np.clip(-dfu['pre'], 0, None) - np.clip(-dfu['pull'], 0, None) - np.clip(-dfu['done'], 0, None)
print(dfu.sort_values('score', ascending=False).head(10).round(2))

def eval_edit(newW7, newb7=None, label=''):
    W7 = W['W2'][7].copy(); W7[list(newW7.keys())] = list(newW7.values())
    b7 = W['b2'][7] if newb7 is None else newb7
    res = []
    for nm, Xo in [('train', otr), ('target', otg)]:
        X_ = Xo.reshape(-1, 64); _, _, _, _, h1o, outo = policy_forward(W, X_); ph = phase_masks(X_)
        a7n = np.clip(h1o @ W7 + b7, -1, 1); a7o = np.clip(outo[:, 7], -1, 1)
        res.append(f'{nm}: ' + ' '.join(f"{p}:{(a7o[m] < 0).mean():.2f}->{(a7n[m] < 0).mean():.2f}" for p, m in ph.items()) + f" | open-window decisive(a7<-0.3): {(a7o[ph['open']] < -0.3).mean():.2f}->{(a7n[ph['open']] < -0.3).mean():.2f}")
    print(label); print('  ' + res[0]); print('  ' + res[1])
eval_edit({}, label='original')
eval_edit({110: -0.6}, label='unit110 -> -0.6')
eval_edit({87: 0.4, 110: -0.5}, label='87->+0.4, 110->-0.5')
eval_edit({87: 0.6}, label='87->+0.6')
```