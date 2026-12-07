HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and eef arrival at the lever; since the arm pathway advances in proportion to perceived finger opening (go-signal), making the network perceive the fingers as less open than they are (scaled finger inputs) makes the arm wait for wider real opening, and a decisive-open gripper readout (units 136/250) makes the fingers run at their cap speed.

The perception edit behaves as hoped: with the fingers perceived at 70% of their real opening, the arm advances ~21% slower toward the handle during the opening window (−0.46 of 2.2 mm/step), the gripper command becomes more consistently "open" there (0.69→0.86), while actions in the far/pre-open phases are untouched (|da| ≤ 0.03) and the turning-phase change is modest (|da| 0.17 vs std 0.45; fingers would stay somewhat more open, which costs ≈10% turning speed at most). A crude kinematic estimate gives fingers ≈0.038 (fully open) at arrival versus ≈0.022 now in the target. I will now implement the perception scaling exactly (W0 columns 60–63 scaled by s with b0 compensation so that closed fingers map to the same pre-activations; checking the normalisation clip), combine it with the 136/250 readout at moderate gain, and compare the per-phase statistics of (i) perception only, (ii) readout only, (iii) both, on training and target data, including the crude arrival-margin estimate for each.

```python
print('clip_obs', NORM.get('clip_obs'), ' normalised closed-finger values:', ((np.array([0.001, -0.001, 0.0, 0.0]) - mu[60:64]) / np.sqrt(var[60:64] + eps)).round(2), ' open:', ((np.array([0.04, -0.04, 0.0, 0.0]) - mu[60:64]) / np.sqrt(var[60:64] + eps)).round(2))
W0o, b0o = load_original('W0'), load_original('b0')
def perception_weights(s):
    xc = (np.array([0.001, -0.001, 0.0, 0.0]) - mu[60:64]) / np.sqrt(var[60:64] + eps)
    W0n = W0o.copy(); b0n = b0o.copy()
    W0n[:, 60:64] = s * W0o[:, 60:64]
    b0n = b0o + W0o[:, 60:64] @ ((1 - s) * xc)
    return W0n, b0n
def make_W(s=None, readout=None):
    Wn = {k: v.copy() for k, v in current_weights().items()}
    Wn['W0'], Wn['b0'] = load_original('W0'), load_original('b0'); Wn['W2'] = load_original('W2'); Wn['b2'] = load_original('b2')
    if s is not None: Wn['W0'], Wn['b0'] = perception_weights(s)
    if readout:
        for u, v in readout.items(): Wn['W2'][7, u] = v
    return Wn
# equivalence check of perception weights vs scaled observations
Wp = make_W(s=0.7); Xs = otr[:3].reshape(-1, 64)
print('max |diff| weights-impl vs obs-scaling:', np.abs(policy_act(Wp, Xs) - policy_act(W, perceive_scaled(Xs, 0.7))).max())
def phase_report(Wn, label):
    print(label)
    for nm, Xo in [('train', otr), ('target', otg)]:
        X_ = Xo.reshape(-1, 64); ph = window_masks(X_, 500); a_o = policy_act(W, X_); a_n = policy_act(Wn, X_)
        s_ = ' | '.join(f"{p}: arm|da| {np.abs(a_n[m, :7] - a_o[m, :7]).mean():.2f} open {(a_o[m, 7] < 0).mean():.2f}->{(a_n[m, 7] < 0).mean():.2f}" for p, m in ph.items() if p != 'openwin')
        m = ph['openwin']; mm = m & (X_[:, 60] < 0.035)
        dcmd = (a_n[mm, :7] - a_o[mm, :7]).mean(0) * 0.05 * 0.13
        print(f"  {nm}: {s_} | win: open {(a_o[m, 7] < 0).mean():.2f}->{(a_n[m, 7] < 0).mean():.2f} decisive {(a_o[m, 7] < -0.3).mean():.2f}->{(a_n[m, 7] < -0.3).mean():.2f} Δeef_toward_handle {((dcmd @ J) @ unit_to_handle) * 1000:+.2f} mm/step")
ro = {136: -0.4, 250: 0.4}
phase_report(make_W(s=0.7), 'perception s=0.7 only')
phase_report(make_W(readout=ro), 'readout 136/250 (0.4) only')
phase_report(make_W(s=0.7, readout=ro), 'both: s=0.7 + readout 0.4')
phase_report(make_W(s=0.8, readout=ro), 'both: s=0.8 + readout 0.4')
```