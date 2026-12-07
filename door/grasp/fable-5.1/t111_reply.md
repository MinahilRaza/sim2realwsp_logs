HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and eef arrival at the lever; the policy's own gripper command oscillates during opening (e.g. tg5 t43: +0.42 just as the lever arrives, decelerating the finger), so a decisive-open readout from the network's opening-window detector units (136/250) keeps the finger moving at cap speed and lets the fingertip clear the lever.

The empirical check is only weakly supportive: episodes whose original commands happened to be more decisive turned the handle earlier (train 132 vs 144 steps, target 164 vs 208) and succeeded more (1.00 vs 0.96; 0.90 vs 0.80), but the finger opening at arrival is nearly independent of decisiveness (≈0.024–0.025), consistent with the arm advancing as the fingers open. Given the uncontrolled turning-phase side effects of the perception edit, I take the readout edit (zero effect on arm outputs) as the primary fix and keep the perception edit as a compared alternative. I now tune the readout: the ratio between unit 136 (far-silent) and unit 250 (which adds a close bias during the initial approach) and the total gain, scoring window decisiveness against the far-phase side effect; and I measure how much the arm pathway would react to the fingers closing earlier during the first 20 steps (fingers at 0.001 instead of 0.005–0.02), to make sure that side effect is benign.

```python
def readout_stats(cw):
    Wn = make_W(readout=cw); res = []
    for nm, Xo in [('train', otr), ('target', otg)]:
        X_ = Xo.reshape(-1, 64); ph = window_masks(X_, 500); a_o = policy_act(W, X_); a_n = policy_act(Wn, X_)
        tt = np.tile(np.arange(500), len(Xo)); early = tt < 20
        m = ph['openwin']
        res.append(f"{nm}: win decisive {(a_o[m, 7] < -0.3).mean():.2f}->{(a_n[m, 7] < -0.3).mean():.2f} open {(a_o[m, 7] < 0).mean():.2f}->{(a_n[m, 7] < 0).mean():.2f} | t<20 close-frac {(a_o[early, 7] > 0).mean():.2f}->{(a_n[early, 7] > 0).mean():.2f} | preopen open {(a_o[ph['preopen'], 7] < 0).mean():.2f}->{(a_n[ph['preopen'], 7] < 0).mean():.2f} | turn mean {a_o[ph['turn'], 7].mean():+.2f}->{a_n[ph['turn'], 7].mean():+.2f} open {(a_o[ph['turn'], 7] < 0).mean():.2f}->{(a_n[ph['turn'], 7] < 0).mean():.2f} | pull open {(a_o[ph['pull'], 7] < 0).mean():.2f}->{(a_n[ph['pull'], 7] < 0).mean():.2f}")
    return res
for name, cw in {'136:-0.5 250:+0.5': {136: -0.5, 250: 0.5}, '136:-0.8 250:+0.4': {136: -0.8, 250: 0.4}, '136:-0.7 250:+0.5': {136: -0.7, 250: 0.5}, '136:-1.0 250:+0.3': {136: -1.0, 250: 0.3}, '136:-0.6 250:+0.6': {136: -0.6, 250: 0.6}}.items():
    print(name); [print('   ', r) for r in readout_stats(cw)]
# arm sensitivity to earlier-closed fingers during t<20
ob = otr[:, 4:20].reshape(-1, 64); ob_cf = ob.copy(); ob_cf[:, 60] = 0.001; ob_cf[:, 61] = -0.001; ob_cf[:, 62:64] = 0.0
a_o = policy_act(W, ob); a_c = policy_act(W, ob_cf)
print('t4-19: fingers actual mean', ob[:, 60].mean().round(4), ' arm |da| per joint if closed:', np.abs(a_c[:, :7] - a_o[:, :7]).mean(0).round(2), ' natural std', a_o[:, :7].std(0).round(2))
```