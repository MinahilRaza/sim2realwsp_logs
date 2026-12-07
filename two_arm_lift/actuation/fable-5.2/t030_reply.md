HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment; the policy keeps the two arms in step by issuing commands at or beyond the clip limit and relying on the damping-limited speed, so a faster robot0 gets ahead of robot1, strikes its handle while its descent command is still saturated, lifts its side faster and oscillates in the hold.

The signed check clears the hold phase: with the all-states fold the mean change of every output in the hold is at most 0.012 on robot0's arm and 0.019 on a gripper, so the resting-ratio numbers were an artefact of taking medians of ratios. But it exposes a different weakness in my unit choice: in the reach the freed units do not average out. Several of them are phase-specific (one layer-0 unit averages 0.98 in the reach against -0.14 overall, one layer-1 unit 0.97 against -0.46), so freeing them shifts the reach commands systematically by up to 0.1 on robot0's arm and 0.10-0.17 on robot1's arm, with an rms of 0.127 over all outputs against 0.068 in the hold. The reach is only 5% of the steps, so my attribution, which averaged over all states, under-weighted it, yet it is the phase where the target failures begin. I will recompute the attribution per phase (reach, approach and lift, middle, hold) relative to the all-states mean and rank units by the phase-balanced score, so that a unit counts as cheap only if it is cheap in every phase. Then I will compare the per-phase signed and rms effects of the new choice with the current one, once. If the reach-phase effect drops clearly without raising the hold-phase effect, I will rebuild the third version on the new units.

```python
rng = np.random.RandomState(2)
ph_masks = [T_tr < 25, (T_tr >= 25) & (T_tr < 80), (T_tr >= 80) & (T_tr < 150), T_tr >= 150]
ph_names = ['reach 0-25', 'approach/lift 25-80', 'middle 80-150', 'hold 150+']
m0_all = h0_tr.mean(0); m1_all = h1_tr.mean(0)
att0_ph = np.zeros((4, 256)); att1_ph = np.zeros((4, 256))
for k, m in enumerate(ph_masks):
    idxs = rng.choice(np.where(m)[0], 1500, replace=False)
    h0k, h1k, rawk = h0_tr[idxs], h1_tr[idxs], raw_tr[idxs]
    um = (np.abs(rawk) < 1).astype(float)
    att1_ph[k] = np.sqrt((((h1k - m1_all) ** 2) * (um @ (W2o ** 2))).mean(0))
    acc = np.zeros(256)
    for n in range(len(idxs)):
        Jn = (W2o * (1 - h1k[n] ** 2)[None, :]) @ W1o
        acc += (um[n][:, None] * Jn ** 2).sum(0) * (h0k[n] - m0_all) ** 2
    att0_ph[k] = np.sqrt(acc / len(idxs))
bal0 = np.sqrt((att0_ph ** 2).mean(0)); bal1 = np.sqrt((att1_ph ** 2).mean(0))
print('phase-balanced attribution, layer 0: min %.3f, 5%% %.3f, median %.3f | layer 1: min %.3f, 5%% %.3f, median %.3f' % (bal0.min(), np.percentile(bal0, 5), np.median(bal0), bal1.min(), np.percentile(bal1, 5), np.median(bal1)))
U0c = np.argsort(bal0)[:7]; U1c_all = np.argsort(bal1)[:9]
print('current layer-0 units', U0b, 'per-phase attribution (reach, appr/lift, middle, hold):'); print(np.round(att0_ph[:, U0b], 3))
print('new layer-0 units    ', U0c, ':'); print(np.round(att0_ph[:, U0c], 3))
print('current layer-1 units', U1all, ':'); print(np.round(att1_ph[:, U1all], 3))
print('new layer-1 units    ', U1c_all, ':'); print(np.round(att1_ph[:, U1c_all], 3))
print('predicted combined rms effect per output, by phase: current', np.round(np.sqrt(((att0_ph[:, U0b] ** 2).sum(1) + (att1_ph[:, U1all] ** 2).sum(1)) / 16), 3),
      ' new', np.round(np.sqrt(((att0_ph[:, U0c] ** 2).sum(1) + (att1_ph[:, U1c_all] ** 2).sum(1)) / 16), 3))

def build_freed_only2(U0x, U1x):
    Wn = {n: W_orig[n].copy() for n in W_orig}
    Wn['b1'] = Wn['b1'] + W_orig['W1'][:, U0x] @ m0_all[U0x]; Wn['W1'][:, U0x] = 0.0
    Wn['b2'] = Wn['b2'] + W_orig['W2'][:, U1x] @ m1_all[U1x]; Wn['W2'][:, U1x] = 0.0
    return Wn
def phase_table(Wd, label):
    r = raw_out(Wd, O_tr)[0]; d = r - raw_tr; de = np.clip(r, -1, 1) - act_tr
    rt = raw_out(Wd, O_tg)[0]; det = np.clip(rt, -1, 1) - act_tg
    print(label)
    for nm, m, mt in [('reach 0-25', T_tr < 25, T_tg < 25), ('appr/lift 25-80', (T_tr >= 25) & (T_tr < 80), (T_tg >= 25) & (T_tg < 80)), ('hold 150+', T_tr >= 150, T_tg >= 150)]:
        print('  %-15s raw: max |mean change| robot0 arm %.3f, robot1 arm %.3f, grippers %.3f | rms raw %.3f | rms executed: train %.3f target %.3f' % (
            nm, np.abs(d[m][:, :7].mean(0)).max(), np.abs(d[m][:, 8:15].mean(0)).max(), np.abs(d[m][:, [7, 15]].mean(0)).max(), np.sqrt((d[m] ** 2).mean()), np.sqrt((de[m] ** 2).mean()), np.sqrt((det[mt] ** 2).mean())))
phase_table(build_freed_only2(U0b, U1all), 'current units, freed only:')
phase_table(build_freed_only2(U0c, U1c_all), 'phase-balanced units, freed only:')
```