HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between the fingers opening and the eef arriving at the lever, so a still-half-open finger engages the lever and jams; the fix is to make the gripper readout also listen to the network's own "near the handle, pre-contact" detectors so the fingers open earlier.

The scan found h1 units that already encode the pre-contact window: unit 87 (far +0.81 → pre-open −0.76 → open −0.76 → turn −0.13 → pull +0.84), unit 75 (−0.83 → +0.55 → +0.74 → +0.06 → −0.95), unit 240 and unit 10, with very high separability (Cohen's d 3.4–4.4) but currently near-zero or even wrong-signed weights into a7 (|w7| ≤ 0.07). Reading them into a7 with the right sign would give "open" in the 6.5–12 cm window and the open window, ≈0 during turning, and "close" during pulling — exactly the desired schedule. Before editing, I check their time courses: the distance at which each unit switches (per episode, train and target), and their per-phase quantiles, to make sure the switch happens robustly around 10–12 cm and not sporadically in other phases.

```python
cands = [87, 75, 240, 10]
for u in cands:
    print(f'unit {u}: ' + ' '.join(f"{p}: q10 {np.quantile(h1[m, u], 0.1):+.2f} med {np.median(h1[m, u]):+.2f} q90 {np.quantile(h1[m, u], 0.9):+.2f} |" for p, m in phases.items()))
# switch distance per episode: first t where unit crosses zero (sign of far phase -> opposite), in train and target
def switch_d(o, u, sgn):
    out = []
    for e in range(len(o)):
        _, _, _, _, h1e, _ = policy_forward(W, o[e])
        d = np.linalg.norm(o[e][:, 10:13], axis=-1)
        cross = np.where(sgn * h1e[:60, u] < 0)[0]
        out.append(d[cross[0]] if len(cross) else np.nan)
    return np.array(out)
for u, sgn in [(87, 1), (75, -1), (240, -1), (10, -1)]:
    sd_tr = switch_d(otr, u, sgn); sd_tg = switch_d(otg, u, sgn)
    print(f'unit {u}: switch distance train: med {np.nanmedian(sd_tr):.3f} q10 {np.nanquantile(sd_tr, 0.1):.3f} q90 {np.nanquantile(sd_tr, 0.9):.3f} nan {np.isnan(sd_tr).sum()} | target: med {np.nanmedian(sd_tg):.3f} q10 {np.nanquantile(sd_tg, 0.1):.3f} q90 {np.nanquantile(sd_tg, 0.9):.3f}')
# time course in ep5 train
_, _, _, _, h1e, _ = policy_forward(W, otr[5]); de = np.linalg.norm(otr[5][:, 10:13], axis=-1)
print('ep5 train t: d | h87 h75 h240 h10 | a7')
print(' '.join(f'{t}:{de[t]:.3f}|{h1e[t,87]:+.2f},{h1e[t,75]:+.2f},{h1e[t,240]:+.2f},{h1e[t,10]:+.2f}|{atr[5][t,7]:+.2f}' for t in range(0, 70, 4)))
```