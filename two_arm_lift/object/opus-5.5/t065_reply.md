HYPOTHESIS: The target pot is ~20% larger and heavier: bar, rim and wall sit 2.8 cm higher and 1.4 cm further out relative to the robots. (1) The policy's descent is a bang-bang shoulder (joint 2) drive, saturated until the perceived height above the bar falls below ~1.5-3 cm. That threshold is read in proprioceptive (absolute) terms, and with only ~5.4 cm of clearance the full-speed descent reaches rim level ~5 cm inward and wedges. (2) The hold set-point is proprioceptive, so the bottom is marginal.

Run 64 shows the descent gate clearly:
- **Training:** joint 2's pre-activation is ~3 whenever the grip site is >3 cm above the bar, ~1 at 1.5-3 cm, and ≤0 below, almost independent of out position.
- **Target failures:** it stays ~3.2-3.4 at t=15-20, when the grip site is already only ~2 cm above the real bar but ~4.7 cm above where the training bar would be. The gate therefore uses absolute height, and the vertical perceived translation corrects where it closes. But the full-speed descent until ~1.5 cm above the bar remains, so in the target there is less time for the outward reach, which explains why the translation alone did not help in the surrogate.

The direct way to give the reach time is to lower the shoulder's saturated drive, i.e. rescale joint 2's output row: a gain change on one actuator, justified by the reduced clearance. Joint 2 also contributes outward motion, though, so I must test whether slowing it changes the path shape at all. I will evaluate, in the surrogate on 100 target and training starts, scaling of the joint-2 output rows (W2/b2 rows 1 and 9) by s = 0.5, 0.33 and 0.2, alone and combined with the ideal translation.

```python
def W_scale_rows(W, rows, s):
    W = {k: v.copy() for k, v in W.items()}
    for j in rows: W['W2'][j] *= s; W['b2'][j] *= s
    return W
perc_full = perceive_ideal
for s in [1.0, 0.5, 0.33, 0.2]:
    Ws = W_scale_rows(Wo, [1, 9], s)
    for nm, O0, pf in [('TGT', O0_tg, None), ('TGT+transl', O0_tg, perc_full), ('TRAIN', O0_tr, None)]:
        TR, AC = surrogate_t(Ws, O0, T=60, perceive=pf)
        summarize(f"s={s} {nm}", TR, AC)
```