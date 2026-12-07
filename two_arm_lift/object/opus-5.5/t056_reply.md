HYPOTHESIS: The target pot is ~20% larger (rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy's approach drive is nearly feedforward (~16-17 mm/step commanded in out, lat and up, with weak local state dependence), so in the target it reaches rim level ~10 steps earlier, before its outward motion has cleared the wall. The inner finger then catches the rim.

Run 55 shows no single input dominates the approach drive. Joint-velocity, joint-acc and gripper-state sensitivities are only a few mm/step against a ~17 mm/step drive, so the motion is a large, nearly constant "funnel" output rather than a tight feedback loop. Importantly, the free-space surrogate in target geometry (run 54) still ends descent at about the right height relative to the handle by t=40, so there is some relative height regulation late in the approach; only the path shape (descending before moving out) is wrong. Before designing an edit that changes the path shape, I need a calibrated jam criterion from real data rather than my geometric guess. For both recorded sets I will compute, per robot, the out position when the grip site first drops below 2.5 cm above the bar, and whether it then stalls above the bar (rel_up > 1.2 cm for ≥15 steps with little motion). If target failures cluster at crossing-out < ≈−4 cm and training episodes with crossing-out > −3 rarely stall, the criterion is valid for comparing edits in the surrogate.

```python
def crossing_and_stall(O, r, thr=0.025, stall_up=0.012, n_stall=15):
    R = potframe(O, r); E = len(O); res = []
    for e in range(E):
        below = np.where(R[e, :, 2] < thr)[0]
        if len(below) == 0: res.append((np.nan, -1, True)); continue
        t = below[0]; oc = R[e, t, 0]
        seg = R[e, t:t+40]
        stalled = np.any(np.convolve((seg[:, 2] > stall_up).astype(float), np.ones(n_stall), 'valid') >= n_stall)
        res.append((oc, t, stalled))
    return np.array([x[0] for x in res]), np.array([x[1] for x in res]), np.array([x[2] for x in res])
for name, O, S in [('TRAIN', Otr, S_tr), ('TARGET', Otg, S_tg)]:
    for r in (0,1):
        oc, t, st = crossing_and_stall(O, r)
        bins = [-0.2, -0.05, -0.04, -0.03, -0.02, 0.2]
        b = np.digitize(oc, bins)
        tab = [(f"[{bins[i-1]*100:.0f},{bins[i]*100:.0f})", int((b==i).sum()), round(st[b==i].mean(),2) if (b==i).any() else None) for i in range(1, len(bins))]
        print(f"{name} r{r}: crossing-out bins (n, stall frac): {tab}; never crossed {int(np.isnan(oc).sum())}")
        if name == 'TARGET':
            print("    per-episode (seed: out_cross cm, step, stall, success):", [(int(sd_tg[e]), round(oc[e]*100,1), int(t[e]), int(st[e]), int(S_tg[e])) for e in range(20)])
```