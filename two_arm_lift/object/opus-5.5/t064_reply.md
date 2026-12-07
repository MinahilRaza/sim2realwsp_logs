HYPOTHESIS: The target pot is ~20% larger and heavier: bar, rim and wall sit 2.8 cm higher and 1.4 cm further out relative to the robots. (1) The far approach is driven by a saturated shoulder (joint 2) command that descends and moves out at a fixed ~2:1 ratio; it is tuned to 8 cm of vertical clearance but only ~5.4 cm is available, so the fingers reach bar/rim level ~5 cm inward and wedge (and the heavier pot does not yield). (2) The hold set-point is proprioceptive, so the bottom is marginal.

Run 63 pins the mechanism. During the far approach, joint 2's pre-activation is 2-3 (r0 98-100% and r1 ~90% saturated at +1). Each unit of joint 2 commands (out +11, up −23) mm, so it alone sets the descend-and-reach direction. In the hold, joint 2 is unsaturated (−0.1/−0.2). The target pre-activation is slightly lower than in training (2.95 vs 3.2, 2.11 vs 2.33): the network does register the higher handle, but saturation masks it.

The recorded seed selection also implies the original target success rate is only ≈27%: seeds 0-11 give 2/12, and 8 more successes were needed up to seed 36. So the wedge dominates. To know what gates the end of the saturated descent, I will print joint 2's pre-activation along time, and binned by relative out and up position, for training and target. If it stays saturated until the horizontal out error is small, the descent schedule is gated by horizontal progress and the fix must slow joint 2 earlier when vertical clearance is short.

```python
for r in (0,1):
    j = 8*r+1
    pa_tr = preact(Wo, Otr[:, :60].reshape(-1,119)).reshape(100, 60, 16)[:, :, j]
    pa_tg = preact(Wo, Otg[:, :60].reshape(-1,119)).reshape(20, 60, 16)[:, :, j]
    print(f"robot{r} joint2 pre-activation median over time (t=0,5,...,55):")
    print("   TRAIN   ", np.round(np.median(pa_tr[:, ::5], 0), 2))
    print("   TGT succ", np.round(np.median(pa_tg[S_tg][:, ::5], 0), 2))
    print("   TGT fail", np.round(np.median(pa_tg[~S_tg][:, ::5], 0), 2))
    R = potframe(Otr[:, :60], r).reshape(-1,3); p = pa_tr.ravel()
    ob = np.digitize(R[:, 0], [-0.06, -0.04, -0.025, -0.01, 0.01]); ub = np.digitize(R[:, 2], [0.0, 0.015, 0.03, 0.05])
    tab = np.full((6, 5), np.nan)
    for i in range(6):
        for k in range(5):
            m = (ob == i) & (ub == k)
            if m.sum() >= 8: tab[i, k] = np.median(p[m])
    print("   TRAIN median pre_j2 by rel_out rows [<-6,-6..-4,-4..-2.5,-2.5..-1,-1..1,>1] x rel_up cols [<0,0-1.5,1.5-3,3-5,>5]:")
    print(np.round(tab, 2))
```