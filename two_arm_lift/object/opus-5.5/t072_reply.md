HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy's shoulder-driven descend-and-retract approach reaches rim/bar-top level before the fingers straddle the bar and wedges. With the heavier pot not yielding, the wedge persists because the policy keeps pushing down hard (shoulder saturated). The proprioceptive hold set-point leaves the bottom marginal.

Run 71 shows the start geometry varies enormously across yaw: start rel_out −3 to −13 cm, lat ±14 cm. In the unselected seeds 0-11 the two successes are both at positive yaw; all negative-yaw and near-zero-yaw starts fail. So the failure is broad, not a corner case, consistent with a uniform clearance deficit. A geometric gate on out-alignment would need bilinear products of inputs (many repurposed units), which is too costly. The network already computes its own "aligned/ready to grasp" signal: the gripper command, which stays negative in far approach and in target wedges and turns positive at the bar. Coupling the shoulder's descent drive to this grasp-readiness signal is a purely linear W2/b2 edit that uses the policy's own computation:
- it slows the descent while not ready,
- it reduces the downward wedge force,
- it leaves the descent untouched once the policy wants to close.

I will check its feasibility: the gripper pre-activation distribution by phase (far approach, wedges, the last steps before grasp onset, lift, hold) for both robots in both environments.

```python
pa_tr_all = preact(Wo, Otr.reshape(-1,119)).reshape(100, 500, 16); pa_tg_all = preact(Wo, Otg.reshape(-1,119)).reshape(20, 500, 16)
for r in (0,1):
    gi = 8*r+7
    for name, PA, O, P, PFS in [('TRAIN', pa_tr_all, Otr, Ptr, tr['phase_first_step']), ('TARGET', pa_tg_all, Otg, Ptg, tg['phase_first_step'])]:
        g = PA[:, :, gi]; R = potframe(O, r)
        far = np.zeros_like(g, bool); far[:, :12] = True
        pre_grasp = np.zeros_like(g, bool)
        for e in range(len(g)):
            t = PFS[e, 2+r]
            if t >= 3: pre_grasp[e, t-3:t] = True
        hold = P[:, :, 2] & P[:, :, 3] & P[:, :, 5]; hold[:, :150] = False
        lift = P[:, :, 2] & P[:, :, 3] & ~P[:, :, 5]
        wedge = jam_region(R) & ~P[:, :, 2+r]
        desc = lambda m: f"{np.percentile(g[m],10):5.2f}/{np.median(g[m]):5.2f}/{np.percentile(g[m],90):5.2f} (n{m.sum()})" if m.sum() else "n0"
        print(f"r{r} {name:6s} grip pre-act p10/med/p90: far {desc(far)} | wedge {desc(wedge)} | 3 steps pre-grasp {desc(pre_grasp)} | lift {desc(lift)} | hold {desc(hold)}")
```