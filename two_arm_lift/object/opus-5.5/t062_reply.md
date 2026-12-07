HYPOTHESIS: The target pot is ~20% larger: bar, rim and wall sit 2.8 cm higher and 1.4 cm further out relative to the robots, and the pot is probably heavier. (1) The far-approach descent is feedforward and does not read handle height, so the gripper reaches bar/rim level ~5 cm inward and wedges; in the target the wedge rarely resolves. (2) The hold set-point is proprioceptive, so the bottom ends up marginal.

Run 61 is informative. The same wedge occurs in training (robot0 in 11% of episodes) with the same commands (out +20-27, down −9..−16 mm/step), but there it resolves within 10-28 steps and 64% of those episodes still succeed. Target wedges mostly last 85-195 steps; all four robot1 wedges never resolve, with strong lateral pushes of −21..−25 mm/step. So the target failure is partly that escape fails. That could be because the larger/heavier pot does not yield (tilt/slide) or because the joint commands are saturated. I will compare training vs target wedges for: pot displacement and tilt during the wedge, the share of saturated joint actions, and eef motion. If training wedges show the pot being nudged or tilted and target wedges do not, the escape is physics-limited and prevention (approach shape) must be the target of the fix.

```python
def tilt_deg(O):
    qq = O[..., 3:7]; Rm = Rot.from_quat(qq.reshape(-1,4)).as_matrix().reshape(qq.shape[:-1]+(3,3))
    return np.degrees(np.arccos(np.clip(Rm[..., 2, 2], -1, 1)))
for name, O, A in [('TRAIN', Otr, Atr), ('TARGET', Otg, Atg)]:
    for r in (0,1):
        R = potframe(O, r); jr = jam_region(R[:, :200])
        dwell = np.array([np.max(np.convolve(jr[e].astype(float), np.ones(10), 'valid')) >= 10 for e in range(len(O))])
        rows = []
        for e in np.where(dwell)[0]:
            ts = np.where(jr[e])[0]
            dp = np.linalg.norm(O[e, ts, 0:3] - O[e, 0, 0:3], axis=1).max()*100
            tl = tilt_deg(O[e, ts]).max()
            sat = (np.abs(A[e, ts, 8*r:8*r+7]) > 0.98).mean()
            sp = np.linalg.norm(np.diff(O[e, ts][:, cs[r][3]], axis=0), axis=1).mean()*1000
            rows.append((dp, tl, sat, sp, len(ts)))
        if rows:
            rows = np.array(rows)
            print(f"{name} r{r}: n={len(rows)}  pot max displacement cm med {np.median(rows[:,0]):.2f} (max {rows[:,0].max():.2f}) | max tilt deg med {np.median(rows[:,1]):.2f} (max {rows[:,1].max():.1f}) | joint sat frac {np.median(rows[:,2]):.2f} | eef speed mm/step {np.median(rows[:,3]):.2f}")
# per-joint saturation in wedge states, target vs train, robot0
for name, O, A in [('TRAIN', Otr, Atr), ('TARGET', Otg, Atg)]:
    R = potframe(O, 0); jr = jam_region(R[:, :200]); 
    a = A[:, :200][jr][:, 0:7]
    print(name, "r0 wedge states n", len(a), "per-joint sat frac", np.round((np.abs(a) > 0.98).mean(0), 2), " mean a", np.round(a.mean(0), 2))
```