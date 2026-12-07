HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 50, with frozen-at-touchdown arms and 300 steps, confirms that the delay works but has a real optimum. A+B at x1.0 gives predicted clean touchdowns of 0.71 (robot0) and 0.79 (robot1) in the target against 0.24 and 0.46 for the original, and it keeps training at 0.74 and 0.92. Deadlock on the strong side is real: at x1.15, 15% of robot0 cases never come down in 300 steps, and at x1.3, 47%. Among arms that do come down, robot0's clean share saturates near 0.70 to 0.73 at every strength, which equals its training value, so that residual is intrinsic to the policy and the delay only needs to be strong enough to reach it. The remaining weakness is that the phase projection plateaus near 0.58 once aligned, leaving robot0 only a small positive shoulder command to start the descent. A small admixture of the alignment direction could widen this margin and add stall recovery, but only if that direction is high on real stalled states and near zero on real grasping states. This run measures the per-robot alignment projection on the recorded target episodes by time window for stalled and grasping robots. If stalled robots show values near 1 and grasping robots near 0 with little overlap, a mixed edit is justified; if they overlap, I keep the pure phase delay.

```python
print('alignment projection phi_al (own robot), medians per window; g = share of steps with own grasp')
rows_ = []
for e_ in range(20):
    for r in (0, 1):
        P_ = (H1tg[e_] - MREF_AL[r]) @ D_AL[r]
        line = f'seed {int(tg["seed"][e_]):2d} {"S" if succ_t[e_] else "F"} r{r}: '
        for nm, sl in wins2:
            gsh = g_tg[e_, sl, r].mean(); line += f'[{nm} g {gsh:.1f} phi_al {np.median(P_[sl]):+.2f}] '
            rows_.append((r, nm, gsh, np.median(P_[sl]), np.median(PC_tg[e_, sl, 8*r+1])))
        print(line)
rows_ = np.array([(a, wins2.index(next(w for w in wins2 if w[0] == b)), c, d, e) for a, b, c, d, e in rows_], float)
for r in (0, 1):
    for wi in (1, 2, 3):
        m_ = (rows_[:, 0] == r) & (rows_[:, 1] == wi)
        st_ = m_ & (rows_[:, 2] < 0.1) & (rows_[:, 4] > 0.5)       # no grasp and shoulder pushing: stalled
        gr_ = m_ & (rows_[:, 2] > 0.8)
        print(f'r{r} window {wins2[wi][0]}: stalled (n={st_.sum()}) phi_al {np.round(np.sort(rows_[st_, 3]), 2)} | grasping (n={gr_.sum()}) phi_al {np.round(np.sort(rows_[gr_, 3]), 2)}')
```