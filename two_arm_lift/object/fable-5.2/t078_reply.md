HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 77 settles the question about B's joint shift. Removing the joint part leaves the hold-height regulation exactly as in the original (robot1's zero crossing does not move), so the policy regulates height from its joint angles and the joint shift is the working part of B. The stored constant is the best of the three variants in the grasped phases (gap to the exact re-reading 0.21 on the table, 0.56 in lift, 0.61 in hold, against 0.49 to 0.89 with no shift); the vertical-plane-only variant is better only at home. I keep B as stored. One interaction I have not yet checked is the period when one arm has already grasped and the other is still approaching, which becomes common with the delay (predicted entry about step 29 for robot1 against 41 for robot0). The phase projection is shared by both arms, so while it is still positive the delay term also lowers the shoulder command of the arm that is already holding its handle, and that could make it pull up alone and tilt the pot. This run measures, in recorded states with exactly one arm grasping and the pot on the table, the grasping arm's shoulder command under the original, B and the final weights in both environments, together with the projection there. If the final command is not clearly more negative than what the training policy itself does in that situation, the interaction is harmless; if it is much more negative, I need to limit the delay term for an arm that has already grasped.

```python
def one_grasp_report(lab, obs, phases, b, Wlist):
    hgt = obs[:, :, 2] - b - 0.8; g0 = phases[:, :, 2].astype(bool); g1 = phases[:, :, 3].astype(bool); Tt = np.arange(500)[None, :]
    for r, m_ in ((0, g0 & ~g1 & (hgt < 0.02) & (Tt < 150)), (1, g1 & ~g0 & (hgt < 0.02) & (Tt < 150))):
        X = obs[m_]
        if len(X) == 0: continue
        line = f'{lab} robot{r} grasping alone (pot on table, t<150), n={len(X)}: '
        for nm, Wx in Wlist:
            pc = preclip_of(Wx, X)[:, 8*r+1]; line += f'{nm} shoulder {np.median(pc):+.2f} [{np.percentile(pc, 10):+.2f},{np.percentile(pc, 90):+.2f}] | '
        ph = phiB(Hf(X, W_B)); i_ = intended(W_final2, X)[r][..., 2] * 1000; i_o = intended(W_orig, X)[r][..., 2] * 1000; i_b = intended(W_B, X)[r][..., 2] * 1000
        tilt = np.degrees(np.arccos(np.clip(quat_to_mat(X[:, 3:7].astype(float))[:, 2, 2], -1, 1)))
        line += f'phi {np.median(ph):+.2f} [{np.percentile(ph, 10):+.2f},{np.percentile(ph, 90):+.2f}] | intended dz mm/step orig {np.median(i_o):+.1f}, B {np.median(i_b):+.1f}, FINAL {np.median(i_):+.1f} | recorded tilt deg med {np.median(tilt):.1f} p90 {np.percentile(tilt, 90):.1f}'
        print(line)
WL = (('orig', W_orig), ('B', W_B), ('FINAL', W_final2))
one_grasp_report('TRAIN ', obs_tr, tr['phases'], 0.07, WL)
one_grasp_report('TARGET', obs_tg, tg['phases'], 0.084, WL)
# the first 20 steps after an arm's own first grasp while the other has not grasped: time course in target (recorded states)
for r in (0, 1):
    rows = []
    for e_ in range(20):
        t0 = pf_tg[e_, 2 + r]; t_other = pf_tg[e_, 3 - r] if pf_tg[e_, 3 - r] >= 0 else 500
        if t0 < 0 or t_other <= t0 + 5: continue
        tt_ = np.arange(t0, min(t0 + 20, t_other, 499)); X = obs_tg[e_, tt_]
        rows.append((np.median(preclip_of(W_orig, X)[:, 8*r+1]), np.median(preclip_of(W_B, X)[:, 8*r+1]), np.median(preclip_of(W_final2, X)[:, 8*r+1]), np.median(phiB(Hf(X, W_B)))))
    rows = np.array(rows)
    if len(rows): print(f'TARGET robot{r} first 20 steps after own grasp while other arm still without grasp (n episodes {len(rows)}): shoulder orig {np.median(rows[:, 0]):+.2f}, B {np.median(rows[:, 1]):+.2f}, FINAL {np.median(rows[:, 2]):+.2f}; phi {np.median(rows[:, 3]):+.2f} (range {rows[:, 3].min():+.2f}..{rows[:, 3].max():+.2f})')
```