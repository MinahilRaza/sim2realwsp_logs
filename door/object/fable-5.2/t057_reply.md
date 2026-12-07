HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The hand-model helpers give point clouds of the palm and both fingers in the rotating handle frame, in which the latch axis is the line x = -0.125 m, z = 0. I will now compute the clearance between the hand and the assumed handle-base cylinder (radius 25 mm about the latch axis, extending from the door to 25 mm in front of the lever plane) for the recorded training hand poses shifted inward along the lever by 0, 30, 38 and 45 mm, binned by handle angle and separately for palm and fingers. With zero shift the clearance must be clearly positive (a sanity check, since training works). If the 45 mm shift shows penetration at handle angles below the 1.13 rad release angle or during the pull, the full-equivalence strategy is physically blocked and the shift magnitude must be chosen from this clearance curve instead.

```python
def base_clearance(D, eps_list, shifts, R_CYL=0.025, y_lo=-0.025, y_hi=0.10):
    # clearance (m) of hand points to the handle-base cylinder (axis: x=-0.125,z=0 in handle frame) after shifting the hand by -s along the lever
    rec = []
    for i in eps_list:
        o = D['obs'][i]; ts = np.where((o[:, 13] > 0.02) | (np.linalg.norm(o[:, 10:13], axis=1) < 0.06))[0]
        if len(ts) == 0: continue
        H = hand_pts_handle_frame(D, i, ts)
        row = {'q': o[ts, 13], 'h': o[ts, 6], 'ep': np.full(len(ts), i), 't': ts}
        for part in ['palm', 'f1', 'f2']:
            P = H[part]
            for s in shifts:
                rad = np.sqrt((P[..., 0] - s + 0.125) ** 2 + P[..., 2] ** 2) - R_CYL
                iny = (P[..., 1] > y_lo) & (P[..., 1] < y_hi)
                rad = np.where(iny, rad, np.inf)
                row[(part, s)] = rad.min(axis=1)
        rec.append(row)
    out = {k: np.concatenate([r[k] for r in rec]) for k in rec[0]}
    return out
shifts = [0.0, 0.030, 0.038, 0.045]
BC = base_clearance(TR, list(np.where(suc_tr)[0]), shifts)
print("Clearance (mm) between hand parts and assumed handle-base cylinder, training hand poses shifted inward along the lever. min / 5th pct / median per handle-angle bin")
qb_edges = [(-0.1, 0.02), (0.02, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.13), (1.13, 1.4), (1.4, 1.6)]
for part in ['palm', 'f1', 'f2']:
    print(part)
    for lo_, hi_ in qb_edges:
        mk = (BC['q'] > lo_) & (BC['q'] <= hi_)
        if mk.sum() == 0: continue
        line = f"  q in ({lo_:.2f},{hi_:.2f}] n={mk.sum():5d}"
        for s in shifts:
            c = BC[(part, s)][mk]; c = c[np.isfinite(c)]
            line += f" | s={s*1e3:2.0f}: " + (f"{c.min()*1e3:6.1f}/{np.percentile(c,5)*1e3:6.1f}/{np.median(c)*1e3:6.1f}" if len(c) else "   (no overlap in y)   ")
        print(line)
# same for target episode 1 and 19 (successes), unshifted, as reference of what works
BCt = base_clearance(TG, [1, 19, 0, 7], [0.0])
for part in ['palm', 'f1', 'f2']:
    c = BCt[(part, 0.0)]; print("target eps 1,19,0,7 unshifted", part, "min clearance mm", np.round(c[np.isfinite(c)].min() * 1e3, 1) if np.isfinite(c).any() else None)
```