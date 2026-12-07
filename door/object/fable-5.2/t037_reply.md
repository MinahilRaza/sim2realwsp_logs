HYPOTHESIS: The target handle lever is shorter (about 105 mm instead of 150 mm, ending about 20 mm before the handle site) and lower on top, while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 36 shows the yaw-estimate shift fixes the yaw spread in the precision-critical phase: with the composite virtual-hand injection, the near-approach attractor shift is now -42.5, -45.0 and -47.4 mm across yaw terciles (it was -37 to -56 with fixed yaw), with residuals of 5-6 mm/step and a gripper bias under 0.11. Taking the horizontal inverse-Jacobian columns from handle-at-rest states only (V2) makes the approach nearly ideal (residual 4.3-4.8, attractor -46.6 to -47.2, gripper bias 0) but degrades the turn phase (residual 11.9, attractor -35), whereas the cos²/sin² weighting (V1) is balanced (turn 7.3, attractor -41). The arm's inverse Jacobian evidently drifts as the handle turns. To see whether a small extra term can track that drift, I will tabulate the exact joint shift for a 45 mm along-lever move against handle angle, next to what V1 and V2 predict, per joint in units of input sigma.

```python
# exact joint shift for a 45 mm along-lever displacement versus handle angle (hinge < 0.05), compared with the two constant-Jacobian composites
Axy1, Az1, Qxy1, Qz1 = composite_from(None, None, weights=True)
Axy2, Az2, Qxy2, Qz2 = composite_from(lambda q: np.abs(q) < 0.15, lambda q: q > 1.3)
selb_e = selb[:, 0]; selb_t = selb[:, 1]
lb = lev_tr[selb_e, selb_t]; hb = Ob[:, 6]
dq_exact = np.einsum('nij,nj->ni', Jpb, 0.045 * lb)
dq_v1 = 0.045 * (lb[:, :2] @ Axy1.T + lb[:, 2:3] * Az1[None, :]); dq_v2 = 0.045 * (lb[:, :2] @ Axy2.T + lb[:, 2:3] * Az2[None, :])
print('joint shift per +45 mm along lever, in input-sigma units; rows: handle-angle bin (hinge<0.05) then hinge bins')
print('sigma of joints:', np.round(sig[14:21], 3))
bins = [(-0.1, 0.1), (0.1, 0.4), (0.4, 0.7), (0.7, 1.0), (1.0, 1.3), (1.3, 1.6)]
for lo, hi in bins:
    m = (qb >= lo) & (qb < hi) & (hb < 0.05)
    if m.sum() < 20: continue
    print(f'q [{lo:4.1f},{hi:4.1f}) n={m.sum():4d} exact {np.round(dq_exact[m].mean(0)/sig[14:21], 2)}  (std {np.round(dq_exact[m].std(0)/sig[14:21], 2)})')
    print(f'                         V1    {np.round(dq_v1[m].mean(0)/sig[14:21], 2)}')
    print(f'                         V2    {np.round(dq_v2[m].mean(0)/sig[14:21], 2)}')
for lo, hi in ((0.05, 0.3), (0.3, 0.45)):
    m = (hb >= lo) & (hb < hi)
    print(f'hinge [{lo},{hi}) n={m.sum():4d} exact {np.round(dq_exact[m].mean(0)/sig[14:21], 2)}  (std {np.round(dq_exact[m].std(0)/sig[14:21], 2)})')
    print(f'                         V1    {np.round(dq_v1[m].mean(0)/sig[14:21], 2)}')
    print(f'                         V2    {np.round(dq_v2[m].mean(0)/sig[14:21], 2)}')
```