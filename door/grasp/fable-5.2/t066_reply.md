HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The free-space extrapolation is crude, but its message is consistent with the command tables and it is unfavourable for the detector. With either the 2.5 cm or the 4 cm setting the gripper comes back to contact depth 15-20 mm toward the handle base (no recorded success is below -9 mm), and in the episodes with longer responses it is also 10-30 mm off sideways (target ep6, ep16, ep7, ep9, all of which currently succeed). Only ep5 and ep14 return inside the sideways window. So the closed-gripper reaction is a sweep, not a safe back-off, and it could break more episodes than it repairs. That shifts my attention to the cause upstream of the jam, which is opening timing. I do not yet know how different the opening profile actually is between environments, because the policy also dithers its gripper command. Target episode i starts from the same state as training episode i, so I will compare finger opening, gripper command, depth and sideways offset step by step for matched episodes (the two jam failures, one deep jam and two normal ones). If the target fingers trail the training fingers by a roughly constant number of steps at the same arm position, a compensation in how early or how firmly the gripper is commanded open is the natural, cause-level fix.

```python
def matched(e, ts):
    print('episode %d  (train %s / target %s)' % (e, 'S' if succ_tr[e] else 'F', 'S' if succ_tg[e] else 'F'))
    print('   t | TRAIN f0     f1     a7    hl_x  hl_y  hl_z | TARGET f0     f1     a7    hl_x  hl_y  hl_z')
    for t in ts:
        a = Otr[e, t]; b = Otg[e, t]
        print('  %3d | %.4f %.4f %+.2f  %5.1f %5.1f %5.1f | %.4f %.4f %+.2f  %5.1f %5.1f %5.1f' % (t, a[60], a[61], Atr[e, t, 7], 1000 * HLt[e, t, 0], 1000 * HLt[e, t, 1], 1000 * HLt[e, t, 2],
                                                                                         b[60], b[61], Atg[e, t, 7], 1000 * HLg[e, t, 0], 1000 * HLg[e, t, 1], 1000 * HLg[e, t, 2]))
for e in [14, 5, 9, 2]:
    matched(e, list(range(26, 58, 2)))
# aggregate: step at which finger 1 / finger 0 first exceed thresholds, train vs target (first 20 matched episodes)
def first_t(O, col, thr, sign):
    out_ = []
    for e in range(20):
        v = sign * O[e, :, col]
        idx = np.where(v > thr)[0]
        out_.append(idx[0] if len(idx) else 999)
    return np.array(out_)
print('\nstep at which opening first exceeds threshold (episodes 0-19): train | target | difference')
for thr in [0.005, 0.015, 0.025, 0.035]:
    a0 = first_t(Otr, 60, thr, +1); b0 = first_t(Otg, 60, thr, +1); a1 = first_t(Otr, 61, thr, -1); b1 = first_t(Otg, 61, thr, -1)
    ok = (a0 < 900) & (b0 < 900)
    print('  thr %.3f: finger0 train med %d target med %d, median diff %+.0f (q10 %+.0f q90 %+.0f) | finger1 train med %d target med %d, median diff %+.0f' % (thr, np.median(a0[ok]), np.median(b0[ok]), np.median((b0 - a0)[ok]), np.quantile((b0 - a0)[ok], .1), np.quantile((b0 - a0)[ok], .9), np.median(a1), np.median(b1), np.median(b1 - a1)))
```