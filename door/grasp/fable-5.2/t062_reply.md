HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

Successful entries occupy a window in the gripper frame: sideways offset about -3.5 to +10 mm (median 2.5) and along-handle offset about -8.5 to +7 mm (median -5.3), the same in both environments. Every blocked or jammed end state lies at the positive sideways edge or beyond (5-21 mm) and at the low end along the handle (-7.8 to -11.5 mm). That matters for my edit. The retreat response drifts sideways toward the window centre, which is helpful, but it also drifts further negative along the handle, which is toward the blocked side; the two training deep jams that released low ended blocked, while the two target ones that released high succeeded. I need the joint shape of the feasible window to judge this, so I will print a coarse two-dimensional table of entry offsets for all successes with the blocked points overlaid. If successes exist at low along-handle offsets when the sideways offset is small, the response's net drift is safe; if no success exists below about -9 mm at any sideways offset, the along-handle component of the response is a liability that I should try to reduce.

```python
ys = []; zs = []; src_ = []
for nm, O, HL, succ_ in [('tr', Otr, HLt, succ_tr), ('tg', Otg, HLg, succ_tg)]:
    for e in range(O.shape[0]):
        if not succ_[e]: continue
        idx = np.where((HL[e, :, 0] < 0.033) & (np.arange(500) > 30) & (O[e, :, 60] > 0.03))[0]
        if len(idx):
            ys.append(1000 * HL[e, idx[0], 1]); zs.append(1000 * HL[e, idx[0], 2]); src_.append((nm, e))
ys = np.array(ys); zs = np.array(zs)
yb = [-10, -5, 0, 3, 6, 9, 12, 16]; zb = [-12, -9, -7.5, -6, -4, 0, 5, 12, 20]
print('successful entries at fingertip-contact depth: counts by (hl_z rows, hl_y cols) in mm ; n=%d' % len(ys))
print('z \\ y   ' + ' '.join('%7s' % ('%d..%d' % (a, b)) for a, b in zip(yb[:-1], yb[1:])))
for z0, z1 in zip(zb[:-1], zb[1:]):
    print('%5.1f..%-5.1f' % (z0, z1) + ' '.join('%7d' % (((ys >= a) & (ys < b) & (zs >= z0) & (zs < z1)).sum()) for a, b in zip(yb[:-1], yb[1:])))
print('lowest-z successes:', sorted([(round(z, 1), round(y, 1), s) for y, z, s in zip(ys, zs, src_)])[:8])
print('highest-y successes:', sorted([(round(y, 1), round(z, 1), s) for y, z, s in zip(ys, zs, src_)])[-8:])
print('\nblocked / jammed states (hl_x, hl_y, hl_z mm ; f0):')
for nm, O, HL, e, t in [('tr', Otr, HLt, 9, 150), ('tr', Otr, HLt, 34, 150), ('tr', Otr, HLt, 49, 150), ('tr', Otr, HLt, 56, 150), ('tr', Otr, HLt, 78, 150), ('tr', Otr, HLt, 11, 60), ('tg', Otg, HLg, 5, 50), ('tg', Otg, HLg, 14, 54), ('tr', Otr, HLt, 9, 60), ('tr', Otr, HLt, 56, 46), ('tg', Otg, HLg, 7, 60), ('tg', Otg, HLg, 9, 100), ('tg', Otg, HLg, 6, 50), ('tg', Otg, HLg, 16, 45)]:
    print('   %s%-3d t=%3d  %s  f0 %.3f f1 %.3f' % (nm, e, t, np.round(1000 * HL[e, t], 1), O[e, t, 60], O[e, t, 61]))
# how did z evolve through jams that resolved in the recorded data (original policy)?
print('\nresolved jams (original policy): hl at jam -> at f0 first >=0.035 -> at entry (hl_x<25mm)')
for nm, O, HL, e in [('tg', Otg, HLg, 7), ('tg', Otg, HLg, 9), ('tg', Otg, HLg, 6), ('tg', Otg, HLg, 16), ('tr', Otr, HLt, 53), ('tr', Otr, HLt, 9), ('tr', Otr, HLt, 56)]:
    lag_ = -(O[e, :, 60] + O[e, :, 61])
    tj = np.where(lag_ > 0.005)[0][0]
    to = np.where((O[e, :, 60] >= 0.035) & (np.arange(500) > tj))[0][0]
    ent = np.where((HL[e, :, 0] < 0.025) & (np.arange(500) > to))[0]
    print('   %s%-3d jam t=%d %s -> open t=%d %s -> entry %s' % (nm, e, tj, np.round(1000 * HL[e, tj], 1), to, np.round(1000 * HL[e, to], 1), ('t=%d %s' % (ent[0], np.round(1000 * HL[e, ent[0]], 1))) if len(ent) else 'NONE (blocked)'))
```