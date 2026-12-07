HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed schedule with no dependence on hand height relative to the carton, so on the short carton the fingers close above or at its top and then descend half-closed onto it; because the gripper is rolled about 11 degrees, the carton also sits 1.5-3 cm off-centre between the fingers at that height, which matters once the fingers must pass down around the carton.

The per-episode table adds a second ingredient. At the first close the carton axis is off-centre along the finger-closing direction by 0.3-3.3 cm (larger for high arrivals and far cartons), identical in both environments for matched seeds. In training this is harmless because the fingers close beside the tall carton and push it to the centre; in the target the half-closed fingers come down from above, and failures have 1-4.6 cm lateral offset at contact against 0.2-1.2 cm in successes. The numbers suggest the approach servo centres the carton origin in the gripper frame (relative y → 0), which for a rolled gripper leaves an axis offset proportional to the height above the origin, and that the natural half-closed descent is purely vertical and does not correct it. If so, holding the fingers open and still (approach mode) while descending would keep centring the carton, which would make the saved gate helpful rather than risky. I will test this: on the recorded descent states, compute the steady-response hand motion with open, still fingers in gripper-frame coordinates and relate it to the true relative y and to x_pad, to find the servo's equilibrium.

```python
def still_open_motion(D):
    Do = open_fingers(D); o = raw_out(f32(orig), Do); J = jac(D[:, 14:21])[:, :3]
    v = np.einsum('nij,nj->ni', J, 0.008 * clipa(o[:, :7]))          # world, m/step (steady-response model)
    o_n = raw_out(f32(orig), D); v_n = np.einsum('nij,nj->ni', J, 0.008 * clipa(o_n[:, :7]))
    R = Rot.from_quat(D[:, 52:56]); vg = R.inv().apply(v); vg_n = R.inv().apply(v_n)
    xp, yp, rel = pad_offset(D)
    return v, vg, v_n, vg_n, xp, yp, rel
for nm, D, idx, obs_ in [('TARGET', Dtg, idx_tg, obs_tg), ('TRAIN', Dtr, idx_tr, obs_tr)]:
    v, vg, v_n, vg_n, xp, yp, rel = still_open_motion(D)
    actual = np.array([obs_[e, t + 1, 49:52] - obs_[e, t, 49:52] for (e, t) in idx]); actual_g = Rot.from_quat(D[:, 52:56]).inv().apply(actual)
    print(nm, f'n={len(D)}  true rel_y mean {rel[:, 1].mean() * 100:+.2f} cm (std {rel[:, 1].std() * 100:.2f}), y_pad mean {yp.mean() * 100:+.2f}, x_pad mean {xp.mean() * 100:+.2f}')
    print('   gripper-frame motion mm/step: recorded actual', (actual_g.mean(0) * 1000).round(2), '| model with recorded fingers', (vg_n.mean(0) * 1000).round(2), '| model with still open fingers', (vg.mean(0) * 1000).round(2))
    # lateral servo: v_y (gripper y) vs rel_y ; x servo: v_x vs x_pad
    for label, vv in [('still-open model', vg), ('recorded-finger model', vg_n), ('recorded actual', actual_g)]:
        sy, iy = np.polyfit(rel[:, 1], vv[:, 1], 1); sx, ix = np.polyfit(xp, vv[:, 0], 1)
        print(f'   {label:22s}: v_y = {sy:+.3f}*rel_y {iy * 1000:+.2f}mm (zero at rel_y {-iy / sy * 100:+.1f} cm, corr {np.corrcoef(rel[:, 1], vv[:, 1])[0, 1]:+.2f}) | v_x = {sx:+.3f}*x_pad {ix * 1000:+.2f}mm (zero at x_pad {-ix / sx * 100:+.1f} cm, corr {np.corrcoef(xp, vv[:, 0])[0, 1]:+.2f})')
    for lo, hi in [(-0.06, -0.02), (-0.02, -0.01), (-0.01, 0.0), (0.0, 0.01), (0.01, 0.05)]:
        m = (rel[:, 1] >= lo) & (rel[:, 1] < hi)
        if m.sum() > 3: print(f'      rel_y in [{lo},{hi}): n {m.sum():3d} still-open v_y {vg[m, 1].mean() * 1000:+.2f} mm/step, v_z(world) {v[m, 2].mean() * 1000:+.2f}; recorded actual v_y {actual_g[m, 1].mean() * 1000:+.2f}, v_z(world) {actual[m, 2].mean() * 1000:+.2f}')
```