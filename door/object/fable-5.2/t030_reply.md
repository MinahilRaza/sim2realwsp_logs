HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 29 shows how the grasp is formed. In every successful training episode the door-side finger gets behind the lever by passing around its free end: at the moment it crosses the front face its centre is 10-25 mm beyond the tip (mean 15.6 mm, std 3.3), and 15 steps later it is tucked behind the last centimetre or two of the lever. In target the same finger crosses 48-63 mm beyond the short tip and ends 29-47 mm beyond it, so there is nothing to hook. A 45 mm inboard shift reproduces the training clearance exactly, and the tolerance is only a few millimetres on the inboard side, so the shift must be accurate in the near-approach phase for every door yaw. The earlier yaw-tercile test with the handle-inputs edit showed the attractor shift varying from -35 to -57 mm across yaw, which would be too much. I will repeat that test for the composite virtual-hand edit (T6c) in the near-approach and turn phases, and check the clamped finger separation in the target successes to confirm the lever is also thinner.

```python
ydev = np.repeat((psi0_tr - PSIBAR)[:, None], 500, axis=1)
CANDS4 = {'A T1': CANDS2['A T1'], 'C T2': CANDS2['C T2'], 'G T6c': W_T6c}
for pname in ('near approach (0.02<d<0.10,|q|<0.05)', 'turn (0.1<q<1.4,h<0.05)'):
    mask = phases2[pname] & succ_mask
    print(f'=== {pname} by door-yaw tercile')
    for lo, hi in ((-0.13, -0.045), (-0.045, 0.045), (0.045, 0.13)):
        sel = sample_phase(mask & (ydev >= lo) & (ydev < hi), n=800); O = obs_tr[sel[:, 0], sel[:, 1]]
        l = lev_tr[sel[:, 0], sel[:, 1]]; nn = n_tr[sel[:, 0], sel[:, 1]]
        # slope of the original field along the lever (mm/step per mm) for reference
        tw0, _ = twist_net(W, O); twp, _ = twist_net(W, cf_obs(O, 0.01 * l)); twm, _ = twist_net(W, cf_obs(O, -0.01 * l))
        slope = (((twp[:, :3] - twm[:, :3]) * l).sum(1)).mean() / 0.02
        print(f'  yaw dev [{lo:+.3f},{hi:+.3f}) n={len(sel)}  original field slope {slope:.2f} /step')
        for cn, Wd in CANDS4.items():
            r = equiv_test(Wd, O, l, nn)
            print(f'      {cn:8s} s* {r["sstar"]:6.1f} mm | res {r["res"]:5.1f} | d_normal {r["dn"]:6.1f} d_up {r["dup"]:6.1f} | a7 diff {r["da7"]:+.2f} (abs {r["abs_da7"]:.2f})')

print('\nclamped finger separation at the end of successful episodes (finger commanded closed, a7>0):')
for nm, D, eps in (('train', TR, [0, 2, 3, 4, 5, 6]), ('target', TG, [1, 19])):
    for i in eps:
        o = D['obs'][i, 450:500]; a = D['actions'][i, 450:500, 7]
        print(f'  {nm} ep {i}: f1 {o[:, 60].mean()*1000:5.1f} f2 {o[:, 61].mean()*1000:6.1f} separation {(o[:, 60]-o[:, 61]).mean()*1000:5.1f} mm, mean a7 {a.mean():+.2f}, handle q {o[:, 13].mean():.2f}, hinge {o[:, 6].mean():.2f}')
```