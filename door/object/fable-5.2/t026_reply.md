HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 25 explains the outliers: they are states with the handle pushed far the wrong way (q down to -0.47 rad) at the end of already-failed training episodes, where a linear stand-in for 1 − cos q cannot work. For the common range of -0.05 to 0.1 rad the blended shift is accurate to about 5 mm at w = 0.5 and 2 mm at w = 1, and for the frequent small negative rest angles after a bump (-0.04 to -0.09 rad) the extra error is about 1-2 mm. So both the simple fixed-yaw shift (w = 0) and a blend (w = 0.5) are viable. Now I compare the candidate edits as real edited weights on behaviour: handle-inputs injection (T1) against virtual-hand injection (T2), each with w = 0 and w = 0.5, at strength 1. The test is the along-lever placement attractor and command residual on training states with the hand displaced 45 mm inboard, by phase, plus the near-approach phase split by door-yaw tercile, and the signed gripper command. I will also check that on the recorded target states (hand beyond the tip) the edited policy commands inboard motion.

```python
def build_edit2(mode, kappa, w):
    L, c0 = shift_linear_map2(kappa, w); G = G_matrix(mode)
    W0 = load_original('W0'); b0 = load_original('b0')
    M = (G / sig[:, None]) @ L * sig[None, :]
    Wd = {k: load_original(k) for k in NAMES}
    Wd['W0'] = W0 @ (np.eye(64) + M); Wd['b0'] = b0 + W0 @ ((G / sig[:, None]) @ (L @ mu + c0))
    return Wd
def twist_net(Wd, O):
    a = policy_act(Wd, O); J, _, _ = jac6(O[:, 14:21])
    return np.einsum('nij,nj->ni', J, 0.05 * a[:, :7]), a
def equiv_test(Wd, O, l, nn, SGRID=np.array([-0.075, -0.06, -0.045, -0.03, -0.015, 0.0, 0.015])):
    up = np.cross(l, nn); tw0, a0 = twist_net(W, O)
    vl = []; out = {}
    for s in SGRID:
        Oc = cf_obs(O, s * l[:, :]); tw, a = twist_net(Wd, Oc)
        vl.append((((tw[:, :3] - tw0[:, :3]) * l).sum(1)).mean() * 1000)
        if abs(s + 0.045) < 1e-9:
            out['res'] = np.sqrt(((tw[:, :3] - tw0[:, :3]) ** 2).sum(1).mean()) * 1000
            out['dn'] = (((tw[:, :3] - tw0[:, :3]) * nn).sum(1)).mean() * 1000
            out['dup'] = (((tw[:, :3] - tw0[:, :3]) * up).sum(1)).mean() * 1000
            out['da7'] = (a[:, 7] - a0[:, 7]).mean(); out['abs_da7'] = np.abs(a[:, 7] - a0[:, 7]).mean()
    vl = np.array(vl)
    out['sstar'] = np.interp(0.0, vl[::-1], SGRID[::-1]) * 1000 if (vl.max() > 0 and vl.min() < 0) else np.nan
    return out
phases2 = {
    'near approach (0.02<d<0.10,|q|<0.05)': (d_all > 0.02) & (d_all < 0.10) & (np.abs(q_all) < 0.05) & (h_all < 0.02),
    'turn (0.1<q<1.4,h<0.05)': (q_all > 0.1) & (q_all < 1.4) & (h_all < 0.05),
    'pull (0.05<h<0.3)': (h_all > 0.05) & (h_all < 0.3),
    'hold (h>0.3)': (h_all > 0.3)}
CANDS = {'none': W, 'A T1 w0': build_edit2('T1', 1.0, 0.0), 'B T1 w.5': build_edit2('T1', 1.0, 0.5),
         'C T2 w0': build_edit2('T2', 1.0, 0.0), 'D T2 w.5': build_edit2('T2', 1.0, 0.5)}
succ_mask = np.repeat(TR['success'][:, None].astype(bool), 500, axis=1)
for pname, mask in phases2.items():
    sel = sample_phase(mask & succ_mask, n=1000); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = lev_tr[sel[:, 0], sel[:, 1]]; nn = n_tr[sel[:, 0], sel[:, 1]]
    print(f'\n=== {pname} (n={len(sel)})   [s* = along-lever attractor shift, want about -45 mm; res = command residual at -45 mm]')
    for cn, Wd in CANDS.items():
        r = equiv_test(Wd, O, l, nn)
        print(f'  {cn:10s} s* {r["sstar"]:6.1f} mm | res {r["res"]:5.1f} mm/step | d_normal {r["dn"]:6.1f} d_up {r["dup"]:6.1f} | a7 mean diff {r["da7"]:+.2f} (abs {r["abs_da7"]:.2f})')
# near-approach by yaw tercile
mask = phases2['near approach (0.02<d<0.10,|q|<0.05)'] & succ_mask
ydev = np.repeat((psi0_tr - PSIBAR)[:, None], 500, axis=1)
print('\n=== near approach by door-yaw tercile')
for lo, hi in ((-0.13, -0.045), (-0.045, 0.045), (0.045, 0.13)):
    sel = sample_phase(mask & (ydev >= lo) & (ydev < hi), n=700); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = lev_tr[sel[:, 0], sel[:, 1]]; nn = n_tr[sel[:, 0], sel[:, 1]]
    print(f'  yaw dev in [{lo:+.3f},{hi:+.3f}) n={len(sel)}')
    for cn, Wd in CANDS.items():
        if cn == 'none': continue
        r = equiv_test(Wd, O, l, nn)
        print(f'      {cn:10s} s* {r["sstar"]:6.1f} mm | res {r["res"]:5.1f} | d_normal {r["dn"]:6.1f} d_up {r["dup"]:6.1f} | a7 diff {r["da7"]:+.2f} (abs {r["abs_da7"]:.2f})')
```