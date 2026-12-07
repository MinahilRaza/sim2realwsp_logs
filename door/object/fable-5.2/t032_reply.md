HYPOTHESIS: The target handle lever is shorter (about 105 mm instead of 150 mm, ending about 20 mm before the handle site) and lower on top, while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 31 isolates the source of the yaw dependence. With joints restored exactly and the exact shift, the attractor is at -45 mm in every tercile, as it must be. With exact joints and the linearised (fixed-yaw) shift it spreads to -36, -44 and -55 mm. With the composite Jacobian and the exact shift it stays within -42.5 to -47.6 mm. So the fixed-yaw linearisation is the culprit here, presumably because a few millimetres of error along the door normal moves the along-lever target on the curved approach path. That makes the blend weight w relevant after all, even though the earlier handle-inputs test (which did not correct the joints) showed no benefit from it. I will now test the yaw-exact-at-rest blend directly in this decomposition and as real composite virtual-hand weights, for w = 0, 0.5 and 1, by yaw tercile in the near-approach phase, and also check the turn, pull and hold phases so that I do not fix the approach at the expense of the later phases.

```python
def lin_shift2(O, kappa, w):
    L, c0 = shift_linear_map2(kappa, w); return O @ L.T + c0
def mv_exactJ_linshift_w(w):
    def f(Oc, O, s):
        dl = lin_shift2(Oc, 1.0, w); Ov = Oc.copy(); qv = ik_displace(Oc[:, 14:21], -dl)
        Ov[:, 14:21] = qv; Ov[:, 21:28] = np.cos(qv); Ov[:, 28:35] = np.sin(qv)
        Ov[:, 10:13] += dl; Ov[:, 7:10] += dl; Ov[:, 49:52] -= dl
        return Ov
    return f
def build_T6c(kappa, w, kq=1.0):
    L, c0 = shift_linear_map2(kappa, w); G = G_matrix_T6c(kq)
    W0 = load_original('W0'); b0 = load_original('b0')
    M = (G / sig[:, None]) @ L * sig[None, :]
    Wd = {k: load_original(k) for k in NAMES}
    Wd['W0'] = W0 @ (np.eye(64) + M); Wd['b0'] = b0 + W0 @ ((G / sig[:, None]) @ (L @ mu + c0))
    return Wd
WT = {w: build_T6c(1.0, w) for w in (0.0, 0.5, 1.0)}
mask = phases2['near approach (0.02<d<0.10,|q|<0.05)'] & succ_mask
print('NEAR APPROACH by yaw tercile')
for lo, hi in ((-0.13, -0.045), (-0.045, 0.045), (0.045, 0.13)):
    sel = sample_phase(mask & (ydev >= lo) & (ydev < hi), n=500); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = lev_tr[sel[:, 0], sel[:, 1]]; nn = n_tr[sel[:, 0], sel[:, 1]]
    line = f'  yaw [{lo:+.3f},{hi:+.3f}):'
    for w in (0.0, 0.5, 1.0):
        r = sstar_generic(mv_exactJ_linshift_w(w), O, l); line += f'  exactJ+lin(w={w}) s* {r[0]:6.1f} res {r[1]:4.1f} |'
    print(line)
    for w in (0.0, 0.5, 1.0):
        r = equiv_test(WT[w], O, l, nn)
        print(f'        T6c weights w={w}: s* {r["sstar"]:6.1f} res {r["res"]:4.1f} d_normal {r["dn"]:5.1f} d_up {r["dup"]:5.1f} a7 diff {r["da7"]:+.2f}')
print('\nOTHER PHASES (all yaw)')
for pname in ('turn (0.1<q<1.4,h<0.05)', 'pull (0.05<h<0.3)', 'hold (h>0.3)'):
    sel = sample_phase(phases2[pname] & succ_mask, n=800); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = lev_tr[sel[:, 0], sel[:, 1]]; nn = n_tr[sel[:, 0], sel[:, 1]]
    for w in (0.0, 0.5, 1.0):
        r = equiv_test(WT[w], O, l, nn)
        print(f'  {pname:26s} T6c w={w}: s* {r["sstar"]:6.1f} res {r["res"]:4.1f} d_normal {r["dn"]:5.1f} d_up {r["dup"]:5.1f} a7 diff {r["da7"]:+.2f} (abs {r["abs_da7"]:.2f})')
```