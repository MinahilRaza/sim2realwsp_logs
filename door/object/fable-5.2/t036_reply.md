HYPOTHESIS: The target handle lever is shorter (about 105 mm instead of 150 mm, ending about 20 mm before the handle site) and lower on top, while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 35 shows the yaw-estimate form of the shift (L4) is the most accurate overall. Its error is at most 3.0 mm in the approach (mean 0.7), 4.5 mm in the turn, 7.2 mm in the pull and 8.0 mm in the hold, against 9 mm everywhere for the fixed-yaw form and 8-13 mm in the later phases for the yaw-exact-at-rest form. Its weak point is handle angles pushed strongly the wrong way (below -0.1 rad, up to 23 mm), which in the data occur only in already-failed training episodes. I will first save the findings to the notes. Then I will build the candidate that combines the composite virtual-hand injection with the L4 shift and run the behavioural test in all phases and yaw terciles, together with a variant whose horizontal inverse-Jacobian columns come only from handle-at-rest states (the approach is the precision-critical phase), to see which Jacobian choice gives the lower residuals overall.

```python
open('/work/notes.md', 'a').write('''
## Network-side analysis (runs 15-35)
- Policy reproduces recorded actions to 3e-8. Panda FK from remembered DH params validated exactly (base (-0.56,0,0.912), tool z 0.204, eef frame = link7*Rz(-45deg)).
- Counterfactual tool cf_obs(O, disp): hand displaced with IK, all obs consistent. Original policy servoes hand along lever (restoring slope -0.3..-0.7 /step).
- Target dose-response: handle max angle correlates with along-lever hand pos (r=-0.77) and normal pos (r=0.88). Target ep1 (hand at x=-22mm, fingers astride) succeeds.
- Train: door-side finger passes AROUND the lever tip in 100% of successes (finger centre 10-25 mm beyond tip at crossing), then hooks behind last 1-2 cm. Target: finger 48-63 mm beyond short tip -> nothing to hook.
- Clamped finger separation target ep1 = 34.7 mm (like train) -> lever thickness along normal probably unchanged; top ~8 mm lower; length -45 mm.
- EDIT FAMILY (input side, rank-3 update of W0 + b0): obs' = obs + G (L obs + c0); edited net == orig net on obs' (checked 2e-8).
  shift Delta = kappa*LAM*[(D-S) + c_est], LAM=0.36; z part exact; c_est = R(psi)p0 estimate.
  * w=0 fixed yaw: shift err up to 9 mm (yaw) -> near-approach attractor shift varies -37/-44/-56 mm over yaw terciles (bad).
  * L4 (yaw estimate dpsi=[(S-D).ub - a_hat(q) - F*hinge]/0.10): err approach<=3mm, turn<=4.5, pull<=7.2, hold<=8; bad only for q<-0.1 (failed states).
  injection G: T1 (handle_pos+h2e) residual 15-20 mm/step, gripper bias +0.5; T2 (h2e+d2e-eef) similar; T6c (T2 + joint_pos/cos/sin via composite inverse Jacobian) residual 6-8 mm/step, gripper bias ~0.1-0.2. Floor with exact joints: 3 mm/step.
  => network uses joint angles as position code; consistent virtual hand needs joints too.
- Equivariance test = at hand displaced -45mm along lever (consistent obs), edited policy should command same twist/gripper as original at undisplaced state; s* = along-lever attractor shift.
''')
def composite_from(mask_xy_fn, mask_z_fn, weights=False, seed=5):
    Jp_all = Jpb; q_ = qb
    if weights:
        wc_ = np.cos(q_) ** 2; ws_ = np.sin(q_) ** 2
    else:
        wc_ = mask_xy_fn(q_).astype(float); ws_ = mask_z_fn(q_).astype(float)
    Axy = (Jp_all[:, :, :2] * wc_[:, None, None]).sum(0) / wc_.sum(); Az = (Jp_all[:, :, 2] * ws_[:, None]).sum(0) / ws_.sum()
    Qxy = (Ob[:, 14:21] * wc_[:, None]).sum(0) / wc_.sum(); Qz = (Ob[:, 14:21] * ws_[:, None]).sum(0) / ws_.sum()
    return Axy, Az, Qxy, Qz
def G_from(Axy, Az, Qxy, Qz):
    G = np.zeros((64, 3)); G[10:13] = np.eye(3); G[7:10] = np.eye(3); G[49:52] = -np.eye(3)
    G[14:21, :2] = -Axy; G[14:21, 2] = -Az
    G[21:28, :2] = np.sin(Qxy)[:, None] * Axy; G[21:28, 2] = np.sin(Qz) * Az
    G[28:35, :2] = -np.cos(Qxy)[:, None] * Axy; G[28:35, 2] = -np.cos(Qz) * Az
    return G
def build_from(G, L, c0):
    W0 = load_original('W0'); b0 = load_original('b0')
    M = (G / sig[:, None]) @ L * sig[None, :]
    Wd = {k: load_original(k) for k in NAMES}
    Wd['W0'] = W0 @ (np.eye(64) + M); Wd['b0'] = b0 + W0 @ ((G / sig[:, None]) @ (L @ mu + c0))
    return Wd
G_V1 = G_from(*composite_from(None, None, weights=True))
G_V2 = G_from(*composite_from(lambda q: np.abs(q) < 0.15, lambda q: q > 1.3))
print('states used for V2: xy', (np.abs(qb) < 0.15).sum(), ' z', (qb > 1.3).sum())
CAND5 = {'V1 cos2/sin2 + L4': build_from(G_V1, L4, c4), 'V2 rest/turned + L4': build_from(G_V2, L4, c4), 'V1 + fixed yaw (w=0)': WT[0.0]}
mask = phases2['near approach (0.02<d<0.10,|q|<0.05)'] & succ_mask
print('NEAR APPROACH by yaw tercile')
for lo, hi in ((-0.13, -0.045), (-0.045, 0.045), (0.045, 0.13)):
    sel = sample_phase(mask & (ydev >= lo) & (ydev < hi), n=600); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = lev_tr[sel[:, 0], sel[:, 1]]; nn = n_tr[sel[:, 0], sel[:, 1]]
    for cn, Wd in CAND5.items():
        r = equiv_test(Wd, O, l, nn)
        print(f'  yaw [{lo:+.3f},{hi:+.3f}) {cn:22s}: s* {r["sstar"]:6.1f} res {r["res"]:4.1f} d_normal {r["dn"]:5.1f} d_up {r["dup"]:5.1f} a7 diff {r["da7"]:+.2f} (abs {r["abs_da7"]:.2f})')
print('OTHER PHASES')
for pname in ('turn (0.1<q<1.4,h<0.05)', 'pull (0.05<h<0.3)', 'hold (h>0.3)'):
    sel = sample_phase(phases2[pname] & succ_mask, n=800); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = lev_tr[sel[:, 0], sel[:, 1]]; nn = n_tr[sel[:, 0], sel[:, 1]]
    for cn, Wd in CAND5.items():
        r = equiv_test(Wd, O, l, nn)
        print(f'  {pname:26s} {cn:22s}: s* {r["sstar"]:6.1f} res {r["res"]:4.1f} d_normal {r["dn"]:5.1f} d_up {r["dup"]:5.1f} a7 diff {r["da7"]:+.2f} (abs {r["abs_da7"]:.2f})')
```