HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 26 gives three results. First, the blended shift (w = 0.5) behaves the same as the simple fixed-yaw shift (w = 0) in every phase and yaw tercile, so the simpler form is enough. Second, both injections move the along-lever attractor by roughly the intended amount (handle inputs: -44 mm in near approach, -33 in turn, -48 in pull; virtual hand: -49, -39, -63). Third, a substantial command residual remains at the displaced position (15-24 mm/step), and the gripper command is biased toward closing in the approach (+0.51 for handle inputs, +0.28 for virtual hand, against +1.04 with no edit). Since the virtual-hand edit restores every Cartesian input exactly, what remains must come through the joint-angle inputs, which the network evidently also uses as a position code. The consistent completion is to shift the perceived joint angles (and their cos and sin) by the arm's average inverse Jacobian times the same shift (T6). I will evaluate T6 as real weights with the same test, look at how much the inverse Jacobian differs between phases, and compare against T1 and T2.

```python
# inverse Jacobian per phase (min-norm, translation only) to see how phase-dependent it is
JB = {}
for pname, mask in phases2.items():
    sel = sample_phase(mask & succ_mask, n=1500, seed=3); Oq = obs_tr[sel[:, 0], sel[:, 1]]
    Jp_ = np.linalg.pinv(jac6(Oq[:, 14:21])[0])[:, :, :3]
    JB[pname] = (Jp_.mean(0), Oq[:, 14:21].mean(0))
    print(pname, '\n  mean q', np.round(Oq[:, 14:21].mean(0), 2), ' rel. diff to JBAR: %.2f' % (np.linalg.norm(Jp_.mean(0) - JBAR) / np.linalg.norm(JBAR)),
          ' within-phase variability %.2f' % (np.linalg.norm(Jp_.std(0)) / np.linalg.norm(Jp_.mean(0))))

def G_matrix_T6(Jb, Qb, kq=1.0):
    G = np.zeros((64, 3))
    G[10:13] = np.eye(3); G[7:10] = np.eye(3); G[49:52] = -np.eye(3)
    G[14:21] = -kq * Jb; G[21:28] = kq * np.sin(Qb)[:, None] * Jb; G[28:35] = -kq * np.cos(Qb)[:, None] * Jb
    return G
def build_edit_G(G, kappa, w=0.0):
    L, c0 = shift_linear_map2(kappa, w)
    W0 = load_original('W0'); b0 = load_original('b0')
    M = (G / sig[:, None]) @ L * sig[None, :]
    Wd = {k: load_original(k) for k in NAMES}
    Wd['W0'] = W0 @ (np.eye(64) + M); Wd['b0'] = b0 + W0 @ ((G / sig[:, None]) @ (L @ mu + c0))
    return Wd
CANDS2 = {'A T1': build_edit2('T1', 1.0, 0.0), 'C T2': build_edit2('T2', 1.0, 0.0),
          'E T6 (T2+joints)': build_edit_G(G_matrix_T6(JBAR, QBAR), 1.0),
          'F T6 half joints': build_edit_G(G_matrix_T6(JBAR, QBAR, kq=0.5), 1.0)}
for pname, mask in phases2.items():
    sel = sample_phase(mask & succ_mask, n=1000); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = lev_tr[sel[:, 0], sel[:, 1]]; nn = n_tr[sel[:, 0], sel[:, 1]]
    print(f'\n=== {pname}')
    for cn, Wd in CANDS2.items():
        r = equiv_test(Wd, O, l, nn)
        print(f'  {cn:18s} s* {r["sstar"]:6.1f} mm | res {r["res"]:5.1f} mm/step | d_normal {r["dn"]:6.1f} d_up {r["dup"]:6.1f} | a7 mean diff {r["da7"]:+.2f} (abs {r["abs_da7"]:.2f})')
```