HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 27 shows that shifting the perceived joint angles as well (T6) roughly halves the command residual at the displaced position in the phases that matter most: near approach 10.7 mm/step against 19.6 (handle inputs) and 23.6 (virtual hand without joints), with the gripper bias down to +0.10; turn 10.4; pull 9.5. So the network does use joint angles as a position code, and a consistent "virtual hand" must include them. The run also shows why one averaged inverse Jacobian is crude: it differs between phases by 20-115% but is stable within a phase (8-33%). The shift direction is itself tied to the phase (horizontal while the handle is at rest, vertical once it is turned down), so I can use a composite: the inverse-Jacobian columns for horizontal motion averaged over low-handle-angle states and the vertical column averaged over high-handle-angle states, with the cos/sin linearisation points chosen the same way. I will build that, and also compute two reference bounds (exact joint restoration with the linearised shift, and with the exact shift) to see how much residual comes from the Jacobian approximation versus the yaw linearisation.

```python
# composite inverse Jacobian: horizontal columns from states where the lever is near horizontal (weights cos^2 q), vertical column from states where it is near vertical (weights sin^2 q)
near_s = (d_all < 0.10) & succ_mask & (q_all > -0.1)
# balance the phases: sample equally from handle-angle bins so the long hold phase does not dominate
rs = np.random.default_rng(5); sel_list = []
for lo, hi in zip(np.linspace(-0.1, 1.6, 9)[:-1], np.linspace(-0.1, 1.6, 9)[1:]):
    for hlo, hhi in ((-1, 0.05), (0.05, 0.3), (0.3, 1)):
        idx = np.argwhere(near_s & (q_all >= lo) & (q_all < hi) & (h_all >= hlo) & (h_all < hhi))
        if len(idx) >= 50: sel_list.append(idx[rs.choice(len(idx), 300, replace=len(idx) < 300)])
selb = np.concatenate(sel_list); Ob = obs_tr[selb[:, 0], selb[:, 1]]
Jpb = np.linalg.pinv(jac6(Ob[:, 14:21])[0])[:, :, :3]; qb = Ob[:, 13]
wc = np.cos(qb) ** 2; ws = np.sin(qb) ** 2
A_xy = (Jpb[:, :, :2] * wc[:, None, None]).sum(0) / wc.sum(); A_z = (Jpb[:, :, 2] * ws[:, None]).sum(0) / ws.sum()
Q_xy = (Ob[:, 14:21] * wc[:, None]).sum(0) / wc.sum(); Q_z = (Ob[:, 14:21] * ws[:, None]).sum(0) / ws.sum()
JCOMP = np.c_[A_xy, A_z]
print('balanced sample size', len(selb), '\ncomposite inverse Jacobian:\n', np.round(JCOMP, 3), '\nQ_xy', np.round(Q_xy, 3), '\nQ_z ', np.round(Q_z, 3))
def G_matrix_T6c(kq=1.0):
    G = np.zeros((64, 3))
    G[10:13] = np.eye(3); G[7:10] = np.eye(3); G[49:52] = -np.eye(3)
    G[14:21] = -kq * JCOMP
    G[21:28, :2] = kq * np.sin(Q_xy)[:, None] * A_xy; G[21:28, 2] = kq * np.sin(Q_z) * A_z
    G[28:35, :2] = -kq * np.cos(Q_xy)[:, None] * A_xy; G[28:35, 2] = -kq * np.cos(Q_z) * A_z
    return G
W_T6c = build_edit_G(G_matrix_T6c(), 1.0)

def equiv_bounds(O, l, nn):
    # reference bounds: at the displaced state, restore joints exactly; shift Cartesian inputs by (i) exact shift, (ii) linearised shift
    tw0, a0 = twist_net(W, O); Oc = cf_obs(O, -0.045 * l); J, _, _ = jac6(Oc[:, 14:21]); out = {}
    for nm in ('exact shift', 'linear shift'):
        dl = -0.045 * l if nm == 'exact shift' else lin_shift(Oc, 1.0, 'secant')
        Ov = Oc.copy(); Ov[:, 14:35] = O[:, 14:35]; Ov[:, 10:13] += dl; Ov[:, 7:10] += dl; Ov[:, 49:52] -= dl
        a = policy_act(W, Ov); tw = np.einsum('nij,nj->ni', J, 0.05 * a[:, :7])
        out[nm] = (np.sqrt(((tw[:, :3] - tw0[:, :3]) ** 2).sum(1).mean()) * 1000, (a[:, 7] - a0[:, 7]).mean(), np.abs(a[:, 7] - a0[:, 7]).mean())
    return out
CANDS3 = {'A T1': CANDS2['A T1'], 'C T2': CANDS2['C T2'], 'E T6 (JBAR)': CANDS2['E T6 (T2+joints)'], 'G T6c (composite)': W_T6c}
for pname, mask in phases2.items():
    sel = sample_phase(mask & succ_mask, n=1000); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = lev_tr[sel[:, 0], sel[:, 1]]; nn = n_tr[sel[:, 0], sel[:, 1]]
    b = equiv_bounds(O, l, nn)
    print(f'\n=== {pname}   bounds with exact joint restoration: exact shift res {b["exact shift"][0]:.1f} (a7 abs {b["exact shift"][2]:.2f}); linear shift res {b["linear shift"][0]:.1f} (a7 diff {b["linear shift"][1]:+.2f}, abs {b["linear shift"][2]:.2f})')
    for cn, Wd in CANDS3.items():
        r = equiv_test(Wd, O, l, nn)
        print(f'  {cn:18s} s* {r["sstar"]:6.1f} mm | res {r["res"]:5.1f} mm/step | d_normal {r["dn"]:6.1f} d_up {r["dup"]:6.1f} | a7 mean diff {r["da7"]:+.2f} (abs {r["abs_da7"]:.2f})')
```