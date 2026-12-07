HYPOTHESIS: The target handle lever is shorter (about 105 mm instead of 150 mm, ending about 20 mm before the handle site) and lower on top, while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 39 shows all the constant joint-injection matrices are kinematically reasonable: offsetting on-policy joint configurations by A·shift moves the hand 35-45 mm inboard along the lever with errors of a few millimetres in the other directions and about 1° of rotation. The rest-state version (V2) is the most exact in the approach (-44.6, -2.9, -0.5 mm) but under-shifts in the turn (-35 mm); the cos²/sin² version (V1) is balanced except for lifting the hand 7 mm in the approach; and the least-squares right-inverse is the most uniform (-44.3 approach, -41.9 turn, -42.8 pull, -39.4 hold, off-axis errors under 5 mm). The decisive test is the self-consistent one: put the arm where the edited policy would hold it (habitual joints plus A·shift), build the true observation there including the new hand orientation, and check that the edited network outputs the same command as the original network at the habitual state. I will run that for the three matrices with the L4 shift, by phase and by yaw tercile in the near approach.

```python
def R_to_quat_batch(R, ref):
    # rotation matrices [N,3,3] -> quaternion xyzw, sign aligned with reference quaternions
    N_ = R.shape[0]; qo = np.zeros((N_, 4))
    tr_ = np.trace(R, axis1=1, axis2=2)
    w = np.sqrt(np.maximum(0, 1 + tr_)) / 2; x = np.sqrt(np.maximum(0, 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2])) / 2
    y = np.sqrt(np.maximum(0, 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2])) / 2; z = np.sqrt(np.maximum(0, 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2])) / 2
    # choose signs from the largest component
    cand = np.stack([x, y, z, w], 1); k = np.argmax(cand, 1)
    for i in range(N_):
        Ri = R[i]
        if k[i] == 3: q_ = [(Ri[2, 1] - Ri[1, 2]) / (4 * w[i]), (Ri[0, 2] - Ri[2, 0]) / (4 * w[i]), (Ri[1, 0] - Ri[0, 1]) / (4 * w[i]), w[i]]
        elif k[i] == 0: q_ = [x[i], (Ri[0, 1] + Ri[1, 0]) / (4 * x[i]), (Ri[0, 2] + Ri[2, 0]) / (4 * x[i]), (Ri[2, 1] - Ri[1, 2]) / (4 * x[i])]
        elif k[i] == 1: q_ = [(Ri[0, 1] + Ri[1, 0]) / (4 * y[i]), y[i], (Ri[1, 2] + Ri[2, 1]) / (4 * y[i]), (Ri[0, 2] - Ri[2, 0]) / (4 * y[i])]
        else: q_ = [(Ri[0, 2] + Ri[2, 0]) / (4 * z[i]), (Ri[1, 2] + Ri[2, 1]) / (4 * z[i]), z[i], (Ri[1, 0] - Ri[0, 1]) / (4 * z[i])]
        qo[i] = q_
    sgn = np.sign((qo * ref).sum(1)); sgn[sgn == 0] = 1
    return qo * sgn[:, None]
# check the conversion on recorded data
Rchk = quat_to_R_batch(O_all[:200, 52:56]); print('quat round trip error', np.abs(R_to_quat_batch(Rchk, O_all[:200, 52:56]) - O_all[:200, 52:56]).max())

def true_state_from(O_hab, Aq, L, c0):
    delta = O_hab @ L.T + c0
    q2 = O_hab[:, 14:21] + delta @ Aq.T
    Ot = O_hab.copy(); Ot[:, 14:21] = q2; Ot[:, 21:28] = np.cos(q2); Ot[:, 28:35] = np.sin(q2)
    p1_, R1_ = fk_full(q2); p0_, R0_ = fk_full(O_hab[:, 14:21])
    Ot[:, 49:52] = p1_; Ot[:, 10:13] = O_hab[:, 3:6] - p1_; Ot[:, 7:10] = O_hab[:, 0:3] - p1_
    dR = np.einsum('nij,nkj->nik', R1_, R0_)                         # world rotation taking habitual hand orientation to the true one
    Re_h = quat_to_R_batch(O_hab[:, 52:56]); Rs_h = quat_to_R_batch(O_hab[:, 56:60])
    Ot[:, 52:56] = R_to_quat_batch(np.einsum('nij,njk->nik', dR, Re_h), O_hab[:, 52:56])
    Ot[:, 56:60] = R_to_quat_batch(np.einsum('nij,njk->nik', dR, Rs_h), O_hab[:, 56:60])
    return Ot, delta
def self_consistent(Aq, G, L, c0, O, l, nn):
    Wd = build_from(G, L, c0); Ot, delta = true_state_from(O, Aq, L, c0); up = np.cross(l, nn)
    tw_e, a_e = twist_net(Wd, Ot); tw_o, a_o = twist_net(W, O)
    dp = Ot[:, 49:52] - O[:, 49:52]
    return dict(along=(dp * l).sum(1).mean() * 1000, along_sd=(dp * l).sum(1).std() * 1000, normal=(dp * nn).sum(1).mean() * 1000, up=(dp * up).sum(1).mean() * 1000,
                res=np.sqrt(((tw_e[:, :3] - tw_o[:, :3]) ** 2).sum(1).mean()) * 1000, dv_l=((tw_e[:, :3] - tw_o[:, :3]) * l).sum(1).mean() * 1000,
                dv_n=((tw_e[:, :3] - tw_o[:, :3]) * nn).sum(1).mean() * 1000, dv_u=((tw_e[:, :3] - tw_o[:, :3]) * up).sum(1).mean() * 1000,
                da7=(a_e[:, 7] - a_o[:, 7]).mean(), abs_da7=np.abs(a_e[:, 7] - a_o[:, 7]).mean(), act_rms=np.sqrt(((a_e - a_o)[:, :7] ** 2).sum(1).mean()))
def G_from_A(Aq, Qxy, Qz):
    G = np.zeros((64, 3)); G[10:13] = np.eye(3); G[7:10] = np.eye(3); G[49:52] = -np.eye(3)
    G[14:21] = -Aq
    G[21:28, :2] = np.sin(Qxy)[:, None] * Aq[:, :2]; G[21:28, 2] = np.sin(Qz) * Aq[:, 2]
    G[28:35, :2] = -np.cos(Qxy)[:, None] * Aq[:, :2]; G[28:35, 2] = -np.cos(Qz) * Aq[:, 2]
    return G
CG = {'V1': (A_v1, G_from_A(A_v1, Qxy1, Qz1)), 'V2': (A_v2, G_from_A(A_v2, Qxy2, Qz2)), 'LS': (A_ls, G_from_A(A_ls, Qxy1, Qz1))}
def report(tag, O, l, nn):
    for cn, (Aq, G) in CG.items():
        r = self_consistent(Aq, G, L4, c4, O, l, nn)
        print(f'  {tag:30s} {cn:3s}: hand moved along {r["along"]:6.1f} [sd {r["along_sd"]:3.1f}] normal {r["normal"]:5.1f} up {r["up"]:5.1f} mm | cmd mismatch rms {r["res"]:4.1f} (along {r["dv_l"]:+5.1f} normal {r["dv_n"]:+5.1f} up {r["dv_u"]:+5.1f}) mm/step | a7 diff {r["da7"]:+.2f} (abs {r["abs_da7"]:.2f}) | joint-action rms {r["act_rms"]:.3f}')
mask = phases2['near approach (0.02<d<0.10,|q|<0.05)'] & succ_mask
for lo, hi in ((-0.13, -0.045), (-0.045, 0.045), (0.045, 0.13)):
    sel = sample_phase(mask & (ydev >= lo) & (ydev < hi), n=600); report(f'near approach yaw[{lo:+.2f},{hi:+.2f})', obs_tr[sel[:, 0], sel[:, 1]], lev_tr[sel[:, 0], sel[:, 1]], n_tr[sel[:, 0], sel[:, 1]])
for pname in ('turn (0.1<q<1.4,h<0.05)', 'pull (0.05<h<0.3)', 'hold (h>0.3)'):
    sel = sample_phase(phases2[pname] & succ_mask, n=800); report(pname, obs_tr[sel[:, 0], sel[:, 1]], lev_tr[sel[:, 0], sel[:, 1]], n_tr[sel[:, 0], sel[:, 1]])
far = (d_all > 0.10) & succ_mask
sel = sample_phase(far, n=800); report('reach (d>0.10)', obs_tr[sel[:, 0], sel[:, 1]], lev_tr[sel[:, 0], sel[:, 1]], n_tr[sel[:, 0], sel[:, 1]])
```