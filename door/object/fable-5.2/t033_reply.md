HYPOTHESIS: The target handle lever is shorter (about 105 mm instead of 150 mm, ending about 20 mm before the handle site) and lower on top, while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 32 confirms that, with the joint inputs handled, the yaw accuracy of the shift matters in the near-approach phase. The yaw-exact-at-rest form (w = 1) gives attractor shifts of -42.5, -45.1 and -47.5 mm across yaw terciles, against -37, -44 and -56 mm for the fixed-yaw form, though it is slightly worse in the turn and pull phases because its yaw error grows as the handle turns. A cleaner formulation should be good in all phases: estimate the door-yaw deviation itself as a linear feature and use it in the fixed-yaw form. The component of (handle_pos − door_pos) along the mean lever direction equals a(q) + 0.10·δψ to first order, where a(q) depends only on the handle angle; so δψ ≈ [that component − a(q) − hinge term]/0.10, with a(q) linearised in handle_qpos and sin q (from the height difference). This keeps unit sensitivity to yaw at every handle angle. I will build this version (L4), tabulate its shift error by phase against the earlier forms, and then run the behavioural test.

```python
def shift_linear_map4(kappa, yaw_gain=1.0):
    # Delta = kappa*LAM*[(D - S) + c_est],  c_est = cbar + hinge*C_SEC + dpsi_hat * CPRIME   (z part exact)
    # dpsi_hat = [ (S-D)_xy . ub - a_hat(q) - F_SEC*hinge ] / 0.10 ,  a_hat(q) = -0.05 - 0.125*(ALPHA_Q*q + BETA_S*sin q), sin q = -(S_z - D_z + 0.025)/0.125
    L = np.zeros((3, 64)); c0 = np.zeros(3)
    L[:, 0:3] += np.eye(3); L[:, 3:6] -= np.eye(3)
    c0 += CBAR; L[:, 6] += C_SEC
    F_SEC = (-0.175 * (np.cos(H_SEC) - 1) + 0.10 * np.sin(H_SEC)) / H_SEC
    dl = np.zeros(64); d0 = 0.0                                        # dpsi_hat = dl . obs + d0
    dl[3:5] += ub[:2] / 0.10; dl[0:2] -= ub[:2] / 0.10                  # (S-D)_xy . ub / 0.10
    d0 += 0.05 / 0.10                                                   # - a_hat constant part: -(-0.05)/0.10
    dl[13] += 0.125 * ALPHA_Q / 0.10                                    # + 0.125*ALPHA_Q*q / 0.10
    # + 0.125*BETA_S*sin q / 0.10, with sin q = -(S_z - D_z + 0.025)/0.125
    dl[5] += -BETA_S / 0.10; dl[2] += BETA_S / 0.10; d0 += -BETA_S * 0.025 / 0.10
    dl[6] += -F_SEC / 0.10
    L += yaw_gain * np.outer(np.r_[CPRIME[:2], 0.0], dl); c0 += yaw_gain * np.r_[CPRIME[:2], 0.0] * d0
    return kappa * LAM * L, kappa * LAM * c0, dl, d0
L4, c4, dl4, d04 = shift_linear_map4(1.0)
# yaw estimate quality
for nm, D, psi0 in (('train', TR, psi0_tr), ('target', TG, psi0_tg)):
    O = D['obs']; est = O.reshape(-1, 64) @ dl4 + d04; true = np.repeat(psi0 - PSIBAR, 500)
    q = O[:, :, 13].ravel(); h = O[:, :, 6].ravel(); e = est - true
    print(f'{nm}: yaw-estimate error (rad): all rms {np.sqrt((e**2).mean()):.4f} max {np.abs(e).max():.4f}; |q|<0.05&h<0.02: max {np.abs(e[(np.abs(q)<0.05)&(h<0.02)]).max():.4f}; turn: max {np.abs(e[(q>0.1)&(q<1.4)&(h<0.05)]).max():.4f}; h>0.05: max {np.abs(e[h>0.05]).max():.4f}; q<-0.05: max {np.abs(e[q<-0.05]).max():.4f}')
def err_table_L(L, c0):
    out = {}
    for nm, D, lev, nn_ in (('train', TR, lev_tr, n_tr), ('target', TG, lev_tg, n_tg)):
        O = D['obs']; n_ep = O.shape[0]
        err = (O.reshape(-1, 64) @ L.T + c0).reshape(n_ep, 500, 3) + 0.045 * lev
        q = O[:, :, 13]; h = O[:, :, 6]
        e_abs = np.linalg.norm(err, axis=-1) * 1000; e_lev = (err * lev).sum(-1) * 1000; e_n = (err * nn_).sum(-1) * 1000
        for pn, m in (('approach |q|<0.1,h<0.05', (np.abs(q) < 0.1) & (h < 0.05)), ('turn 0.1<q<1.4,h<0.05', (q > 0.1) & (q < 1.4) & (h < 0.05)), ('pull 0.05<h<0.3', (h > 0.05) & (h < 0.3)), ('hold h>0.3', h > 0.3), ('q<-0.1', q < -0.1)):
            if m.sum(): out[(nm, pn)] = (e_abs[m].mean(), e_abs[m].max(), np.abs(e_lev[m]).max(), np.abs(e_n[m]).max())
    return out
tabs = {'w=0': err_table_L(*shift_linear_map2(1.0, 0.0)), 'w=0.5': err_table_L(*shift_linear_map2(1.0, 0.5)), 'w=1': err_table_L(*shift_linear_map2(1.0, 1.0)), 'L4': err_table_L(L4, c4)}
print('\nshift error (mm) [mean |err|, max |err|, max along-lever, max normal]')
for key in tabs['w=0']:
    print(f'{key[0]:6s} {key[1]:24s} ' + ' | '.join(f'{k}: ' + ' '.join(f'{v:4.1f}' for v in tabs[k][key]) for k in tabs))
```