HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 23 shows the weight-edit machinery is exact: the edited network equals the original network on the transformed observation to 2e-8. The simplest linearisation of the 45 mm shift (yaw fixed at the centre of its range, hinge handled by a secant) has a mean error of 4.7 mm and a maximum of 9 mm, almost all of it from the unobserved door yaw (up to ±4.9 mm along the lever and ±8 mm along the door normal at the extreme yaws). Since the approach phase is where the open fingers must pass around the lever tip, I would like the shift to be more accurate there. At handle angle zero the lever direction is an exact linear function of handle_pos − door_pos for any yaw, so I will test a blend: a fraction w of the shift uses that exact relation (with a linear correction in handle_qpos, sin q and hinge so that it stays valid as the handle turns and the door opens) and the rest uses the fixed-yaw form, whose yaw errors have the opposite sign later in the task. I will tabulate the shift error by phase for several w and choose the one with the smallest worst-case error.

```python
ALPHA_Q, BETA_S = 1.27, -0.995            # (1 - cos q) ~ ALPHA_Q*q + BETA_S*sin q on [0, pi/2]  (exact at q = pi/4 and pi/2)
qq = np.linspace(-0.15, 1.5708, 400)
print('max |(1-cos q) - (a q + b sin q)| on [-0.15, pi/2]:', np.abs((1 - np.cos(qq)) - (ALPHA_Q * qq + BETA_S * np.sin(qq))).max())
J2 = np.array([[0, -1.0], [1.0, 0]])
K0 = 1.5 * np.eye(2) - J2                 # exact at q=0: R(psi)p0_xy = K0 (S-D)_xy
print('K0 check at q=0 (should be ~0):', np.abs((TR['obs'][:, 0, 3:5] - TR['obs'][:, 0, 0:2]) @ K0.T - (p0[0] * u_tr[:, 0, :2] + p0[1] * n_tr[:, 0, :2])).max())

def shift_linear_map2(kappa, w):
    # Delta = kappa*LAM*[(D - S) + c_est],  c_est = estimate of R(psi)p0 (door body -> lever root), linear in obs
    L = np.zeros((3, 64)); c0 = np.zeros(3)
    L[:, 0:3] += np.eye(3); L[:, 3:6] -= np.eye(3)                       # (D - S)
    # --- fixed-yaw part (weight 1-w): cbar + hinge*C_SEC ; z part always exact
    c0 += (1 - w) * np.r_[CBAR[:2], 0]; L[:, 6] += (1 - w) * C_SEC
    c0[2] += p0[2]
    # --- exact-at-q=0 part (weight w): K0 (S-D)_xy + 0.125*(1-cos q)_lin*(1.5 ub - nb) + 0.125*hinge*(1.5 nb + ub)
    L[0:2, 3:5] += w * K0; L[0:2, 0:2] -= w * K0
    corr_dir = 0.125 * (1.5 * ub - nb)                                    # 3-vector, z = 0
    L[:, 13] += w * ALPHA_Q * corr_dir
    # sin q = -(S_z - D_z + 0.025)/0.125
    L[:, 5] += w * BETA_S * corr_dir * (-1 / 0.125); L[:, 2] += w * BETA_S * corr_dir * (1 / 0.125); c0 += w * BETA_S * corr_dir * (-0.025 / 0.125)
    L[:, 6] += w * 0.125 * (1.5 * nb + ub)
    return kappa * LAM * L, kappa * LAM * c0

def shift_err_table(w, verbose=True):
    out = {}
    for nm, D, lev, nn_, in (('train', TR, lev_tr, n_tr), ('target', TG, lev_tg, n_tg)):
        O = D['obs']; n_ep = O.shape[0]; L, c0 = shift_linear_map2(1.0, w)
        err = (O.reshape(-1, 64) @ L.T + c0).reshape(n_ep, 500, 3) + 0.045 * lev
        q = O[:, :, 13]; h = O[:, :, 6]
        e_abs = np.linalg.norm(err, axis=-1) * 1000; e_lev = (err * lev).sum(-1) * 1000; e_n = (err * nn_).sum(-1) * 1000
        for pn, m in (('approach q<0.1,h<0.05', (q < 0.1) & (h < 0.05)), ('turn 0.1<q<1.4,h<0.05', (q > 0.1) & (q < 1.4) & (h < 0.05)), ('pull 0.05<h<0.3', (h > 0.05) & (h < 0.3)), ('hold h>0.3', h > 0.3)):
            out[(nm, pn)] = (e_abs[m].mean(), e_abs[m].max(), np.abs(e_lev[m]).max(), np.abs(e_n[m]).max())
    return out
print('\nshift error (mm) [mean |err|, max |err|, max along-lever, max normal] per phase, for blend weight w')
tabs = {w: shift_err_table(w) for w in (0.0, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)}
for key in tabs[0.0]:
    print(f'{key[0]:6s} {key[1]:24s} ' + ' | '.join(f'w={w}: ' + ' '.join(f'{v:4.1f}' for v in tabs[w][key]) for w in tabs))
```