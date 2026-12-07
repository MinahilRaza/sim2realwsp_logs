HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 22 confirms the lever model to 0.2 mm (handle site minus the lever root equals 0.125 m times the lever direction) and that the vertical component is exactly linear in the observations. Door yaw, though, cannot be recovered from door_pos (residual 0.052 rad against a spread of 0.072), so the horizontal part of the shift has to be linearised around the centre of the yaw range, with a worst-case error I estimate at about 9 mm at the extreme yaws. I will now build the real weight edit as a linear input transformation folded into W0 and b0: obs' = obs + G·(L·obs + c0), where the shift is κ·λ·[(door_pos − handle_pos) + R(ψ̄)p0 + hinge-linear term], λ = 0.045/0.125. I will then check that (a) the edited network equals the original network evaluated on the transformed observation, and (b) the linearised shift matches the exact 45 mm inboard shift over all recorded states, by phase and by yaw. The variants (handle inputs versus virtual hand, and strength) get compared after that with the along-lever attractor test.

```python
LAM = 0.045 / 0.125                     # 45 mm shorter lever / 125 mm site radius
PSIBAR = np.pi - 0.125                  # centre of the door-yaw range (task: rotation range 0.25 rad; data range [2.894, 3.139])
ub = np.array([np.cos(PSIBAR), np.sin(PSIBAR), 0.0]); nb = np.array([-np.sin(PSIBAR), np.cos(PSIBAR), 0.0])
CBAR = p0[0] * ub + p0[1] * nb + np.array([0, 0, p0[2]])          # R(psibar) p0 : door body -> lever root
CPRIME = p0[0] * nb - p0[1] * ub                                    # d/dpsi of the above
H_SEC = 0.35                                                        # secant point for the hinge linearisation
C_SEC = (np.cos(H_SEC) - 1) / H_SEC * np.r_[CBAR[:2], 0] + np.sin(H_SEC) / H_SEC * CPRIME

def shift_linear_map(kappa, hinge_mode='secant'):
    L = np.zeros((3, 64)); L[:, 0:3] = kappa * LAM * np.eye(3); L[:, 3:6] = -kappa * LAM * np.eye(3)
    if hinge_mode == 'secant': L[:, 6] = kappa * LAM * C_SEC
    elif hinge_mode == 'tangent': L[:, 6] = kappa * LAM * CPRIME
    c0 = kappa * LAM * CBAR
    return L, c0
def G_matrix(mode):
    G = np.zeros((64, 3))
    if mode == 'T1':   G[3:6] = np.eye(3); G[10:13] = np.eye(3)
    elif mode == 'T2': G[10:13] = np.eye(3); G[7:10] = np.eye(3); G[49:52] = -np.eye(3)
    elif mode == 'T3': G[10:13] = np.eye(3)
    elif mode == 'T4': G[3:6] = np.eye(3); G[10:13] = np.eye(3); G[7:10] = np.eye(3); G[49:52] = -np.eye(3)
    elif mode == 'T6':
        G[10:13] = np.eye(3); G[7:10] = np.eye(3); G[49:52] = -np.eye(3)
        G[14:21] = -JBAR; G[21:28] = np.sin(QBAR)[:, None] * JBAR; G[28:35] = -np.cos(QBAR)[:, None] * JBAR
    return G
def build_edit(mode, kappa, hinge_mode='secant'):
    L, c0 = shift_linear_map(kappa, hinge_mode); G = G_matrix(mode)
    W0 = load_original('W0').astype(np.float64); b0 = load_original('b0').astype(np.float64)
    M = (G / sig[:, None]) @ L * sig[None, :]                     # Dinv G L Dsigma  (64x64)
    W0n = W0 @ (np.eye(64) + M)
    b0n = b0 + W0 @ ((G / sig[:, None]) @ (L @ mu + c0))
    Wd = {k: load_original(k) for k in NAMES}; Wd['W0'] = W0n.astype(W0.dtype if False else np.float32); Wd['b0'] = b0n.astype(np.float32)
    return Wd, L, c0, G
print('dtypes', {k: load_original(k).dtype for k in NAMES})

# (a) equivalence check
Wd, L, c0, G = build_edit('T1', 1.0)
Ochk = np.concatenate([TR['obs'].reshape(-1, 64)[::37], TG['obs'].reshape(-1, 64)[::37]])
Ovirt = Ochk + (Ochk @ L.T + c0) @ G.T
print('edited net vs original net on transformed obs: max |diff| =', np.abs(policy_forward(Wd, Ochk)[5] - policy_forward(W, Ovirt)[5]).max())
print('fraction of normalised inputs clipped at 10 in data:', (np.abs((Ochk - mu) / sig) > 10).mean(), ' after transform:', (np.abs((Ovirt - mu) / sig) > 10).mean())

# (b) linearised shift vs exact shift (-45 mm along lever), by phase and yaw, on all training and target states
def lin_shift(O, kappa=1.0, hinge_mode='secant'):
    L, c0 = shift_linear_map(kappa, hinge_mode); return O @ L.T + c0
for nm, D, lev, uu, nn_, psi0 in (('train', TR, lev_tr, u_tr, n_tr, psi0_tr), ('target', TG, lev_tg, u_tg, n_tg, psi0_tg)):
    O = D['obs']; n_ep = O.shape[0]
    exact = -0.045 * lev
    q = O[:, :, 13]; h = O[:, :, 6]
    for hm in ('secant', 'tangent'):
        err = (lin_shift(O.reshape(-1, 64), 1.0, hm).reshape(n_ep, 500, 3) - exact)
        e_lev = (err * lev).sum(-1) * 1000; e_n = (err * nn_).sum(-1) * 1000; e_z = err[..., 2] * 1000
        e_abs = np.linalg.norm(err, axis=-1) * 1000
        print(f'{nm} [{hm}]: |err| mean {e_abs.mean():.2f} max {e_abs.max():.2f} mm')
        for pn, m in (('q<0.1,h<0.05', (q < 0.1) & (h < 0.05)), ('0.1<q<1.4,h<0.05', (q > 0.1) & (q < 1.4) & (h < 0.05)), ('0.05<h<0.3', (h > 0.05) & (h < 0.3)), ('h>0.3', h > 0.3)):
            if m.sum() == 0: continue
            print(f'     {pn:18s} n={m.sum():6d} |err| mean {e_abs[m].mean():5.2f} p95 {np.percentile(e_abs[m], 95):5.2f} max {e_abs[m].max():5.2f} | along-lever err mean {e_lev[m].mean():5.2f} range [{e_lev[m].min():5.2f},{e_lev[m].max():5.2f}] | normal err range [{e_n[m].min():5.2f},{e_n[m].max():5.2f}]')
```